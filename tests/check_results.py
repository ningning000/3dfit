"""Check completed paper tasks. Expected rounded table entries are test fixtures only."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/simulation'))
import plot_paper_figures as plots

METHODS = ['GPE', 'ECT', 'ETVM', 'VibES', 'EC-Line-SHM', '3DFIT']
TABLE1 = [
    [.826, 2.320, .562, 1.020],
    [.736, 1.129, .509, .925],
    [1.496, 2.638, .590, 1.001],
    [.514, 1.146, .271, .437],
    [.743, 1.110, .320, .391],
    [.303, .530, .123, .156],
]
TABLE2 = [
    [.084, .107, 3.928, 9.455, .302, .454],
    [.080, .105, 2.194, 3.012, .183, .206],
    [.053, .056, 4.486, 5.684, .342, .406],
    [.097, .117, 1.404, 1.671, .079, .138],
    [.092, .099, 1.096, 1.765, .281, .295],
    [.020, .025, 1.401, 2.211, .083, .121],
]


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision='round_trip')


def check_trials(frame, keys, n, shared=True):
    assert set(frame.method) == set(METHODS)
    assert len(frame) == n * len(METHODS)
    assert not frame.duplicated(keys+['method']).any()
    groups = frame.groupby(keys)
    assert len(groups) == n and groups.size().eq(6).all()
    if shared:
        assert groups.input_sha256.nunique().eq(1).all()


def metrics(frame, columns, summary, expected):
    values = []
    for column in columns:
        grouped = frame.groupby('method')[column]
        values.extend([grouped.mean(), grouped.agg(lambda e: np.sqrt(e.pow(2).mean()))])
    measured = pd.concat(values, axis=1).loc[METHODS].to_numpy()
    saved = read(summary).set_index('method').loc[METHODS].filter(regex='_(mae|rmse)').to_numpy()
    np.testing.assert_allclose(measured, saved, atol=1e-10)
    np.testing.assert_allclose(measured, expected, atol=.0005, rtol=0)


def check(task, folder):
    if task == 'accuracy':
        freq = read(folder/'frequency/frequency_trials.csv')
        check_trials(freq, ['reference_frequency_hz','phase_index'], 16*8)
        amp = read(folder/'amplitude/raw_results.csv')
        check_trials(amp[amp.level.between(2,20)], ['case_id'], 19*8)
        repeated = read(folder/'gpe_phases/summary.csv').set_index('amplitude_true_px')
        assert repeated.loc[plots.FIG3_PX,'total'].eq(64).all()
        panels = plots.accuracy_data(*(folder/d for d in ('frequency','amplitude','gpe_phases')))
        assert all(np.isfinite(panel).all().all() for panel in panels)
    elif task in ('density','noise'):
        raw = read(folder/'raw_results.csv')
        levels, repeats = (plots.DENSITY_LEVELS,160) if task == 'density' else (plots.FIG5_LEVELS,600)
        check_trials(raw, ['case_id'], len(levels)*repeats)
        assert raw.groupby('level').size().reindex(levels).eq(repeats*6).all()
        if task == 'noise':
            panels = list(plots.noise_data(folder))
            assert all(np.isfinite(panel).all().all() for panel in panels)
        else:
            np.testing.assert_allclose(raw.input_events, raw.level*24)
    elif task in ('duration','wideband'):
        trials = read(folder/'trials.csv')
        check_trials(trials, ['stem'], 360 if task == 'duration' else 16)
        if task == 'duration':
            assert trials.groupby(['duration_s','method']).size().eq(40).all()
            with np.load(folder/'Fig7_curves.npz') as data:
                for key in ['time_s',*METHODS]:
                    assert data[key].shape == (1000,) and np.isfinite(data[key]).all()
        else:
            assert trials.duration_s.eq(.05).all() and trials.start_s.eq(0).all()
            metrics(trials, ['frequency_absolute_hz','amplitude_absolute_px'],folder/'Table1.csv',TABLE1)
    else:
        single = read(folder/'cases/Off_set1_trail3/relative_to_ldv.csv')
        check_trials(single, ['case_id'], 1, shared=False)
        errors = ['frequency_abs_error','amplitude_abs_error','decay_abs_error']
        assert np.isfinite(single[errors]).all().all()
        with np.load(folder/'Fig8_curves.npz') as data:
            for key in ['LDV',*METHODS]:
                assert data[key].shape == data['time_s'].shape
                # No extrapolation beyond the native track. Only end gaps are admissible.
                supported = np.flatnonzero(np.isfinite(data[key]))
                expected = len(data['time_s']) if key == 'LDV' else single.set_index('method').at[key,'samples']
                assert len(supported) == expected and expected >= 20
                assert np.all(np.diff(supported) == 1)
        if task == 'beam':
            all_rows = read(folder/'all_trials_method_metrics.csv')
            check_trials(all_rows, ['case_id'], 30, shared=False)
            selected = all_rows[all_rows.case_id == 'Off_set1_trail3']
            np.testing.assert_allclose(single.set_index('method').loc[METHODS,errors],
                                       selected.set_index('method').loc[METHODS,errors])
            metrics(all_rows, errors, folder/'Table2.csv',TABLE2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='+',choices=['accuracy','density','noise','duration','wideband','fig8','beam'])
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    args = parser.parse_args()
    for name in args.tasks:
        check(name,args.results.resolve()/name)
        print(name,'OK')
