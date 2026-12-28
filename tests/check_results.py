"""Check completed paper tasks. Expected rounded table entries are test fixtures only."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT/'tests/mst'
sys.path.insert(0, str(ROOT/'experiments/simulation'))
import plot_paper_figures as plots

METHODS = ['GPE', 'ECT', 'ETVM', 'VibES', 'EC-Line-SHM', '3DFIT']
TABLE1 = {
    'GPE':        [.355, .315, .362, 15.087, 21.916, 37.074],
    'GPE + Fit':  [.038, .048, .082, 14.567, 21.424, 36.668],
    'ECT':        [.163, .172, .203,  6.298, 14.769, 32.476],
    'ECT + Fit':  [.036, .047, .085,  5.735, 14.234, 32.032],
    'ETVM':       [.260, .471, .559, 12.251, 21.130, 43.482],
    'ETVM + Fit': [.023, .075, .182, 12.013, 20.652, 43.085],
    '3DFIT':      [.031, .037, .052,  2.510,  5.956, 17.035],
}
TABLE2 = [
    [1.261, 2.838, 1.428, 2.237],
    [.736, 1.129, .509, .925],
    [1.496, 2.638, .590, 1.001],
    [.514, 1.146, .271, .437],
    [.743, 1.110, .320, .391],
    [.303, .530, .123, .156],
]
TABLE3 = [
    [.122, .145, 13.018, 28.076, 1.740, 4.332],
    [.114, .122, 1.839, 2.127, .083, .103],
    [.104, .109, 1.790, 2.318, .199, .252],
    [.079, .099, 1.228, 1.457, .103, .117],
    [.049, .052, 1.295, 1.576, .094, .126],
    [.057, .060, .613, .772, .047, .062],
]

# Fig. 8, Off_set1_trail3. Columns are f (Hz), A0 (px), lambda (1/s).
FIG8 = [
    [6.925630, 27.878562, 1.923879],
    [6.906644, 19.503890, .977916],
    [7.070799, 21.513221, .979655],
    [6.972899, 23.698140, 1.144834],
    [6.950554, 22.470367, .934274],
    [6.934802, 21.642337, .918562],
]


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision='round_trip')


def check_panels(number, panels):
    """Validate the plotted x positions and all six y series, not just a single method."""
    for suffix, panel in zip('ab', panels):
        label = f'fig{number}{suffix}'
        expected = read(REFERENCES/f'{label}.csv')
        np.testing.assert_allclose(panel.index.to_numpy(), expected.x, atol=1e-8, rtol=0,
                                   err_msg=f'{label} abscissae')
        for method in METHODS:
            np.testing.assert_allclose(panel[method], expected[method], atol=.0005, rtol=0,
                                       err_msg=f'{label} {method} relative error (%)')


def check_signals(number, signals):
    reference = read(REFERENCES/f'fig{number}.csv').set_index('sample')
    length = 1000 if number == 7 else 256
    assert signals['time_s'].shape == (length,)
    assert np.all(np.diff(signals['time_s']) > 0)
    for key in reference:
        np.testing.assert_allclose(signals[key][reference.index], reference[key], rtol=0,
                                   atol=1e-9 if key == 'time_s' else .001, equal_nan=True,
                                   err_msg=f'Fig. {number} {key}')


def check_means(trials, panels, group, metrics=('frequency', 'amplitude')):
    """Recompute means from the individual estimates, excluding only missing estimates."""
    for panel, metric in zip(panels, metrics):
        field = 'frequency_hz' if metric == 'frequency' else 'amplitude_px'
        ref = trials['reference_'+field]
        errors = 100 * (trials[field] - ref).abs() / ref.abs()
        means = errors.groupby([trials[group], trials.method]).mean().unstack()
        np.testing.assert_allclose(means[METHODS], panel[METHODS], atol=1e-9, rtol=0,
                                   err_msg=f'{metric} summary inconsistent with trial estimates')


def check_trials(frame, keys, n):
    assert set(frame.method) == set(METHODS)
    assert len(frame) == n * len(METHODS)
    assert not frame.duplicated(keys+['method']).any()
    groups = frame.groupby(keys)
    assert len(groups) == n and groups.size().eq(6).all()
    assert frame.input_sha256.notna().all()
    assert groups.input_sha256.nunique().eq(1).all()


def check_beam(rows, count):
    check_trials(rows, ['case_id'], count)
    assert rows.input_polarity.eq('negative').all()
    assert rows.delay_s.eq(.2).all() and rows.duration_s.eq(1).all()
    surface = rows[rows.method == '3DFIT']
    assert surface.fit_events.eq(surface.negative_events).all()
    assert surface.time_weighted.eq(True).all()


def check_clean_baseline(root):
    keys = ['center_y_px', 'seed', 'method']
    def baseline(task, level):
        raw = read(root/task/'raw_results.csv')
        return raw[raw.level == level].set_index(keys).sort_index()
    density, noise = baseline('density', 100), baseline('noise', 0)
    pd.testing.assert_series_equal(density.input_sha256, noise.input_sha256)
    cols = ['frequency_hz', 'amplitude_px']
    np.testing.assert_allclose(density[cols], noise[cols], equal_nan=True)



def check_estimation(folder):
    trials = read(folder/'trials.csv')
    levels = [0, 10, 25]
    keys = ['level', 'center_y_px', 'seed']
    assert set(trials.method) == set(TABLE1)
    assert set(trials.level) == set(levels)
    assert trials.groupby(['level', 'method']).size().eq(600).all()
    assert not trials.duplicated(keys+['method']).any()
    assert trials.input_sha256.notna().all()
    assert trials.groupby(keys).input_sha256.nunique().eq(1).all()
    assert len(trials.groupby(keys)) == 1800
    means = {}
    for metric, unit in [('frequency', 'hz'), ('amplitude', 'px')]:
        column = f'{metric}_{unit}'
        ref = trials['reference_'+column]
        errors = 100 * (trials[column] - ref).abs() / ref.abs()
        assert np.isfinite(errors).all()
        field = metric+'_error_pct'
        np.testing.assert_allclose(trials[field], errors, atol=1e-10, rtol=0)
        for level in levels:
            means[f'{field}_noise_{level}'] = errors[trials.level == level].groupby(trials.method).mean()
    saved = read(folder/'Table1.csv').set_index('method')
    measured = pd.DataFrame(means).loc[list(TABLE1)]
    pd.testing.assert_frame_equal(saved, measured, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(np.char.mod('%.3f', saved.to_numpy()),
                                  np.char.mod('%.3f', list(TABLE1.values())))


def check_noise_pairs(root):
    keys = ['level', 'center_y_px', 'seed', 'method']
    def paired(path):
        frame = read(path)
        keep = frame.level.isin([0, 10, 25]) & frame.method.isin(['GPE', 'ECT', 'ETVM', '3DFIT'])
        return frame[keep].set_index(keys).sort_index()
    original = paired(root/'noise/raw_results.csv')
    control = paired(root/'estimation/trials.csv')
    pd.testing.assert_series_equal(original.input_sha256, control.input_sha256, check_index_type=False)
    np.testing.assert_allclose(original.frequency_hz, control.frequency_hz, atol=1e-7, rtol=1e-8)
    # Only 3DFIT has the same amplitude protocol in Fig. 5 and Table 1.
    np.testing.assert_allclose(original.xs('3DFIT', level='method').amplitude_px,
                               control.xs('3DFIT', level='method').amplitude_px,
                               atol=1e-7, rtol=1e-8)


def metrics(frame, columns, summary, expected):
    assert np.isfinite(frame[columns].to_numpy()).all()
    values = []
    for column in columns:
        grouped = frame.groupby('method')[column]
        values.extend([grouped.mean(), grouped.agg(lambda e: np.sqrt(e.pow(2).mean()))])
    measured = pd.concat(values, axis=1).loc[METHODS].to_numpy()
    saved = read(summary).set_index('method').loc[METHODS].filter(regex='_(mae|rmse)').to_numpy()
    np.testing.assert_allclose(measured, saved, atol=1e-10)
    np.testing.assert_allclose(measured, expected, atol=.0005, rtol=0)
    np.testing.assert_array_equal(np.char.mod('%.3f', measured), np.char.mod('%.3f', expected))


def check(task, folder):
    if task == 'accuracy':
        freq = read(folder/'frequency/frequency_trials.csv')
        check_trials(freq, ['reference_frequency_hz','phase_index'], 16*8)
        amp = read(folder/'amplitude/raw_results.csv')
        check_trials(amp, ['case_id'], 19*8)
        assert amp.groupby('level').center_y_px.nunique().reindex(plots.FIG3_PX).eq(8).all()
        freq_curve, amp_curve = plots.accuracy_data(folder/'frequency', folder/'amplitude')
        assert np.isfinite(freq_curve).all().all() and np.isfinite(amp_curve).all().all()
        check_means(amp, [amp_curve], 'level', ('amplitude',))
        check_panels(3, (freq_curve, amp_curve))
        np.testing.assert_allclose(freq_curve.loc[20, METHODS], read(REFERENCES/'fig3a.csv').loc[0, METHODS],
                                   atol=5e-7, rtol=0)
    elif task in ('density','noise'):
        raw = read(folder/'raw_results.csv')
        levels = plots.DENSITY_LEVELS if task == 'density' else plots.FIG5_LEVELS
        repeats = 600
        assert raw.input_events.eq(raw.retained_signal_events + raw.retained_noise_events).all()
        assert raw.gpe_min_events.eq(3).all() and raw.ect_min_events.eq(3).all()
        assert raw.polarity.eq('both').all()
        assert raw.groupby(['level', 'center_y_px']).seed.nunique().eq(150).all()
        check_trials(raw, ['case_id'], len(levels)*repeats)
        assert raw.groupby('level').size().reindex(levels).eq(repeats*6).all()
        if task == 'noise':
            assert raw.signal_events.eq(9600).all()
            assert np.isfinite(raw[['frequency_hz', 'amplitude_px']].to_numpy()).all()
            panels = list(plots.noise_data(folder))
            assert all(np.isfinite(panel).all().all() for panel in panels)
            np.testing.assert_allclose(panels[0]['GPE'], read(REFERENCES/'fig5a.csv')['GPE'],
                                       atol=5e-6, rtol=0)
        else:
            np.testing.assert_allclose(raw.signal_events, raw.level*96)
            assert raw.retained_noise_events.eq(0).all()
            panels = [plots.summary(folder.resolve(), metric, levels)
                      for metric in ('frequency', 'amplitude')]
            valid = raw[raw.method == 'VibES'].groupby('level')
            for metric in ('frequency_hz', 'amplitude_px'):
                assert valid[metric].count().tolist() == [8,174,552,600,600,600,600,600]
                assert np.isfinite(raw.loc[raw.method != 'VibES', metric]).all()
        check_means(raw, panels, 'level')
        check_panels(5 if task == 'noise' else 4, panels)
    elif task == 'estimation':
        check_estimation(folder)
    elif task in ('duration','wideband'):
        trials = read(folder/'trials.csv')
        check_trials(trials, ['stem'], 360 if task == 'duration' else 16)
        if task == 'duration':
            assert trials.groupby(['duration_s','method']).size().eq(40).all()
            assert np.isfinite(trials[['frequency_hz', 'amplitude_px']].to_numpy()).all()
            summary = read(folder/'duration_summary.csv')
            panels = [summary.pivot(index='duration_s', columns='method', values=m+'_error')
                      for m in ('frequency', 'amplitude')]
            check_means(trials, panels, 'duration_s')
            check_panels(6, panels)
            with np.load(folder/'Fig7_curves.npz') as data:
                check_signals(7, data)
                for key in ['time_s',*METHODS]:
                    assert data[key].shape == (1000,) and np.isfinite(data[key]).all()
        else:
            assert trials.duration_s.eq(.05).all() and trials.start_s.eq(0).all()
            for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
                field = f'{metric}_{unit}'
                np.testing.assert_allclose(trials[f'{metric}_absolute_{unit}'],
                    (trials[field]-trials['reference_'+field]).abs(), atol=1e-10, rtol=0)
            metrics(trials, ['frequency_absolute_hz','amplitude_absolute_px'],folder/'Table2.csv',TABLE2)
    else:
        single = read(folder/'cases/Off_set1_trail3/relative_to_ldv.csv')
        check_beam(single, 1)
        assert single.negative_events.eq(344185).all()
        cols = ['estimated_frequency_hz','estimated_A0_px','estimated_decay_per_s']
        np.testing.assert_allclose(single.set_index('method').loc[METHODS,cols], FIG8,
                                   rtol=0, atol=.0005)
        errors = ['frequency_abs_error','amplitude_abs_error','decay_abs_error']
        assert np.isfinite(single[errors]).all().all()
        with np.load(folder/'Fig8_curves.npz') as data:
            check_signals(8, data)
            for key in ['LDV',*METHODS]:
                assert data[key].shape == data['time_s'].shape
                # No extrapolation beyond the native track. Only end gaps are admissible.
                supported = np.flatnonzero(np.isfinite(data[key]))
                expected = len(data['time_s']) if key == 'LDV' else single.set_index('method').at[key,'samples']
                assert len(supported) == expected and expected >= 20
                assert np.all(np.diff(supported) == 1)
        if task == 'beam':
            all_rows = read(folder/'all_trials_method_metrics.csv')
            check_beam(all_rows, 30)
            for metric, estimate, reference in zip(errors, cols,
                    ('ldv_frequency_hz', 'ldv_A0_px', 'ldv_decay_per_s')):
                assert all_rows.groupby('case_id')[reference].nunique().eq(1).all()
                np.testing.assert_allclose(all_rows[metric], (all_rows[estimate]-all_rows[reference]).abs(),
                                           rtol=0, atol=1e-10)
            selected = all_rows[all_rows.case_id == 'Off_set1_trail3']
            np.testing.assert_allclose(single.set_index('method').loc[METHODS,errors],
                                       selected.set_index('method').loc[METHODS,errors])
            metrics(all_rows, errors, folder/'Table3.csv',TABLE3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='+',choices=['accuracy','density','noise','estimation','duration','wideband','fig8','beam'])
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    args = parser.parse_args()
    for name in args.tasks:
        check(name,args.results.resolve()/name)
        print(name,'OK')

    if {'density', 'noise'}.issubset(args.tasks):
        check_clean_baseline(args.results.resolve())
        print('Shared clean baseline OK')

    if {'noise', 'estimation'}.issubset(args.tasks):
        check_noise_pairs(args.results.resolve())
        print('Fig. 5 and Table 1 paired inputs, baseline frequencies and 3DFIT amplitudes OK')
