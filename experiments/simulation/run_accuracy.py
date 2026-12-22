"""Frequency and amplitude accuracy on the upper edge of a 48 px vibrating rod."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import matplotlib
if 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
SIM_ARCHIVE = AUDIO_CODE = ROOT / 'methods'
sys.path.insert(0,str(SIM_ARCHIVE))
import experiment as frozen
from rod_generator import RodSimulationConfig as RodConfig, generate_rod_events as generate_events
GENERATOR_HASH = frozen.digest(OUTPUT/'rod_generator.py')
from rerun_vibes import estimate as estimate_vibes
from run_loudspeaker import METHODS, STYLE
from run_test import HASTE_REVISION, build_haste, ec_line_shm
from vibes_loudspeaker import PATCH_SIZES_PX

ROI = (16, 112, 0, 48)
FREQUENCIES = (20,30,40,50,70,100,150,*range(200,1001,100))
AMPLITUDES = tuple(range(1, 21))
CENTERS = tuple(48 + index / 8 for index in range(8))
FRAME_BANDS = ((20, 1.0), (100, 0.25), (600, 0.125), (1000, 0.10))
EXPECTED_ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError,
                   subprocess.CalledProcessError)
METHOD_CELLS = {
    'GPE': 'rod_gpe', 'ECT': 'rod_ect', 'ETVM': 'rod_etvm',
    'VibES': 'rod_vibes', 'EC-Line-SHM': 'rod_ec_line_shm', '3DFIT': 'rod_3dfit',
}


@lru_cache(maxsize=1)
def rod_methods():
    import rod_measurements
    return vars(rod_measurements), frozen.digest(rod_measurements.__file__)


def make_cases():
    for frequency in FREQUENCIES:
        yield ('frequency', frequency, 5, 0.2, 48.0)
    for amplitude in AMPLITUDES:
        for center in CENTERS:
            yield ('amplitude', 100, amplitude, 0.1, center)


def frame_dt_s(experiment, frequency):
    if experiment == 'amplitude':
        return .001
    return next(ms for lower, ms in reversed(FRAME_BANDS) if frequency >= lower) * .001


def case_identifier(case):
    kind, frequency, amplitude, _, center = case
    return f'{kind}_f{frequency:04d}_a{amplitude:02d}_y{center:.3f}'


def load_case_events(case, folder, polarity, *, threshold_fraction=None):
    path = folder / f'{polarity}_events.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            return saved['events'], int(saved['full_event_count'])
    _, frequency, amplitude, duration, center = case
    config = RodConfig(frequency_hz=frequency, amplitude_px=amplitude, duration_s=duration,
                       center_y_px=center, rod_thickness_px=48.)
    if threshold_fraction is not None:
        config = replace(config, threshold_fraction=threshold_fraction)
    sample = generate_events(config)
    ev = sample['events']
    xmin, xmax, ymin, ymax = ROI
    # Validate the separation using the geometry, before measuring any result.
    half_thickness = config.rod_thickness_px / 2
    clearance = 3 * config.edge_blur_px
    assert center + amplitude - half_thickness + clearance < ymax
    assert center - amplitude + half_thickness - clearance >= ymax
    inside = ((ev['x'] >= xmin) & (ev['x'] < xmax) & (ev['y'] >= ymin) & (ev['y'] < ymax))
    if polarity == 'positive':
        inside &= ev['p'] == 1
    events = ev[inside]
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, events=events, full_event_count=len(ev))
    temporary.replace(path)
    return events, len(ev)


def measure(method, events, record, trackers):
    scope, _ = rod_methods()
    return scope[METHOD_CELLS[method]](events, record, trackers)


def measure_with_protocol(method, events, record, trackers, polarity, gpe_border):
    model = frozen.F
    prepare_events = model.prepare_events

    def select_both(event_array, duration_s, roi, reference_us=0, polarity=1):
        # Keep the archived spatial and temporal selection, with the polarity gate open.
        return prepare_events(event_array, duration_s, roi, reference_us, polarity=None)

    with ExitStack() as stack:
        if polarity == 'both':
            stack.enter_context(patch.object(model, 'prepare_events', select_both))
        if method == 'GPE' and gpe_border == 'zero':
            cv = model.cv2
            for name in ('GaussianBlur', 'filter2D'):
                stack.enter_context(patch.object(cv, name, partial(getattr(cv, name), borderType=cv.BORDER_CONSTANT)))
        return measure(method, events, record, trackers)


def calculate(case, methods, trackers, cache, polarity, gpe_border):
    kind, frequency, amplitude, duration, center = case
    stem = case_identifier(case)
    folder = cache / stem
    folder.mkdir(parents=True, exist_ok=True)
    events, full_count = load_case_events(case, folder, polarity)
    positive_count = int(np.count_nonzero(events['p'] == 1))
    digest = hashlib.sha256(events.tobytes()).hexdigest()
    record = dict(experiment=kind, case_id=stem, reference_frequency_hz=frequency,
                  reference_amplitude_px=amplitude, duration_s=duration, center_y_px=center,
                  frame_dt_s=frame_dt_s(kind, frequency), roi=json.dumps(ROI), reference_us=0,
                  polarity=polarity, input_events=len(events), positive_events=positive_count,
                  negative_events=len(events)-positive_count, full_event_count=full_count,
                  input_sha256=digest)
    for method in methods:
        path = folder / f'{method}.json'
        if path.is_file() and json.loads(path.read_text()).get('input_sha256') == digest:
            continue
        try:
            measured = measure_with_protocol(method, events, record, trackers, polarity, gpe_border)
        except EXPECTED_ERRORS as error:
            measured = dict(frequency_hz=np.nan, amplitude_px=np.nan,
                            frequency_failure=str(error), amplitude_failure=str(error))
        fields = ('frequency_hz', 'amplitude_px', 'frequency_failure', 'amplitude_failure',
                  'valid_window_ratio', 'tracking_path', 'native_samples')
        values = {name: measured[name] for name in fields if name in measured}
        frozen.write_json(path, dict(record, method=method, **values))
    return stem


def tally(raw, by_level):
    keys = ['experiment', 'method']
    if by_level:
        keys.append('level')
    summary = raw.groupby(keys).agg(trials=('method', 'size'))
    for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
        error = raw.groupby(keys)[f'{metric}_absolute_{unit}']
        summary[f'{metric}_valid'] = error.count()
        summary[f'{metric}_mae_{unit}'] = error.mean()
        summary[f'{metric}_rmse_{unit}'] = error.apply(lambda values: np.sqrt((values**2).mean()))
        summary[f'{metric}_mre_percent'] = raw.groupby(keys)[f'{metric}_relative_percent'].mean()
    return summary.reset_index()


def write_outputs(cache, cases, output, *, make_plots=True):
    paths = [cache / case_identifier(case) / f'{method}.json' for case in cases for method in METHODS]
    rows = pd.DataFrame(json.loads(path.read_text()) for path in paths if path.is_file())
    write_measurements(rows, output, make_plots=make_plots)


def write_measurements(rows, output, *, make_plots=True):
    assert not rows.duplicated(['case_id','method']).any()
    assert rows.groupby('case_id').input_sha256.nunique().eq(1).all()
    rows['level'] = np.where(rows.experiment.eq('frequency'), rows.reference_frequency_hz, rows.reference_amplitude_px)
    for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
        reference = rows[f'reference_{metric}_{unit}']
        rows[f'{metric}_absolute_{unit}'] = (rows[f'{metric}_{unit}'] - reference).abs()
        rows[f'{metric}_relative_percent'] = 100 * rows[f'{metric}_absolute_{unit}'] / reference
    raw_metrics = tally(rows, by_level=False)
    summary = tally(rows, by_level=True)
    rows.to_csv(output / 'raw_results.csv', index=False)
    raw_metrics.to_csv(output / 'metrics.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    if not make_plots:
        return

    for metric, levels, xlabel in (('frequency', FREQUENCIES, 'Frequency (Hz)'),
                                    ('amplitude', AMPLITUDES, 'Amplitude (px)')):
        if metric not in set(rows.experiment):
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.84), constrained_layout=True)
        for method in METHODS:
            curve = summary[summary.experiment.eq(metric) & summary.method.eq(method)]
            if curve.empty:
                continue
            color, marker, line, face = STYLE[method]
            ax.plot(levels, curve.set_index('level').reindex(levels)[f'{metric}_mre_percent'],
                    label=method, color=color, marker=marker, linestyle=line, markerfacecolor=face,
                    linewidth=1.5, markersize=4)
        ax.set(xlabel=xlabel, ylabel=f'{metric.title()} error (%)')
        if metric == 'amplitude':
            ax.set_xticks([1, 2, *range(4, 21, 2)])
        ax.grid(axis='y', color='#dedede', linewidth=.7)
        ax.legend(ncol=2, fontsize=9)
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'rod_{metric}_error.{extension}', dpi=300, facecolor='white')
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--polarity', choices=('positive', 'both'), default='positive')
    ap.add_argument('--scan', choices=('frequency', 'amplitude', 'all'), default='all')
    ap.add_argument('--gpe-border', choices=('reflect', 'zero'), default='reflect')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--haste-dir', type=Path, default=Path(os.environ.get(
        'TIMC_HASTE_DIR', str(ROOT/'external/haste'))))
    args = ap.parse_args()
    if args.workers < 1:
        ap.error('--workers must be positive')
    if args.output is not None:
        output = args.output.resolve()
    elif args.polarity == 'positive' and args.scan == 'all' and args.gpe_border == 'reflect':
        output = OUTPUT
    else:
        suffix = '_zero_border' if args.gpe_border == 'zero' else ''
        output = OUTPUT / f'{args.polarity}_{args.scan}{suffix}'
    cases = [case for case in make_cases() if args.scan in ('all', case[0])]
    protocol = dict(rod_thickness_px=48, roi=ROI, frequencies=FREQUENCIES, amplitudes=AMPLITUDES,
                    centers_px=CENTERS, polarity=args.polarity, scan=args.scan, frequency_sweep_s=.20,
                    gpe_boundary=args.gpe_border,
                    amplitude_sweep_s=.10, phase_rad=0., frame_bands_ms=FRAME_BANDS,
                    amplitude_sweep_frame_ms=1., amplitude_fft_interval_s=(.01, .09),
                    amplitude_fft_rate_hz=5000, estimator_version='archived simulation core and readouts',
                    haste_revision=HASTE_REVISION, generator_sha256=GENERATOR_HASH,
                    rod_methods_sha256=rod_methods()[1],
                    runner_sha256=frozen.digest(__file__),
                    frozen_model_sha256=frozen.digest(SIM_ARCHIVE/'methods_snapshot.py'))
    key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    cache = output / 'cases' / key
    frozen.write_json(output / 'protocol.json', dict(protocol, case_cache=str(cache.relative_to(output))))
    with TemporaryDirectory(prefix='rod-accuracy-haste-') as temporary:
        trackers = {}
        if 'VibES' in args.methods:
            revision = subprocess.check_output(['git', '-C', str(args.haste_dir), 'rev-parse', 'HEAD'], text=True).strip()
            if revision != HASTE_REVISION:
                raise ValueError(f'HASTE must be at {HASTE_REVISION}')
            with ThreadPoolExecutor(max_workers=len(PATCH_SIZES_PX)) as compiler:
                binaries = compiler.map(lambda size: build_haste(args.haste_dir, Path(temporary), size, edge_window=True),
                                        PATCH_SIZES_PX)
                trackers = dict(zip(PATCH_SIZES_PX, binaries))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(calculate, case, args.methods, trackers, cache, args.polarity, args.gpe_border)
                       for case in cases]
            for index, task in enumerate(as_completed(pending), 1):
                stem = task.result()
                if index == 1 or index % 12 == 0 or index == len(cases):
                    print(f'{index}/{len(cases)} cases complete ({stem})', flush=True)
    write_outputs(cache, cases, output, make_plots=not args.no_plots)


if __name__ == '__main__':
    main()
