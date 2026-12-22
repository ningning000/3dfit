"""Test GPE amplitude sensitivity to pixel alignment and observation start phase."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import run_accuracy as rod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE = rod.OUTPUT / 'both_amplitude'
OUTPUT = rod.OUTPUT / 'both_amplitude_gpe_repeats'
DURATION_US = 100_000
PERIOD_US = 10_000
PHASE_SHIFTS_US = tuple(range(0, PERIOD_US, 1_250))


def measure_phases(task):
    cache, record = task
    with np.load(cache / record['case_id'] / 'both_events.npz', allow_pickle=False) as saved:
        events = saved['events']
    if hashlib.sha256(events.tobytes()).hexdigest() != record['input_sha256']:
        raise ValueError(f"Cached events differ for {record['case_id']}")

    rows = []
    for shift_us in PHASE_SHIFTS_US:
        shifted = events.copy()
        # The 0.1 s record contains exactly ten periods at 100 Hz. Rotating
        # timestamps preserves the event pattern and advances the start phase.
        shifted['t'] = (shifted['t'] - shift_us) % DURATION_US
        shifted = shifted[np.argsort(shifted['t'], kind='stable')]
        input_hash = hashlib.sha256(shifted.tobytes()).hexdigest()
        try:
            estimate = rod.measure_with_protocol('GPE', shifted, {**record, 'input_sha256': input_hash},
                                                 {}, 'both', 'reflect')
        except rod.EXPECTED_ERRORS as error:
            estimate = dict(frequency_hz=np.nan, amplitude_px=np.nan, frequency_failure=str(error),
                            amplitude_failure=str(error), valid_window_ratio=np.nan)
        level = record['reference_amplitude_px']
        signed_error = 100 * (estimate['amplitude_px'] / level - 1)
        rows.append(dict(case_id=f"{record['case_id']}_shift{shift_us:04d}",
                         source_case_id=record['case_id'], input_sha256=input_hash, amplitude_true_px=level,
                         center_y_px=record['center_y_px'], start_offset_us=shift_us,
                         start_phase_rad=2*np.pi*shift_us/PERIOD_US, input_events=len(shifted),
                         amplitude_signed_error_percent=signed_error, amplitude_error_percent=abs(signed_error),
                         **estimate))
    return rows


def plot(base, repeated, output):
    color, marker, line, face = rod.STYLE['GPE']
    fig, ax = plt.subplots(figsize=(6.4, 3.84), constrained_layout=True)
    ax.plot(base.index, base['mean_error_percent'], label='Fixed start phase',
            color='#666666', linestyle='--', marker='s', markerfacecolor='white', linewidth=1.3, markersize=3.5)
    ax.plot(repeated.index, repeated['mean_error_percent'], label='Eight start phases', color=color,
            marker=marker, linestyle='-', markerfacecolor=face, linewidth=1.6, markersize=4.5)
    ax.set(xlabel='Amplitude (px)', ylabel='Amplitude error (%)', xticks=[1, 2, *range(4, 21, 2)])
    ax.grid(axis='y', color='#dedede', linewidth=.7)
    ax.legend(loc='upper right', fontsize=9)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'rod_gpe_amplitude_phase_repeats.{extension}', dpi=600, facecolor='white')
    plt.close(fig)


def summarize(rows):
    return rows.groupby('amplitude_true_px').agg(
        total=('amplitude_px', 'size'), valid=('amplitude_px', 'count'),
        mean_error_percent=('amplitude_error_percent', 'mean'),
        sd_error_percent=('amplitude_error_percent', 'std'),
        mean_signed_error_percent=('amplitude_signed_error_percent', 'mean'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--no-comparison-plot', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    protocol = json.loads((args.source / 'protocol.json').read_text())
    cache = args.source / protocol['case_cache']
    source_path = args.source / 'raw_results.csv'
    source = pd.read_csv(source_path, float_precision='round_trip').query('method == "GPE" and experiment == "amplitude"')
    assert protocol['polarity'] == 'both' and protocol.get('gpe_boundary', 'reflect') == 'reflect'
    assert (source['reference_frequency_hz'].eq(100) & source['duration_s'].eq(.10)).all()
    assert source.groupby('reference_amplitude_px')['center_y_px'].nunique().eq(len(rod.CENTERS)).all()

    tasks = ((cache, record) for record in source.to_dict('records'))
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, phase_rows in enumerate(pool.map(measure_phases, tasks), 1):
            all_rows.extend(phase_rows)
            if count % 40 == 0:
                print(f'{count}/{len(source)} amplitude–position conditions', flush=True)
    raw = pd.DataFrame(all_rows)
    assert len(raw) == len(source)*len(PHASE_SHIFTS_US) and raw['case_id'].is_unique
    original_phase = raw.loc[raw.start_offset_us.eq(0)].set_index('source_case_id').loc[source.case_id]
    assert original_phase.input_sha256.tolist() == source.input_sha256.tolist()
    np.testing.assert_allclose(original_phase.amplitude_px, source.amplitude_px, rtol=1e-10, atol=1e-10, equal_nan=True)

    base = summarize(original_phase)
    repeated = summarize(raw)
    args.output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output / 'raw_results.csv', index=False)
    summary = repeated.join(base.add_prefix('fixed_phase_'))
    summary.to_csv(args.output / 'summary.csv')
    rod.frozen.write_json(args.output / 'protocol.json', dict(
        source=str(source_path), source_sha256=rod.frozen.digest(source_path),
        roi=rod.ROI, polarity='both', gpe_boundary='reflect', frame_dt_s=.001,
        duration_s=.10, frequency_hz=100, amplitudes_px=rod.AMPLITUDES,
        centers_px=rod.CENTERS, phase_offsets_us=PHASE_SHIFTS_US,
        phase_generation='Periodic timestamp shift of the original ten-cycle event record',
        amplitude_readout='Archived FFT amplitude readout and frequency selection',
    ))
    if not args.no_comparison_plot:
        plot(base, repeated, args.output)
    print(summary[['total', 'valid', 'fixed_phase_mean_error_percent', 'mean_error_percent',
                   'sd_error_percent']].round(3).to_string())


if __name__ == '__main__':
    main()
