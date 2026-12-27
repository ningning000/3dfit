"""Fig. 8 and Table 2 share this one trial pipeline."""
import json
import hashlib
from dataclasses import replace
from scipy.integrate import cumulative_trapezoid
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'methods/beam'), str(ROOT/'methods')]
import batch
import beam_plot as fig
import experiment as core
import xjtu_methods as beam
from etvm import etvm_trajectory
from refined_negative_3dfit import fit_negative_events, refine_with_time_weights


def pairs(data):
    def indexed(path, pattern):
        paths = sorted(path.glob(pattern))
        records = {re.sub(r'_trai(?=\d+$)', '_trail', p.stem): str(p) for p in paths}
        if len(paths) != len(records):
            raise ValueError(f'Duplicate trial in {path}')
        return records
    dv, ldv = indexed(data/'DV','*.dat'), indexed(data/'LDV','*.txt')
    if not dv or dv.keys() != ldv.keys():
        raise ValueError(f'Check paired DV and LDV recordings in {data}')
    return [dict(case_id=name, dat_file=dv[name], ldv_file=ldv[name]) for name in sorted(dv)]


def read_interval(trial, cfg):
    from utils.io.psee_loader import PSEELoader
    delay, duration = cfg['delay_s'], cfg['duration_s']
    loader = PSEELoader(trial['dat_file'])
    raw = loader.load_n_events(loader.event_count())
    if np.any(np.diff(raw['t'].astype(np.int64)) < 0):
        raw.sort(order='t')
    start = beam.xjtu_detect_event_impact(raw)[0] + delay
    selected = beam.xjtu_select_roi_window(raw, start, duration, cfg['roi'])
    events = beam.xjtu_pack_events(selected)
    # Deterministic ordering for equal timestamps across all six methods.
    events.sort(order='t')
    events = events[events['p'] == 0]

    ldv = np.loadtxt(trial['ldv_file'], skiprows=5)
    impact, baseline, *_ = beam.xjtu_detect_ldv_impact(ldv[:, 0], ldv[:, 1])
    ldv_start = impact + delay
    part = ldv[(ldv[:, 0] >= ldv_start) & (ldv[:, 0] < ldv_start + duration)]
    t = part[:, 0] - ldv_start
    motion = cumulative_trapezoid(part[:, 1] - baseline, part[:, 0], initial=0.)
    motion -= motion.mean()
    fs = 1 / np.median(np.diff(t))
    seed = beam.xjtu_fft_metrics(t, motion, (5., min(1500., .5*fs)))['frequency_hz']
    band = (1., min(100., .5*fs))
    ref = beam.fit_damped_sinusoid(t, motion, band, seed)
    scale = 1000 * cfg['pixel_per_mm']
    case = dict(case_id=trial['case_id'], roi=json.dumps(cfg['roi']), duration_s=duration,
                delay_s=delay, event_segment_start_s=start, ldv_segment_start_s=ldv_start,
                pixel_per_mm=cfg['pixel_per_mm'], ldv_samples=len(t), input_polarity='negative',
                negative_events=len(events), input_sha256=hashlib.sha256(events.tobytes()).hexdigest(),
                ldv_frequency_hz=ref['frequency_hz'], ldv_A0_px=initial_amplitude(ref)*scale,
                ldv_decay_per_s=ref['decay_per_s'], ldv_r2=ref['r_squared'])
    return case, events, t, motion*scale, band


def initial_amplitude(fit):
    # The first supported sample can be later than the common interval origin.
    return fit['amplitude_at_segment_start'] * np.exp(fit['decay_per_s'] * fit['times'][0])


def measure(task):
    trial, bins, out, cfg = task
    case, events, t, ldv, band = read_interval(trial, cfg)
    name = trial['case_id']
    final = out/'cases'/name
    final.mkdir(parents=True, exist_ok=True)
    start, duration = case['event_segment_start_s'], case['duration_s']
    ref = round(start * 1e6)
    relative = (events['t'].astype(np.int64) - ref)*1e-6
    aligned, roi = fig.beam_motion_input(events, cfg['roi'])
    aligned_hash = hashlib.sha256(aligned.tobytes()).hexdigest()
    curves, rows = {'LDV': ldv}, []
    events.flags.writeable = aligned.flags.writeable = False
    for method in fig.METHODS:
        row = dict(case, method=method)
        if method in ('GPE', 'ECT', 'ETVM'):
            if method == 'ETVM':
                config = replace(core.METHOD, **cfg['etvm'])
                trace = etvm_trajectory(aligned, duration, roi, ref, config=config)
            else:
                estimator = core.F.run_gpe_first if method == 'GPE' else core.F.run_ect_frames_refined
                trace = estimator(aligned, duration, roi, core.METHOD, ref)
            f = trace['frequency_hz']
            if trace['input_sha256'] != aligned_hash:
                raise ValueError(f'{name}: {method} changed the shared input')
            field = 'position' if method == 'ETVM' else 'displacement'
            y = np.interp(t, trace['times'], trace[field])
            y -= y.mean()
        elif method in ('VibES', 'EC-Line-SHM'):
            if method == 'VibES':
                result, track, _ = fig.measure_beam_vibes(aligned, relative, roi, duration, bins)
                row['tracking_path'] = result['tracking_path']
            else:
                result, track = fig.measure_beam_ec(aligned, relative, roi, duration)
            f = result['frequency_hz']
            y = fig.on_beam_sample_times(t, track, f)
        else:
            params = cfg['frequency_band_hz'], cfg['decay_bounds']
            seed, attempts = fit_negative_events(events, start, *params)
            if seed is None:
                raise RuntimeError(f'{name}: no converged 3DFIT candidate')
            fit, diagnostic = refine_with_time_weights(events, start, duration, *params,
                                                       dict(fit=seed, attempts=attempts))
            if fit is None or diagnostic['fit_event_count'] != len(events):
                raise RuntimeError((name, diagnostic))
            core.write_json(final/'surface.json', fit)
            core.write_json(final/'fit_diagnostics.json', diagnostic)
            row.update(time_weighted=True, fit_events=diagnostic['fit_event_count'])
            f, amp, decay = fit['frequency_hz'], fit['amplitude_px'], fit['decay_per_s']
            y = -amp*np.exp(-decay*t)*np.sin(2*np.pi*f*t+fit['phase_rad'])
            y -= y.mean()
        if method != '3DFIT':
            # Report native frequency. The damped fit supplies only A0 and decay.
            grid_size = 7 if method in ('VibES', 'EC-Line-SHM') else 5
            envelope = beam.fit_damped_sinusoid(t, y, band, f, grid_size=grid_size)
            amp, decay = initial_amplitude(envelope), envelope['decay_per_s']
            row['envelope_frequency_hz'] = envelope['frequency_hz']
        curves[method] = y
        row.update(estimated_frequency_hz=f, estimated_A0_px=amp, estimated_decay_per_s=decay,
                   samples=int(np.isfinite(y).sum()))
        rows.append(row)
    table = batch.add_errors(pd.DataFrame(rows))
    table.to_csv(final/'relative_to_ldv.csv', index=False)
    np.savez_compressed(final/'curves.npz', time_s=t, **curves)
    if name == cfg['example']:
        np.savez_compressed(out/'Fig8_curves.npz', time_s=t, **curves)
        fig.plot(t, curves, events, relative, duration, out)
    return table


def run(data, out, haste, workers, single):
    data = data/'XJTU-DV-Beam'
    sys.path.insert(0, str(data/'Code'))
    cfg = json.loads((ROOT/'configs/beam.json').read_text())
    cases = pairs(data)
    if single:
        cases = [c for c in cases if c['case_id'] == cfg['example']]
    if len(cases) != (1 if single else 30):
        raise ValueError('Expected the Fig. 8 example or all 30 pairs for Table 2')
    core.write_json(out/'protocol.json', cfg)
    frames = []
    with TemporaryDirectory() as tmp:
        bins = fig.build_beam_haste(haste, Path(tmp))
        with ProcessPoolExecutor(max_workers=min(workers, len(cases))) as pool:
            for trial, table in zip(cases, pool.map(measure, [(c, bins, out, cfg) for c in cases])):
                frames.append(table)
                print(trial['case_id'], flush=True)
    result = pd.concat(frames, ignore_index=True)
    if not result.success.all():
        raise ValueError('Incomplete beam estimates. Inspect the individual case outputs.')
    if single:
        print(result[['method','frequency_abs_error','amplitude_abs_error','decay_abs_error']].to_string(index=False))
        return
    result.to_csv(out/'all_trials_method_metrics.csv', index=False)
    summary = batch.summarize(result)
    summary.to_csv(out/'Table2.csv', index=False)
    print(summary.to_string(index=False))
