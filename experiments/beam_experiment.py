"""Fig. 8 and Table 2 share this one trial pipeline."""
import json
import os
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
import fast_worker_negative as worker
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


def measure(task):
    trial, bins, out = task
    name = trial['case_id']
    job = dict(case=trial, fingerprint=worker.sha_file(trial['dat_file']) + worker.sha_file(trial['ldv_file']))
    base = {r['method']: r for r in worker.process_case(job)['rows']}
    cfg = worker._CTX['context']['configuration']
    # Keep the intermediate orientation reference and native caches separate from
    # the six final estimates and their shared LDV grid.
    folder = out/'_intermediate'/'cases'/name
    final = out/'cases'/name
    final.mkdir(parents=True, exist_ok=True)
    for r in base.values():
        if not r['success']:
            raise RuntimeError((name, r['method'], r['failure_reason']))
    keys = (*batch.CASE_COLUMNS, *(ref for _, ref in batch.METRICS.values()), 'input_sha256')
    case = {k: base['ECT'][k] for k in keys}
    case.update(negative_sha256=base['3DFIT']['input_sha256'],
                events_path=str(folder/'roi_events.npz'), ldv_path=str(folder/'ldv_reference.npz'))
    aligned, relative, roi, t = batch.load_case(case)
    with np.load(case['events_path']) as data:
        events = data['events']
    with np.load(case['ldv_path']) as data:
        curves = {'LDV': data['displacement_px']}
    for method in ('GPE','ECT','ETVM'):
        with np.load(folder/'signals'/(method+'_common_LDV_times.npz')) as data:
            np.testing.assert_allclose(data['time_s'],t)
            curves[method] = data['displacement_px']

    negative = events[events['p']==0]
    params = cfg['search_hz'], cfg['decay_bounds']
    start, duration = case['event_segment_start_s'], case['duration_s']
    seed, attempts = fit_negative_events(negative, start, *params, cfg['three_dfit_negative']['max_fit_events_per_polarity'])
    fit, diagnostic = refine_with_time_weights(negative, start, duration, *params, dict(fit=seed, attempts=attempts))
    if fit is None:
        raise RuntimeError(diagnostic)
    worker.save_json(final/'surface.json', fit)
    worker.save_json(final/'fit_diagnostics.json', diagnostic)
    wave = -fit['amplitude_px']*np.exp(-fit['decay_per_s']*t)*np.sin(2*np.pi*fit['frequency_hz']*t+fit['phase_rad'])
    curves['3DFIT'] = wave-wave.mean()
    base['3DFIT'].update(estimated_frequency_hz=fit['frequency_hz'], estimated_A0_px=fit['amplitude_px'],
                         estimated_decay_per_s=fit['decay_per_s'])

    vibes, track, attempts = fig.measure_beam_vibes(aligned, relative, roi, duration, bins)
    line, positions = fig.measure_beam_ec(aligned, relative, roi, duration)
    for method, result, trajectory in [('VibES',vibes,track), ('EC-Line-SHM',line,positions)]:
        freq = result['frequency_hz']
        curves[method] = fig.on_beam_sample_times(t, trajectory, freq)
        amp, decay = fig.beam_envelope(t, curves[method], freq)
        base[method] = dict(method=method, **case, estimated_frequency_hz=freq,
                            estimated_A0_px=amp, estimated_decay_per_s=decay)
    columns = [*keys, 'method', *(est for est,_ in batch.METRICS.values())]
    table = batch.add_errors(pd.DataFrame([base[m] for m in fig.METHODS])[columns])
    table['samples'] = [int(np.isfinite(curves[m]).sum()) for m in fig.METHODS]
    table['input_polarity'] = np.where(table.method.eq('3DFIT'),'negative','positive')
    table.to_csv(final/'relative_to_ldv.csv',index=False)
    np.savez_compressed(final/'curves.npz', time_s=t, **curves)
    if name == 'Off_set1_trail3':
        np.savez_compressed(out/'Fig8_curves.npz', time_s=t, **curves)
        fig.plot(t, curves, events[events['p']==1], relative, duration, out)
    return table


def run(data, out, haste, workers, single):
    data = data/'XJTU-DV-Beam'
    os.environ['BEAM_DATA'] = str(data)
    cases = pairs(data)
    if single:
        cases = [c for c in cases if c['case_id']=='Off_set1_trail3']
    if len(cases) != (1 if single else 30):
        raise ValueError('Expected Off_set1_trail3 for Fig. 8 or 30 pairs for Table 2')
    params = json.loads((ROOT/'configs/beam.json').read_text())
    settings = dict(output=str(out/'_intermediate'),topology_cache=str(out/'topology'),delay_s=.05,
                    parameters=params['parameters'], parameter_fingerprint=params['fingerprint'],
                    calibration_cases=params['calibration_cases'], resume=False)
    with TemporaryDirectory() as tmp:
        bins = fig.build_beam_haste(haste,Path(tmp))
        with ProcessPoolExecutor(max_workers=min(workers,len(cases)),initializer=worker.initialize,
                                 initargs=(settings,)) as pool:
            frames = []
            for trial, table in zip(cases,pool.map(measure, [(case,bins,out) for case in cases])):
                frames.append(table)
                print(trial['case_id'], flush=True)
    result = pd.concat(frames,ignore_index=True)
    if single:
        print(result[['method','frequency_abs_error','amplitude_abs_error','decay_abs_error']].to_string(index=False))
        return
    result.to_csv(out/'all_trials_method_metrics.csv',index=False)
    summary = batch.summarize(result)
    summary.to_csv(out/'Table2.csv',index=False)
    print(summary.to_string(index=False))
