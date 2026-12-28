"""Current loudspeaker experiments, with no cached input estimates."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pandas as pd
from scipy.signal import detrend

from run_test import HASTE_REVISION, build_haste
from vibes_loudspeaker import PATCH_SIZES_PX, VibESReadout
from run_loudspeaker import METHODS, add_errors, load_wide_events, overall_metrics
from measure_audio import measure_case, digest
import audio_plots as plot

ROOT = Path(__file__).resolve().parents[1]


def recording(path, spec, end):
    with h5py.File(path,'r') as handle:
        origin = int(handle['CD/events'][0]['t'])
    events = load_wide_events(dict(source=str(path), roi=json.dumps(spec['roi']),
                                   reference_us=origin, end_us=origin+end))
    return origin, events


def evaluate(task):
    frequency, spec, origin, events, start_index, start, durations, bins, cfg, wide = task
    results = []
    grid = None
    for length in durations:
        first = origin + start
        i,j = np.searchsorted(events['t'], [first,first+length])
        segment = events[i:j]
        if not len(segment) or not np.all(segment['p'] == 1):
            raise ValueError(f'Expected positive events at {frequency} Hz, start {start} us')
        segment.flags.writeable = False
        case = dict(stem=f'f{frequency}_start{start_index}_duration{length}', roi=json.dumps(spec['roi']),
                    start_s=start/1e6,start_index=start_index,duration_s=length/1e6,
                    reference_us=first,end_us=first+length,reference_frequency_hz=frequency,
                    reference_amplitude_px=spec['amplitude_px'],positive_events=len(segment),
                    input_sha256=digest(segment.tobytes()))
        traces = {} if not wide and start == 0 and length == 50000 else None
        readout = VibESReadout(min_observed_cycles=.75) if wide else VibESReadout()
        rows = measure_case(segment, case, tuple(spec['roi']), bins, cfg['surface'], signals=traces,
                            frame_dt_s=spec['frame_ms']*.001,readout=readout)
        results.extend(rows)
        if traces is not None:
            # Fig. 7 uses a fixed common grid strictly inside all six native traces.
            t = np.linspace(*cfg['display_time_s'],plot.DISPLAY_SAMPLES)
            grid = {'time_s':t}
            for method in METHODS:
                times,y = plot.base.MODEL.antialias_resample(*traces[method],t[1]-t[0])[:2]
                if t[0] < times[0]-1e-12 or t[-1] > times[-1]+1e-12:
                    raise ValueError(f'Incomplete support for {method}')
                grid[method] = detrend(np.interp(t,times,y))
    return results, grid


def tasks(data,cfg,wide,bins):
    for key,spec in cfg['recordings'].items():
        if not wide and key!='200':
            continue
        starts = [0] if wide else cfg['starts_us']
        durations = [50000] if wide else list(range(10000,50001,5000))
        origin,events = recording(data/spec['path'],spec,max(starts)+max(durations))
        for i,start in enumerate(starts):
            first,last = np.searchsorted(events['t'],[origin+start,origin+start+max(durations)])
            yield int(key),spec,origin,events[first:last],i,start,durations,bins,cfg,wide


def run(data,out,haste,workers,task):
    wide = task == 'wideband'
    cfg = json.loads((ROOT/'configs/loudspeaker.json').read_text())
    if subprocess.check_output(['git','-C',str(haste),'rev-parse','HEAD'],text=True).strip()!=HASTE_REVISION:
        raise ValueError('Check HASTE revision in README.md')
    rows = []
    with TemporaryDirectory() as tmp:
        bins = {p:build_haste(haste,Path(tmp),p,edge_window=True) for p in PATCH_SIZES_PX}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for estimates,grid in pool.map(evaluate,tasks(data,cfg,wide,bins)):
                rows.extend(estimates)
                print(estimates[0]['stem'], flush=True)
                if grid is not None:
                    np.savez_compressed(out/'Fig7_curves.npz',**grid)
                    plot.plot_displacements(grid['time_s'],{m:grid[m] for m in METHODS},out)
    trials = add_errors(pd.DataFrame(rows))
    trials.to_csv(out/'trials.csv', index=False)
    if not np.isfinite(trials[['frequency_hz', 'amplitude_px']]).all().all():
        raise ValueError('Incomplete loudspeaker measurements. Inspect trials.csv before reporting results.')
    if wide:
        summary = overall_metrics(trials)
        summary.to_csv(out/'Table2.csv')
    else:
        summary = plot.summarize(trials)
        summary.to_csv(out/'duration_summary.csv',index=False)
        plot.plot_combined(summary,out)
    print(summary.to_string())
