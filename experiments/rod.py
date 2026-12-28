"""Run the three paper experiments from simulated rod events."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import os
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent/'simulation'
sys.path.insert(0, str(HERE))
import plot_paper_figures as plots


def accuracy(out, workers):
    def compute(script, *arguments):
        subprocess.run([sys.executable, str(HERE/script), '--workers', str(workers),
                        *map(str, arguments)], check=True)
    f, a = (out/name for name in ('frequency', 'amplitude'))
    compute('sweep.py', '--output', f)
    compute('run_accuracy.py', '--polarity', 'both', '--scan', 'amplitude',
            '--gpe-border', 'reflect', '--output', a, '--no-plots')
    plots.render(out, figure=3, accuracy_folders=(f,a))


def run(task, out, workers):
    if task == 'estimation':
        import estimation
        return estimation.run(out, workers)
    if task == 'accuracy':
        return accuracy(out, workers)
    import run_rod_density as density
    import effective_noise as noise
    is_noise = task == 'noise'
    levels = plots.FIG5_LEVELS if is_noise else plots.DENSITY_LEVELS
    seeds = list(density.SEEDS)
    centers = density.CENTERS
    protocol = dict(frequency_hz=100, amplitude_px=5, duration_s=.1, rod_thickness_px=48,
                    roi=density.rod.ROI, threshold_fraction=.15, frame_dt_s=density.FRAME_DT_S,
                    levels_percent=levels, centers_px=centers, root_seed=density.ROOT_SEED,
                    seeds=seeds, methods=density.rod.METHODS, min_events_per_frame=3,
                    vibes_mode='haste+profile', haste_revision=density.rod.HASTE_REVISION,
                    etvm_amplitude_readout='fft', **noise.settings)
    if is_noise:
        protocol.update(noise_definition='100 * retained background / retained signal')
    else:
        protocol.update(baseline_events=noise.n.BASELINE_EVENTS,
                        sampling='nested thinning before the common filter, no noise')
    # Keep expensive intermediate trials separate when code or settings change.
    sources = sorted(HERE.glob('*.py')) + sorted((HERE.parents[1]/'methods').glob('*.py'))
    sources.append(HERE.parents[1]/'methods'/'track_haste.cpp')
    protocol['source_hash'] = hashlib.sha256(b''.join(p.read_bytes() for p in sources+[Path(__file__)])).hexdigest()
    key = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    work = out/'cache'/key
    cases = work/'cases'
    cases.mkdir(parents=True, exist_ok=True)
    for center in centers:
        density.clean_events(center,work,.15)
    haste = Path(os.environ['TIMC_HASTE_DIR'])
    if subprocess.check_output(['git','-C',str(haste),'rev-parse','HEAD'], text=True).strip() != density.rod.HASTE_REVISION:
        raise ValueError('Check HASTE revision in README.md')
    jobs = [(level,c,s) for s in seeds for c in centers for level in levels]
    rows = []
    with TemporaryDirectory() as tmp:
        trackers = {px: density.rod.build_haste(haste, Path(tmp), px, edge_window=True)
                    for px in density.rod.PATCH_SIZES_PX}
        measure = partial(noise.match, output=work, experiment=task, trackers=trackers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,trial in enumerate(pool.map(measure,jobs),1):
                rows.extend(trial)
                if i % (4*len(levels)) == 0:
                    print(i,'/',len(jobs),flush=True)
    density.write_summaries(rows,levels,out,len(centers)*len(seeds))
    if is_noise:
        plots.render(out,figure=5,noise_folder=out)
    else:
        plots.render(out,figure=4,density_folder=out)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
