"""Run current paper experiments from a standalone checkout."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
TASKS = {
    'paper': 'MST Figs. 1–8 and Tables 1–3 | isolated full run and verification',
    'design': 'Fig. 2 | rod preview and optional real event views',
    'accuracy': 'Fig. 3 | rod frequency and amplitude sweeps',
    'density': 'Fig. 4 | nested signal thinning',
    'noise': 'Fig. 5 | effective background noise',
    'estimation': 'Table 1 | spectral estimates vs continuous sinusoidal fits',
    'duration': 'Figs. 6 and 7 | 200 Hz duration and displacement',
    'wideband': 'Table 2 | 16 loudspeaker records',
    'fig8': 'Fig. 8 | Off_set1_trail3 only',
    'beam': 'Fig. 8 and Table 3 | 30 beam records',
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', nargs='?', choices=TASKS)
    p.add_argument('--list', action='store_true')
    p.add_argument('--preflight', action='store_true', help='Check paper inputs without running estimators')
    p.add_argument('--data', type=Path, help='Raw data root (default data/). For design, pass this to add real views.')
    p.add_argument('--out', type=Path, help='Output directory for this experiment')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--haste-dir', type=Path, default=os.getenv('HASTE_DIR', ROOT/'external/haste'))
    args = p.parse_args()
    if args.list or not args.experiment:
        for key, value in TASKS.items():
            print(f'{key:12} {value}')
        return
    if args.workers < 1:
        p.error('Use at least one worker')
    task = args.experiment
    if args.preflight and task != 'paper':
        p.error('Use paper --preflight for the complete input check')
    out = (args.out or ROOT/'results'/task).expanduser().resolve()
    data = (args.data or ROOT/'data').expanduser().resolve()
    haste = args.haste_dir.expanduser().resolve()
    if task not in ('design', 'estimation') and not (haste/'include/haste').is_dir():
        p.error('HASTE checkout missing. Set --haste-dir or HASTE_DIR as described in README.md.')
    os.environ['TIMC_HASTE_DIR'] = str(haste)
    plugins = os.environ.get('HDF5_PLUGIN_PATH', '').split(os.pathsep)
    default_plugin = '/usr/local/lib/hdf5/plugin'
    if default_plugin not in plugins and Path(default_plugin).is_dir():
        os.environ['HDF5_PLUGIN_PATH'] = os.pathsep.join(filter(None, [*plugins, default_plugin]))
    os.environ['MPLBACKEND'] = 'Agg'
    for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'
    import matplotlib as mpl
    from matplotlib.font_manager import get_font_names
    if 'WenQuanYi Zen Hei' in get_font_names():
        mpl.rcParams['font.family'] = 'WenQuanYi Zen Hei'
    sys.path[:0] = [str(ROOT/'experiments'),str(ROOT/'methods')]
    if task == 'paper':
        import paper
        paper.preflight(data, haste)
        if not args.preflight:
            paper.run(data, out, haste, args.workers)
        return
    out.mkdir(parents=True,exist_ok=True)
    if task == 'design':
        import design
        design.run(out, data if args.data else None)
    elif task in ('beam','fig8'):
        import beam_experiment as beam
        beam.run(data,out,haste,args.workers,task=='fig8')
    elif task in ('duration','wideband'):
        import loudspeaker
        loudspeaker.run(data,out,haste,args.workers,task)
    else:
        import rod
        rod.run(task,out,args.workers)
    print('Saved to',out)

if __name__ == '__main__':
    main()
