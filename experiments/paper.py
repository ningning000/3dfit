"""Reproduce the MST results in a fresh directory using the public task entry points."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('accuracy', 'density', 'noise', 'estimation', 'duration', 'wideband', 'beam')
FIGURES = {
    3: 'accuracy/Fig3_rod_frequency_and_amplitude_error',
    4: 'density/Fig4_rod_density_frequency_and_amplitude_error',
    5: 'noise/Fig5_rod_noise_frequency_and_amplitude_error',
    6: 'duration/Fig_200hz_duration_frequency_and_amplitude_error',
    7: 'duration/Fig_200hz_0_0p05s_time_displacement',
    8: 'beam/Fig8_time_displacement_six_methods',
}


def preflight(data, haste):
    """Read metadata and one HDF5 sample per file. No tracking or fitting."""
    import h5py
    from beam_experiment import pairs
    from run_test import HASTE_REVISION, build_haste

    revision = subprocess.check_output(['git', '-C', str(haste), 'rev-parse', 'HEAD'], text=True)
    if revision.strip() != HASTE_REVISION:
        raise ValueError(f'Expected HASTE revision {HASTE_REVISION}')
    cfg = json.loads((ROOT/'configs/loudspeaker.json').read_text())
    for freq, spec in cfg['recordings'].items():
        with h5py.File(data/spec['path'], 'r') as handle:
            events = handle['CD/events']
            if not len(events) or not set('xypt').issubset(events.dtype.names or ()):
                raise ValueError(f'Invalid event dataset at {freq} Hz')
            # Trigger the ECF decoder now, before any expensive simulation runs.
            events[0]
    beam = data/'XJTU-DV-Beam'
    cases = pairs(beam)
    example = json.loads((ROOT/'configs/beam.json').read_text())['example']
    if len(cases) != 30 or example not in {c['case_id'] for c in cases}:
        raise ValueError(f'Expected 30 paired beam trials including {example}')
    for source in ('psee_loader', 'dat_events_tools', 'npy_events_tools'):
        path = beam/'Code/utils/io'/(source+'.py')
        if not path.is_file():
            raise FileNotFoundError(path)
    with TemporaryDirectory() as tmp:
        build_haste(haste, Path(tmp), 15, edge_window=True)
    print(f"Ready: {len(cfg['recordings'])} loudspeaker recordings, {len(cases)} beam pairs, "
          "HASTE adapter compiled.", flush=True)


def export(folder):
    """Collect generated results, fixed illustrations and three-decimal table rows."""
    import pandas as pd
    dest = folder/'manuscript'
    dest.mkdir()
    for panel in ('fig1.pdf', 'fig2b.pdf', 'fig2c.pdf'):
        shutil.copyfile(ROOT/'docs/panels'/panel, dest/panel)
    for ext in ('.pdf', '.png'):
        shutil.copyfile(folder/'design'/('fig2_simulation_design'+ext), dest/('fig2a'+ext))
    for number, stem in FIGURES.items():
        for ext in ('.pdf', '.png'):
            shutil.copyfile(folder/(stem+ext), dest/(f'fig{number}'+ext))
    for number, task in enumerate(('estimation', 'wideband', 'beam'), 1):
        table = pd.read_csv(folder/task/f'Table{number}.csv', index_col='method',
                            float_precision='round_trip')
        if number > 1:
            table = table.filter(regex='_(mae|rmse)')
        table.to_csv(dest/f'Table{number}.csv', float_format='%.3f')
        lines = []
        for method, row in table.iterrows():
            if number == 1 and method in ('ECT', 'ETVM', '3DFIT'):
                lines.append(r'\addlinespace[3pt]')
            method = method.replace(' + Fit', '~+~Fit')
            values = [r'\textbf{%.3f}' % v if v == table[k].min() else '%.3f' % v
                      for k, v in row.items()]
            lines.append(' & '.join([method, *values]) + r' \\')
        (dest/f'Table{number}_rows.tex').write_text('\n'.join(lines)+'\n')
    print('Verified paper outputs:', dest)


def run(data, out, haste, workers):
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=out))
    print('Independent run:', folder, flush=True)
    for task in ('design', *TASKS):
        print('Running', task, flush=True)
        subprocess.run([sys.executable, str(ROOT/'run.py'), task, '--data', str(data),
                        '--haste-dir', str(haste), '--out', str(folder/task),
                        '--workers', str(workers)], check=True)
    subprocess.run([sys.executable, str(ROOT/'tests/check_results.py'), *TASKS,
                    '--results', str(folder)], check=True)
    export(folder)
