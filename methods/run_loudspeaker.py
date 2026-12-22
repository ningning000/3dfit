import numpy as np
import pandas as pd
import h5py
import json
from numpy.lib.recfunctions import repack_fields
METHODS = ('GPE', 'ECT', 'ETVM', 'VibES', 'EC-Line-SHM', '3DFIT')
STYLE = {
    'GPE': ('#2166ac', 'o', '--', 'white'),
    'ECT': ('#ed8700', 'D', ':', '#ed8700'),
    'ETVM': ('#218739', 's', '-.', 'white'),
    'VibES': ('#7552a3', 'v', '--', 'white'),
    'EC-Line-SHM': ('#087f8c', 'P', ':', '#087f8c'),
    '3DFIT': ('#c9152e', '^', '-', '#c9152e'),
}


def load_wide_events(row):
    xmin, xmax, ymin, ymax = json.loads(row['roi'])
    arrays = []
    with h5py.File(row['source'], 'r') as handle:
        data = handle['CD/events']
        for offset in range(0, len(data), 1_000_000):
            block = data[offset:offset + 1_000_000]
            keep = ((block['t'] >= row['reference_us']) & (block['t'] < row['end_us'])
                    & (block['p'] == 1) & (block['x'] >= xmin) & (block['x'] < xmax)
                    & (block['y'] >= ymin) & (block['y'] < ymax))
            arrays.append(repack_fields(block[keep]))
            if block['t'][-1] >= row['end_us']:
                break
    return np.concatenate(arrays)

def add_errors(trials):
    for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
        target = trials[f'reference_{metric}_{unit}']
        error = (trials[f'{metric}_{unit}'] - target).abs()
        trials[f'{metric}_absolute_{unit}'] = error
        trials[f'{metric}_relative_percent'] = 100 * error / target
    return trials

def overall_metrics(trials):
    return trials.groupby('method').agg(
        valid_frequency=('frequency_hz', 'count'), valid_amplitude=('amplitude_px', 'count'),
        frequency_mae_hz=('frequency_absolute_hz', 'mean'),
        frequency_rmse_hz=('frequency_absolute_hz', lambda e: np.sqrt(e.pow(2).mean())),
        amplitude_mae_px=('amplitude_absolute_px', 'mean'),
        amplitude_rmse_px=('amplitude_absolute_px', lambda e: np.sqrt(e.pow(2).mean())),
    ).reindex(METHODS)
