"""Six-method beam error metrics."""
import numpy as np
import pandas as pd
from run_loudspeaker import METHODS

METRICS = {
    'frequency': ('estimated_frequency_hz', 'ldv_frequency_hz'),
    'amplitude': ('estimated_A0_px', 'ldv_A0_px'),
    'decay': ('estimated_decay_per_s', 'ldv_decay_per_s'),
}


def add_errors(table):
    for name, (estimate, reference) in METRICS.items():
        values = pd.to_numeric(table[estimate], errors='coerce')
        truth = pd.to_numeric(table[reference], errors='coerce')
        valid = np.isfinite(values) & np.isfinite(truth)
        error = (values-truth).abs().where(valid)
        table[name+'_valid'] = valid
        table[name+'_abs_error'] = error
        table[name+'_relative_error_percent'] = 100*error/truth.abs().where(truth.ne(0))
    table['success'] = table[[name+'_valid' for name in METRICS]].all(axis=1)
    return table

def summarize(table):
    groups = table.groupby('method', sort=False)
    summary = pd.DataFrame(index=pd.Index(METHODS, name='method'))
    summary['assigned'] = groups.size().reindex(METHODS, fill_value=0)
    for metric in METRICS:
        errors = groups[metric+'_abs_error']
        summary[metric+'_mae'] = errors.mean()
        summary[metric+'_rmse'] = errors.agg(lambda e: np.sqrt(e.pow(2).mean()))
        summary[metric+'_n'] = errors.count().reindex(METHODS, fill_value=0)
    return summary.reset_index()
