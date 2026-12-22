"""Six-method beam metrics and input checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
import pandas as pd

import run_test as pilot
from beam_plot import (
    METHODS, ORIGINAL_METHODS, beam_envelope, beam_motion_input, build_beam_haste,
    measure_beam_ec, measure_beam_vibes, on_beam_sample_times,
)


NEW_METHODS = ('VibES', 'EC-Line-SHM')
METRICS = {
    'frequency': ('estimated_frequency_hz', 'ldv_frequency_hz'),
    'amplitude': ('estimated_A0_px', 'ldv_A0_px'),
    'decay': ('estimated_decay_per_s', 'ldv_decay_per_s'),
}
CASE_COLUMNS = ('case_id', 'roi', 'duration_s', 'event_segment_start_s', 'ldv_segment_start_s',
                'pixel_per_mm', 'ldv_samples', 'positive_events', 'negative_events')


def sha256(content):
    return hashlib.sha256(content).hexdigest()

def load_case(case):
    with np.load(case['events_path'], allow_pickle=False) as archive:
        events = archive['events']
        start = int(archive['reference_us'])
        roi = tuple(archive['roi'].tolist())
    if roi != tuple(json.loads(case['roi'])) or start != round(1e6*case['event_segment_start_s']):
        raise ValueError('Archived ROI or event time origin does not match the existing estimates')
    positive = events[events['p']==1]
    negative = events[events['p']==0]
    if (len(positive) != case['positive_events'] or len(negative) != case['negative_events']
            or sha256(positive.tobytes()) != case['input_sha256']
            or sha256(negative.tobytes()) != case['negative_sha256']):
        raise ValueError('The archived events do not match the positive or negative input hash')
    times = (positive['t'].astype(np.int64)-start)*1e-6
    with np.load(case['ldv_path'], allow_pickle=False) as archive:
        ldv_times = archive['time_s']
        calibration = float(archive['pixel_per_mm'])
    if (len(ldv_times) != case['ldv_samples'] or not np.all(np.diff(ldv_times)>0)
            or not np.isclose(calibration, case['pixel_per_mm'], atol=1e-12, rtol=0)
            or len(times)==0 or not np.all(np.diff(times)>=0)
            or times[0]<0 or times[-1]>=case['duration_s']):
        raise ValueError('Archived event and LDV times must match the specified interval')
    aligned, transformed_roi = beam_motion_input(positive, roi)
    return aligned, times, transformed_roi, ldv_times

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
