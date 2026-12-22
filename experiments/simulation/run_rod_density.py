"""Repeat the six-method density sweep on the top edge of the simulated rod."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache, partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_accuracy as rod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import etvm
from weighted_surface import digest as input_digest
from scipy.ndimage import gaussian_filter1d
from vibes_loudspeaker import estimate_trajectory as estimate_vibes_trajectory
DEFAULT_OUTPUT = rod.OUTPUT / 'both_density'
DEFAULT_LEVELS = (100,90,80,70,60,50,40,30,25,20)
CENTERS = (48.,48.25,48.5,48.75)
SEEDS = tuple(range(200,240))
ROOT_SEED = 112909
BASELINE_PERCENT = 50.
FREQUENCY_HZ, AMPLITUDE_PX, DURATION_S = 100, 5, .1
FRAME_DT_S = rod.frozen.METHOD.frame_dt_s
N_TRIALS = len(CENTERS) * len(SEEDS)
VIBES_FIXED_PROFILE = dict(width_px=71, packet_s=.0005, min_events=1)


def verify_event_selection(estimate, case):
    if estimate['input_sha256'] != case['input_sha256']:
        raise AssertionError('Method input differs from shared events')


def sparse_profile_track(times, y, roi, packet_s, min_events):
    """Use only observed packets and retain their mean event timestamps."""
    ymin, ymax = roi[2:]
    height = ymax - ymin
    packet = np.floor(times / packet_s).astype(int)
    count = np.bincount(packet)
    valid = count >= min_events
    profiles = np.bincount(packet * height + (y - ymin),
                           minlength=len(count) * height).reshape(len(count), height)
    response = gaussian_filter1d(profiles[valid].astype(float), sigma=.6, axis=1, mode='constant')
    center = response.argmax(axis=1)
    rows = np.arange(len(center))
    left = response[rows, np.maximum(center - 1, 0)]
    middle = response[rows, center]
    right = response[rows, np.minimum(center + 1, height - 1)]
    curvature = left - 2 * middle + right
    interior = (center > 0) & (center < height - 1) & (curvature < 0)
    offset = np.zeros(len(center))
    offset[interior] = .5 * (left[interior] - right[interior]) / curvature[interior]
    time_sum = np.bincount(packet, weights=times)
    return pd.DataFrame(dict(time_s=time_sum[valid]/count[valid], y_px=ymin+center+offset))
def six_summarize(raw, by_level):
    keys = ['level', 'method'] if by_level else ['method']
    summary = raw.groupby(keys, sort=False).size().rename('cases').to_frame()
    for metric, unit in (('frequency','hz'), ('amplitude','px')):
        absolute = f'{metric}_absolute_{unit}'
        relative = f'{metric}_relative_percent'
        errors = raw.groupby(keys, sort=False)[absolute]
        summary[f'{metric}_valid'] = errors.count()
        summary[f'{metric}_mae_{unit}'] = errors.mean()
        summary[f'{metric}_rmse_{unit}'] = np.sqrt(
            raw[absolute].pow(2).groupby([raw[key] for key in keys], sort=False).mean()
        )
        summary[f'{metric}_mre_percent'] = raw.groupby(keys, sort=False)[relative].mean()
    return summary.reset_index()

@lru_cache(maxsize=len(CENTERS))
def clean_events(center, output=DEFAULT_OUTPUT, threshold_fraction=None, *, frequency_hz=FREQUENCY_HZ):
    case = ('amplitude', frequency_hz, AMPLITUDE_PX, DURATION_S, center)
    folder = output / 'clean' / rod.GENERATOR_HASH[:16]
    if threshold_fraction is not None:
        folder /= f'threshold_{threshold_fraction}'
    folder /= rod.case_identifier(case)
    folder.mkdir(parents=True, exist_ok=True)
    return rod.load_case_events(case, folder, 'both', threshold_fraction=threshold_fraction)[0]


def fit_cluster_amplitude(nodes, frequency_hz):
    """Fit the first harmonic at the ETVM frequency using the native node times."""
    start, stop = rod.frozen.FFT_INTERVAL
    times, positions = nodes[:, :2].T
    use = (times >= start) & (times < stop)
    angle = 2 * np.pi * frequency_hz * times[use]
    design = np.column_stack((np.ones(len(angle)), np.sin(angle), np.cos(angle)))
    coef, _, rank, _ = np.linalg.lstsq(design, positions[use], rcond=None)
    return float(np.hypot(*coef[1:])) if rank == 3 else np.nan


def estimate_etvm(events, amplitude_readout='fft'):
    """Use the same fixed clustering and boundary-node rule at every level."""
    methods, _ = rod.rod_methods()
    return methods['rod_etvm_density'](
        events, DURATION_S, rod.ROI, etvm,
        amplitude_reader=fit_cluster_amplitude if amplitude_readout == 'harmonic' else None,
    )


def estimate_vibes_fixed_profile(events, record):
    """Call the existing profile and VibES readout with one fixed configuration."""
    methods, _ = rod.rod_methods()
    verify_event_selection({'input_sha256': input_digest(events.tobytes())}, record)
    return methods['rod_vibes_density'](
        events, record, rod.ROI, VIBES_FIXED_PROFILE,
        sparse_profile_track, estimate_vibes_trajectory,
    )


def estimate(method, events, record):
    if method == 'ETVM':
        return estimate_etvm(events, record.get('etvm_amplitude_readout', 'fft'))
    if method == 'VibES':
        if record['vibes_mode'] == 'fixed-profile':
            return estimate_vibes_fixed_profile(events, record)
        raise ValueError('Expected fixed-profile for sparse events')
    if method in ('GPE', 'ECT'):
        config = replace(rod.frozen.METHOD, gpe_min_events=record['gpe_min_events'],
                         ect_min_events=record['ect_min_events'])
        with patch.object(rod.frozen, 'METHOD', config):
            return rod.measure_with_protocol(method, events, record, {}, 'both', 'reflect')
    return rod.measure_with_protocol(method, events, record, {}, 'both', 'reflect')


def measure_case(events, record):
    rows = []
    for method in rod.METHODS:
        try:
            measured = estimate(method, events, record)
        except rod.EXPECTED_ERRORS as error:
            measured = dict(frequency_hz=np.nan, amplitude_px=np.nan,
                            frequency_failure=str(error), amplitude_failure=str(error))
        rows.append(dict(record, method=method, **measured))
    return rows


def calculate(task, cache, output, gpe_min_events, ect_min_events, threshold_fraction,
              baseline_events, vibes_mode, etvm_amplitude_readout='fft'):
    level, center, seed = task
    case_id = f'density_{level:g}_y{center:.2f}_seed{seed}'
    saved = cache / f'{case_id}.json'
    if saved.is_file():
        return json.loads(saved.read_text())
    original = clean_events(center, output, threshold_fraction)
    baseline_count = round(len(original) * BASELINE_PERCENT / 100.) if baseline_events is None else baseline_events
    target_count = round(baseline_count * level / 100.)
    entropy = [ROOT_SEED, 2, CENTERS.index(center), 0, seed]
    indices = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(len(original))[:target_count]
    events = original[np.sort(indices)]
    record = dict(case_id=case_id, level=level, center_y_px=center, seed=seed, input_events=len(events),
                  clean_events=len(original), baseline_events=baseline_count, roi=json.dumps(rod.ROI),
                  input_sha256=input_digest(events.tobytes()), duration_s=DURATION_S,
                  frame_dt_s=FRAME_DT_S, reference_us=0, polarity='both',
                  gpe_min_events=gpe_min_events, ect_min_events=ect_min_events, vibes_mode=vibes_mode,
                  etvm_amplitude_readout=etvm_amplitude_readout,
                  positive_events=int((events['p'] == 1).sum()), negative_events=int((events['p'] == -1).sum()),
                  reference_frequency_hz=FREQUENCY_HZ, reference_amplitude_px=AMPLITUDE_PX)
    rows = measure_case(events, record)
    rod.frozen.write_json(saved, rows)
    return rows


def write_summaries(rows, levels, output, trials_per_level):
    raw = pd.DataFrame(rows).sort_values(['level', 'center_y_px', 'seed', 'method'])
    assert len(raw) == trials_per_level * len(levels) * len(rod.METHODS)
    assert raw.groupby(['level', 'method']).size().eq(trials_per_level).all()
    assert raw.groupby('case_id').input_sha256.nunique().eq(1).all()
    assert not raw.duplicated(['case_id', 'method']).any()
    for metric, unit in (('frequency', 'hz'), ('amplitude', 'px')):
        column = f'{metric}_{unit}'
        target = raw[f'reference_{column}']
        raw[f'{metric}_valid'] = np.isfinite(raw[column])
        raw[f'{metric}_absolute_{unit}'] = (raw[column] - target).abs()
        raw[f'{metric}_relative_percent'] = 100 * raw[f'{metric}_absolute_{unit}'] / target
    jointly_valid = raw.frequency_valid & raw.amplitude_valid
    raw.to_csv(output / 'raw_results.csv', index=False)
    raw.loc[~jointly_valid].to_csv(output / 'failures.csv', index=False)
    summary = six_summarize(raw, by_level=True)
    summary.to_csv(output / 'summary.csv', index=False)
    # Check rankings on cases for which all six methods returned both estimates.
    paired = jointly_valid.groupby(raw.case_id).transform('all')
    paired_summary = six_summarize(raw.loc[paired], by_level=True)
    index = pd.MultiIndex.from_product([levels, rod.METHODS], names=['level', 'method'])
    paired_summary = paired_summary.set_index(['level', 'method']).reindex(index)
    count_columns = ['cases', 'frequency_valid', 'amplitude_valid']
    paired_summary[count_columns] = paired_summary[count_columns].fillna(0).astype(int)
    paired_summary.to_csv(output / 'paired_summary.csv')
    return summary
