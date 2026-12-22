"""Beam trajectory alignment and figure layout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import run_test as pilot
from vibes_loudspeaker import PATCH_SIZES_PX, interpolate_track, measure_vibes
from vibes_profile_recovery import recover_weak_track


from xjtu_methods import fit_damped_sinusoid
ORIGINAL_METHODS = ('GPE', 'ECT', 'ETVM', '3DFIT')
METHODS = ('GPE', 'ECT', 'ETVM', 'VibES', 'EC-Line-SHM', '3DFIT')
PANELS = ('Raw events', 'GPE', 'ECT', 'ETVM', 'LDV', 'VibES', 'EC-Line-SHM', '3DFIT')
COLORS = {'Raw events': '#ff2020', 'GPE': '#2166ac', 'ECT': '#ef8a0c', 'ETVM': '#238b45',
          'LDV': '#8e44ad', 'VibES': '#7252a1', 'EC-Line-SHM': '#087f8c', '3DFIT': '#c51b2d'}
METRICS = ('frequency_hz', 'A0_px', 'decay_per_s')


def build_beam_haste(haste, directory):
    revision = subprocess.check_output(['git', '-C', str(haste), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != pilot.HASTE_REVISION:
        raise ValueError('Expected the HASTE revision pinned by VibES')
    return {px: pilot.build_haste(haste, directory, px, edge_window=True) for px in PATCH_SIZES_PX}

def beam_motion_input(events, roi):
    # The original Fig. 8 displays horizontal x motion. Both estimators use y
    # as the displacement coordinate internally, as in the existing beam adapters.
    aligned = events.copy()
    aligned['x'], aligned['y'] = events['y'], events['x']
    x0, x1, y0, y1 = roi
    return aligned, (y0, y1, x0, x1)

def measure_beam_vibes(events, relative, roi, duration, binaries):
    result = measure_vibes(events, relative, duration, roi, binaries, check_quality=True, edge_consensus=True)
    return recover_weak_track(events, relative, duration, roi, *result)

def measure_beam_ec(events, relative, roi, duration, *, output_dir=None):
    return pilot.ec_line_shm(events, relative, dict(roi=json.dumps(roi), duration_s=duration),
                             output_dir=output_dir, matrix_free=True, return_track=True)

def on_beam_sample_times(time, track, frequency):
    trace = interpolate_track(track, time, frequency)
    if np.isfinite(trace).sum() < 20:
        raise ValueError('The track does not overlap sufficiently with the LDV times')
    # Preserve the archived sign convention of positive beam motion along x.
    return trace-np.nanmean(trace)

def beam_envelope(time, curve, frequency):
    f_band = (1., min(100., .5/np.median(np.diff(time))))
    fit = fit_damped_sinusoid(time, curve, f_band, frequency)
    decay = fit['decay_per_s']
    amplitude = fit['amplitude_at_segment_start']*np.exp(decay*fit['times'][0])
    return amplitude, decay

def plot(time, curves, events, relative, duration, OUTPUT):
    raw = events['x'].astype(float)
    raw -= raw.mean()
    limit = 1.08*max(np.abs(raw).max(), *(np.nanmax(np.abs(curve)) for curve in curves.values()))
    tick_candidates = MaxNLocator(nbins=5, symmetric=True).tick_values(-limit, limit)
    ticks = tick_candidates[np.abs(tick_candidates)<=limit]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), layout='constrained')
    for axis, name in zip(axes.flat, PANELS):
        if name == 'Raw events':
            axis.scatter(relative, raw, s=.16, color=COLORS[name], linewidths=0, rasterized=True)
        else:
            axis.plot(time, curves[name], lw=1.25, color=COLORS[name])
        axis.set(xlim=(0, duration), ylim=(-limit, limit), xticks=np.linspace(0, duration, 4),
                 yticks=ticks, xlabel='Time (s)', ylabel='Displacement (px)')
        axis.text(.96, .95, name, transform=axis.transAxes, ha='right', va='top',
                  fontweight='bold', fontsize=10)
        axis.grid(alpha=.25)
    for ext in ('pdf', 'png'):
        fig.savefig(OUTPUT/f'Fig8_time_displacement_six_methods.{ext}', dpi=450)
    plt.close(fig)
