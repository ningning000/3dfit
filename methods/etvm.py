"""Shared ETVM trajectory for the rod, loudspeaker and beam."""
from dataclasses import replace
import hashlib

import numpy as np
import experiment as core

FIXED_CLUSTER_SIZE = 2


def etvm_trajectory(events, duration, roi, reference, *, config=None, hann_padded=False):
    if config is None:
        config = replace(core.METHOD, etvm_min_cluster_size=FIXED_CLUSTER_SIZE,
                         etvm_min_samples=FIXED_CLUSTER_SIZE - 1)
    nodes, coverage = core.F.cluster_event_blocks(
        events, duration, roi, config, reference, block_config=core.BLOCK)
    # Supplement the trajectory only outside the time span of the centroids.
    t = (events['t'].astype(float) - reference) * 1e-6
    outside = ((t < nodes[:, 0].min()) | (t > nodes[:, 0].max())
               if len(nodes) else np.ones(len(events), dtype=bool))
    boundary = np.column_stack((t[outside], events['y'][outside], np.ones(outside.sum())))
    joined = np.concatenate((nodes, boundary))
    times, inverse = np.unique(joined[:, 0], return_inverse=True)
    if len(times) < 2:
        raise ValueError('Fewer than two distinct ETVM node times')
    y = np.bincount(inverse, weights=joined[:, 1]) / np.bincount(inverse)
    fs = config.etvm_resampling_hz
    grid = np.arange(int(np.ceil(times[0]*fs)), int(np.floor(times[-1]*fs))+1) / fs
    if len(grid) < 3:
        raise ValueError('Too few regular samples for a spectrum')
    position = np.interp(grid, times, y)
    displacement = position - position.mean()
    if hann_padded:
        # The beam readout detrends the uncentered interpolant on its exact 16 kHz grid.
        fft = core.F.spectral_readout(grid, position, config.frequency_band_hz,
                                      hann=True, padding=True, sampling_hz=fs)
    else:
        fft = core.F.spectral_readout(grid, displacement, config.frequency_band_hz)
    return dict(frequency_hz=fft['frequency_hz'], times=grid, displacement=displacement,
                position=position, spectrum=fft, knot_time=times, cluster_event_coverage=coverage,
                etvm_retained_clusters=len(nodes), etvm_boundary_nodes=len(boundary),
                input_sha256=hashlib.sha256(events.tobytes()).hexdigest())
