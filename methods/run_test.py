"""HASTE build helper, track extraction and EC-Line-SHM measurement."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

import finufft
import h5py
import numpy as np
import pandas as pd
from numpy.lib.recfunctions import repack_fields
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve
from scipy.optimize import minimize_scalar
from scipy.signal import detrend, fftconvolve
from scipy.sparse.linalg import LinearOperator, svds


HERE = Path(__file__).resolve().parent
HASTE_REVISION = '06b2768c51f5e4f50d9f740f18b27849b0cb2df0'
VIBES_REVISION = 'ed698836a5f140b640053cb8793d856215e6aa35'
FREQUENCY_BAND_HZ = (5., 1500.)
EC_STEP_S = .0002
EC_DECAY_S = EC_STEP_S
RNG_SEED = 20261207


def build_haste(haste, work, patch_px, *, vertical_only=False, edge_window=False):
    name = str(patch_px)
    if vertical_only:
        name += '_vertical'
    if edge_window:
        name += '_edge_window'
    include = work / f'include_{name}'
    shutil.copytree(haste / 'include/haste', include / 'haste')
    header = include / 'haste/tracking/hypothesis_tracker.hpp'
    original = header.read_text()
    statement = 'static constexpr size_t kPatchSize = 71;'
    if original.count(statement) != 1:
        raise ValueError('HASTE patch declaration differs from the pinned VibES dependency')
    adjusted = original.replace(statement, f'static constexpr size_t kPatchSize = {patch_px};')
    if edge_window:
        original_window = '1 + 2 * size_t(kTextureFactor * kPatchSize * kPatchSize / 2)'
        if adjusted.count(original_window) != 1:
            raise ValueError('HASTE event-window declaration differs from the pinned dependency')
        # For a single edge, support scales with its length inside the patch.
        # Match the default density at 15 px; avoid a quadratic event buffer.
        adjusted = adjusted.replace(original_window, '1 + 2 * size_t(3 * kPatchSize / 2)')
    if vertical_only:
        # This loudspeaker edge moves vertically. Suppress unconstrained horizontal
        # drift and patch rotation without modifying the HASTE difference score.
        manager = include / 'haste/core/hypotheses_manager.hpp'
        position = 'template<typename IncrementalHypothesesGeneratorType>'
        generator = '''template<typename T>
struct VerticalHypotheses {
  using Scalar = T;
  using Hypothesis = HypothesisTXYR<Scalar>;
  using IncrementalHypothesis = typename Hypothesis::Incremental;
  static constexpr size_t kNullHypothesisIdx = 0;
  static constexpr std::array<IncrementalHypothesis, 5> kIncrementalHypotheses{{
      {0.f, 0.f, 0.f}, {0.f, -.5f, 0.f}, {0.f, .5f, 0.f},
      {0.f, -1.f, 0.f}, {0.f, 1.f, 0.f}}};
};

'''
        manager.write_text(manager.read_text().replace(position, generator + position))
        adjusted = adjusted.replace('IncrementalHypothesesGenerator_TXYR_8neigh_2rot<Scalar>',
                                    'VerticalHypotheses<Scalar>')
    header.write_text(adjusted)
    binary = work / f'track_{name}'
    opencv = shlex.split(subprocess.check_output(['pkg-config', '--cflags', 'opencv4'], text=True))
    subprocess.run(['/usr/bin/g++', '-O2', '-std=c++17', '-I/usr/include/eigen3',
                    '-I'+str(include), *opencv, str(HERE / 'track_haste.cpp'),
                    '-lglog', '-o', str(binary)], check=True)
    return binary


def harmonic_readout(times, y, frequency):
    angle = 2 * np.pi * frequency * times
    design = np.column_stack([np.ones(len(y)), np.sin(angle), np.cos(angle)])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    return float(np.hypot(*coefficients[1:])), float(np.sqrt(np.mean(residual ** 2)))


def haste_track(events, times, binary, seed, *, native_precision=False):
    data = io.StringIO()
    data.write(f'{seed[0]} {seed[1]}\n')
    np.savetxt(data, np.column_stack([times, events['x'], events['y']]), fmt=['%.6f', '%d', '%d'])
    output = subprocess.run([str(binary)], input=data.getvalue(), text=True,
                            check=True, capture_output=True).stdout
    track = pd.read_csv(io.StringIO(output))
    if native_precision:
        # Recover the original tracker floats before merging simultaneous updates.
        track = track.astype(np.float32).astype(float)
    return track.groupby('time_s', as_index=False).mean()


def estimate_edge(surface, rng):
    neighbours = convolve((surface > 0).astype(np.int32), np.ones((5, 5), np.int32), mode='constant')
    filtered = np.where(neighbours >= 3, surface, 0.)
    y, x = np.nonzero(filtered > np.median(filtered) + 2 * filtered.std())
    if len(x) < 3:
        return np.nan
    weights = filtered[y, x]
    weights /= weights.sum()
    pairs = rng.choice(len(x), size=(160, 2), p=weights)
    left, right = pairs.T
    separate = x[left] != x[right]
    left, right = left[separate], right[separate]
    slopes = (y[right] - y[left]) / (x[right] - x[left])
    angle_limit = np.tan(np.deg2rad(5))
    keep = np.abs(slopes) <= angle_limit
    if not keep.any():
        return np.nan
    x_center = (surface.shape[1] - 1) / 2
    x_shifted = x - x_center
    slopes, left = slopes[keep], left[keep]
    offsets = y[left] - slopes * x_shifted[left]
    inliers = np.abs(y - slopes[:, None] * x_shifted - offsets[:, None]) <= 1.5
    best = inliers[np.argmax(inliers @ weights)]
    if best.sum() < 3 or np.ptp(x[best]) == 0:
        return np.nan
    scale = np.sqrt(weights[best])
    design = np.column_stack((x_shifted[best], np.ones(best.sum())))
    slope, offset = np.linalg.lstsq(design * scale[:, None], y[best] * scale, rcond=None)[0]
    return float(offset) if abs(slope) <= angle_limit else np.nan


def hankel_operator(signal, rows):
    columns = len(signal)-rows+1

    def multiply(vector):
        return fftconvolve(signal, np.ravel(vector)[::-1], mode='valid')

    # A zero-offset Hankel matrix has the same convolution rule for its transpose.
    return LinearOperator((rows, columns), dtype=signal.dtype, matvec=multiply, rmatvec=multiply)


def matrix_pencil(signal, step_s, *, matrix_free=False):
    rows = len(signal)//3+1
    if matrix_free:
        first = hankel_operator(signal[:-1], rows)
        advanced = hankel_operator(signal[1:], rows)
        u, singular, vh = svds(first, k=2, tol=1e-10, random_state=RNG_SEED)
        order = np.argsort(singular)[::-1]
        u, singular, vh = u[:, order], singular[order], vh[order]
    else:
        blocks = sliding_window_view(signal, rows).T
        first, advanced = blocks[:, :-1], blocks[:, 1:]
        u, singular, vh = np.linalg.svd(first, full_matrices=False)
    # One damped mode has two conjugate poles.
    if singular[1] <= np.finfo(float).eps * singular[0]:
        raise ValueError('The reconstructed displacement has insufficient rank for one mode')
    if matrix_free:
        pencil = (u.T @ (advanced @ vh.T)) / singular
    else:
        pencil = (u[:, :2].T @ advanced @ vh[:2, :].T) / singular[:2]
    poles = np.linalg.eigvals(pencil).astype(complex)
    oscillations = poles[np.imag(poles) > 0]
    if len(oscillations) != 1:
        raise ValueError('Matrix Pencil did not identify a conjugate oscillation pair')
    pole = np.log(oscillations[0]) / step_s
    return float(pole.imag / (2 * np.pi)), float(-pole.real)


def ec_line_shm(events, times, row, *, output_dir=HERE, matrix_free=False, return_track=False):
    xmin, xmax, ymin, ymax = json.loads(row['roi'])
    grid = np.arange(1, round(row['duration_s'] / EC_STEP_S) + 1) * EC_STEP_S
    cut = np.r_[0, np.searchsorted(times, grid, side='right')]
    last = np.full((ymax-ymin, xmax-xmin), -np.inf)
    positions = []
    rng = np.random.default_rng(RNG_SEED)
    for query, i, j in zip(grid, cut[:-1], cut[1:]):
        np.maximum.at(last, (events['y'][i:j].astype(int)-ymin,
                             events['x'][i:j].astype(int)-xmin), times[i:j])
        age = query - last
        surface = np.exp(-age / EC_DECAY_S)
        position = estimate_edge(surface, rng)
        positions.append(position + ymin)
    positions = np.asarray(positions)
    valid = np.isfinite(positions)
    if valid.sum() < 8:
        raise ValueError(f'Weighted RANSAC returned only {valid.sum()} usable line locations')
    # Limit interpolation to observed support.
    inside = (grid >= grid[valid][0]) & (grid <= grid[valid][-1])
    grid_inside = grid[inside]
    trace = np.interp(grid_inside, grid[valid], positions[valid])
    if output_dir is not None or return_track:
        track = pd.DataFrame(dict(time_s=grid_inside, y_px=trace))
    if output_dir is not None:
        pd.DataFrame(dict(time_s=grid, observed_y_px=positions)).to_csv(output_dir / 'ec_line_observations.csv', index=False)
        track.to_csv(output_dir / 'ec_line_track.csv', index=False)
    normalized = detrend(trace)
    frequency, decay = matrix_pencil(normalized / np.max(np.abs(normalized)), EC_STEP_S,
                                    matrix_free=matrix_free)
    if not FREQUENCY_BAND_HZ[0] <= frequency <= FREQUENCY_BAND_HZ[1]:
        raise ValueError(f'Matrix Pencil frequency {frequency:g} Hz is outside the search band')
    amplitude, residual = harmonic_readout(grid_inside, trace, frequency)
    result = dict(frequency_hz=frequency, amplitude_px=amplitude, fit_residual_rmse_px=residual,
                  native_samples=int(valid.sum()), total_time_surfaces=len(grid),
                  track_start_s=grid_inside[0], track_end_s=grid_inside[-1], decay_per_s=decay,
                  vertical_track_peak_to_peak_px=np.ptp(trace))
    return (result, track) if return_track else result
