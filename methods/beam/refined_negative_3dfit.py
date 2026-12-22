"""Refine initialization and convergence for the fixed-negative beam estimator."""

import finufft
import numpy as np
from scipy.optimize import minimize
from scipy.signal import find_peaks


DECAY_STARTS_PER_S = (0.1, 0.5, 1.0, 2.0)
SOLVER_OPTIONS = dict(maxiter=1600, maxls=50, ftol=1e-13, gtol=1e-7)
NORMAL_PENALTY = 1e6
TIME_WEIGHT_BIN_S = 0.15
TIME_WEIGHT_LIMITS = (0.5, 2.0)


def loss_and_gradient(parameters, x, y, time_s, angular_time, sample_weights=None):
    """3DFIT squared residual and gradient with optional mean-one weights."""
    a, b, amplitude, frequency, phase, decay, offset = parameters
    angle = frequency * angular_time + phase
    envelope = np.exp(-decay * time_s)
    sinusoid = envelope * np.sin(angle)
    motion = amplitude * sinusoid
    phase_derivative = amplitude * envelope * np.cos(angle)
    residual = a * x + b * y + motion + offset
    weighted_residual = residual if sample_weights is None else sample_weights * residual
    norm = np.hypot(a, b)
    norm_error = norm - 1.0
    penalty_gradient = 2.0 * NORMAL_PENALTY * norm_error / norm if norm else 0.0
    loss = np.dot(weighted_residual, residual) / residual.size + NORMAL_PENALTY * norm_error**2
    gradient = (2.0 / residual.size) * np.array([
        np.dot(weighted_residual, x),
        np.dot(weighted_residual, y),
        np.dot(weighted_residual, sinusoid),
        np.dot(weighted_residual, angular_time * phase_derivative),
        np.dot(weighted_residual, phase_derivative),
        -np.dot(weighted_residual, time_s * motion),
        weighted_residual.sum(),
    ])
    gradient[:2] += penalty_gradient * parameters[:2]
    return float(loss), gradient


def fit_negative_events(events, segment_start_s, search_hz, decay_bounds, max_fit_events):
    """Read the native frequency, amplitude and decay from the joint fit."""
    if len(events) < 1000 or np.any(events['p'] != 0):
        raise ValueError('The beam fit requires at least 1000 negative events')
    stride = max(1, int(np.ceil(len(events) / max_fit_events)))
    samples = events[::stride]
    x = samples['x'].astype(np.float64)
    y = samples['y'].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    time_s = samples['t'].astype(np.float64) * 1e-6 - segment_start_s
    angular_time = 2.0 * np.pi * time_s
    _, eigenvectors = np.linalg.eigh(np.cov(np.stack((x, y))))
    normal = eigenvectors[:, 0]
    if normal[0] < 0:
        normal = -normal
    projected = normal[0] * x + normal[1] * y
    centered = projected - projected.mean()
    scale = max(float(centered.std()), 1e-12)
    fmin, fmax = search_hz
    step_hz = 0.020
    grid = np.arange(fmin, fmax + 0.5 * step_hz, step_hz)
    spectrum = finufft.nufft1d3(
        time_s, (centered / scale).astype(np.complex128), 2.0 * np.pi * grid,
        isign=-1, eps=1e-7, nthreads=1,
    )
    magnitude = np.abs(spectrum)
    peaks, _ = find_peaks(magnitude, distance=int(round(0.5 / step_hz)))
    if not len(peaks):
        peaks = np.array([np.argmax(magnitude)])
    peaks = peaks[np.argsort(magnitude[peaks])[::-1][:5]]
    half_width = min(1.0, 0.25 * (fmax - fmin))
    attempts = []
    best = None
    ones = np.ones_like(time_s)
    for peak in peaks:
        frequency = float(grid[peak])
        bounds = [
            (-1.0, 1.0), (-1.0, 1.0), (0.0, None),
            (max(fmin, frequency - half_width), min(fmax, frequency + half_width)),
            (-np.pi, np.pi), decay_bounds, (None, None),
        ]
        sin_term = np.sin(frequency * angular_time)
        cos_term = np.cos(frequency * angular_time)
        spectral_phase = (np.angle(spectrum[peak]) + 0.5 * np.pi) % (2.0 * np.pi) - np.pi
        initials = [('legacy_seed', np.array([
            *normal, max(2.0 * magnitude[peak] / len(time_s) * scale, 1e-6),
            frequency, spectral_phase, 1.0, 0.0,
        ]))]
        for decay in DECAY_STARTS_PER_S:
            envelope = np.exp(-decay * time_s)
            design = np.column_stack((envelope * sin_term, envelope * cos_term, ones))
            sine, cosine, offset = np.linalg.lstsq(design, -projected, rcond=None)[0]
            initials.append(('linear_seed', np.array([
                *normal, max(np.hypot(sine, cosine), 1e-6), frequency,
                np.arctan2(cosine, sine), decay, offset,
            ])))
        for seed_kind, initial in initials:
            result = minimize(
                loss_and_gradient, initial, args=(x, y, time_s, angular_time),
                method='L-BFGS-B', jac=True, bounds=bounds, options=SOLVER_OPTIONS,
            )
            finite = np.isfinite(result.fun) and np.isfinite(result.x).all() and np.isfinite(result.jac).all()
            projected_gradient = result.jac.copy()
            for index, (lower, upper) in enumerate(bounds):
                if ((lower is not None and result.x[index] <= lower and projected_gradient[index] > 0)
                        or (upper is not None and result.x[index] >= upper and projected_gradient[index] < 0)):
                    projected_gradient[index] = 0.0
            diagnostics = dict(
                seed=seed_kind, initial_frequency_hz=frequency, initial_decay_per_s=float(initial[5]),
                converged=bool(result.success and finite), status=int(result.status),
                message=str(result.message), iterations=int(result.nit),
                loss=float(result.fun) if finite else None,
                projected_gradient_max=float(np.max(np.abs(projected_gradient))) if finite else None,
            )
            attempts.append(diagnostics)
            if diagnostics['converged'] and (best is None or result.fun < best[0].fun):
                best = result, len(attempts) - 1
    if best is None:
        return None, attempts
    result, chosen = best
    a, b, amplitude, frequency, phase, decay, offset = map(float, result.x)
    return dict(
        frequency_hz=frequency, amplitude_px=abs(amplitude) / np.hypot(a, b),
        decay_per_s=decay, phase_rad=phase, normal=[a, b], offset=offset,
        event_count=len(events), fit_event_count=len(samples), stride=stride,
        chosen_attempt=chosen, loss=float(result.fun),
    ), attempts


def time_bin_weights(time_s, bin_s, bin_count):
    """Return mean-one event weights and their time-bin diagnostics."""
    bin_ids = np.clip(np.floor(time_s / bin_s).astype(int), 0, bin_count - 1)
    counts = np.bincount(bin_ids, minlength=bin_count)
    typical_count = np.median(counts[counts > 0])
    weights = np.clip(np.sqrt(typical_count / counts[bin_ids]), *TIME_WEIGHT_LIMITS)
    weights /= weights.mean()
    return weights, bin_ids, counts


def refine_with_time_weights(events, segment_start_s, duration_s, search_hz, decay_bounds, seed):
    """Refit the original surface using only inverse-square-root time-bin weights."""
    saved_fit = seed['fit']
    stride = saved_fit['stride']
    samples = events[::stride]
    if len(events) != saved_fit['event_count'] or len(samples) != saved_fit['fit_event_count']:
        raise ValueError('The weighted fit must retain the same events as its starting fit')
    x = samples['x'].astype(np.float64)
    y = samples['y'].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    time_s = samples['t'].astype(np.float64) * 1e-6 - segment_start_s
    angular_time = 2.0 * np.pi * time_s

    # Counts are used for weights only. The residual is evaluated at each original timestamp.
    bin_count = int(np.ceil(duration_s / TIME_WEIGHT_BIN_S))
    weights, bin_ids, counts = time_bin_weights(time_s, TIME_WEIGHT_BIN_S, bin_count)

    a, b = saved_fit['normal']
    initial = np.array([
        a, b, saved_fit['amplitude_px'] * np.hypot(a, b), saved_fit['frequency_hz'],
        saved_fit['phase_rad'], saved_fit['decay_per_s'], saved_fit['offset'],
    ])
    initial_frequency = seed['attempts'][saved_fit['chosen_attempt']]['initial_frequency_hz']
    fmin, fmax = search_hz
    half_width = min(1.0, 0.25 * (fmax - fmin))
    bounds = [
        (-1.0, 1.0), (-1.0, 1.0), (0.0, None),
        (max(fmin, initial_frequency - half_width), min(fmax, initial_frequency + half_width)),
        (-np.pi, np.pi), decay_bounds, (None, None),
    ]
    result = minimize(
        loss_and_gradient, initial, args=(x, y, time_s, angular_time, weights),
        method='L-BFGS-B', jac=True, bounds=bounds, options=SOLVER_OPTIONS,
    )
    finite = np.isfinite(result.fun) and np.isfinite(result.x).all() and np.isfinite(result.jac).all()
    diagnostics = dict(
        converged=bool(result.success and finite), status=int(result.status),
        message=str(result.message), iterations=int(result.nit),
        loss=float(result.fun) if finite else None,
        bin_event_counts=counts.tolist(),
        bin_weights=np.divide(np.bincount(bin_ids, weights=weights, minlength=bin_count), counts,
                              out=np.zeros(bin_count), where=counts > 0).tolist(),
        fit_event_count=len(samples), initial_frequency_hz=float(initial_frequency),
    )
    if not diagnostics['converged']:
        return None, diagnostics
    a, b, amplitude, frequency, phase, decay, offset = map(float, result.x)
    fit = dict(
        frequency_hz=frequency, amplitude_px=abs(amplitude) / np.hypot(a, b),
        decay_per_s=decay, phase_rad=phase, normal=[a, b], offset=offset,
    )
    return fit, diagnostics
