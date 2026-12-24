from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.signal import detrend

def fit_damped_sinusoid(
    times: np.ndarray,
    signal: np.ndarray,
    search_band_hz: Tuple[float, float],
    initial_frequency_hz: float,
    decay_bounds_per_s: Tuple[float, float] = (0.0, 20.0),
    *, grid_size: int = 5,
) -> Dict[str, Any]:
    """Fit frequency and exponential decay using variable projection."""

    times = np.asarray(times, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(signal)
    times, signal = times[finite], signal[finite]
    if len(times) < 20:
        raise RuntimeError("Too few samples for the damped-sinusoid fit")
    elapsed = times - times[0]
    signal_scale = float(np.std(signal))
    if signal_scale <= 1e-15:
        raise RuntimeError("Signal variance is too small for the decay fit")
    normalized = signal / signal_scale
    fmin, fmax = map(float, search_band_hz)

    def solve_linear(frequency_hz: float, decay_per_s: float):
        envelope = np.exp(-decay_per_s * elapsed)
        angle = 2.0 * np.pi * frequency_hz * elapsed
        design = np.column_stack((
            envelope * np.sin(angle), envelope * np.cos(angle),
            np.ones_like(elapsed), elapsed,
        ))
        coefficients, _, _, _ = np.linalg.lstsq(design, normalized, rcond=None)
        fitted = design @ coefficients
        residual = normalized - fitted
        return float(np.mean(residual ** 2)), coefficients, fitted

    def objective(parameters: np.ndarray) -> float:
        return solve_linear(float(parameters[0]), float(parameters[1]))[0]

    # The method estimate is the main seed.  Additional seeds protect the LDV
    # fit against a poor FFT seed without using an event-method answer.
    frequency_seeds = np.unique(np.r_[
        np.clip(float(initial_frequency_hz), fmin, fmax),
        np.linspace(fmin, fmax, grid_size),
    ])
    decay_seeds = (0.0, 0.25, 0.75, 1.5, 3.0, 6.0, 12.0)
    best = None
    for frequency_seed in frequency_seeds:
        for decay_seed in decay_seeds:
            optimization = minimize(
                objective,
                np.array([frequency_seed, decay_seed]),
                method="L-BFGS-B",
                bounds=((fmin, fmax), decay_bounds_per_s),
                options={"maxiter": 300, "ftol": 1e-12},
            )
            if np.all(np.isfinite(optimization.x)):
                score = objective(optimization.x)
                if best is None or score < best[0]:
                    best = (score, optimization.x.copy())
    if best is None:
        raise RuntimeError("Damped-sinusoid fit failed")
    frequency_hz, decay_per_s = map(float, best[1])
    _, coefficients, fitted_normalized = solve_linear(frequency_hz, decay_per_s)
    fitted = fitted_normalized * signal_scale
    residual = signal - fitted
    total = float(np.sum((signal - np.mean(signal)) ** 2))
    r_squared = 1.0 - float(np.sum(residual ** 2)) / max(total, 1e-15)
    damped_angular_frequency = 2.0 * np.pi * frequency_hz
    damping_ratio = decay_per_s / np.sqrt(damped_angular_frequency ** 2 + decay_per_s ** 2)
    return {
        "frequency_hz": frequency_hz,
        "decay_per_s": decay_per_s,
        "damping_ratio": float(damping_ratio),
        "amplitude_at_segment_start": float(np.hypot(coefficients[0], coefficients[1]) * signal_scale),
        "r_squared": float(r_squared),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "times": times.copy(),
        "fitted_signal": fitted,
    }


def xjtu_quadratic_peak(frequencies, magnitude, index):
    frequency = float(frequencies[index])
    if 0 < index < len(magnitude) - 1:
        left, center, right = np.log(np.maximum(
            magnitude[index - 1:index + 2], 1e-15))
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-15:
            offset = float(np.clip(
                0.5 * (left - right) / denominator, -0.5, 0.5))
            frequency += offset * float(frequencies[1] - frequencies[0])
    return frequency

def xjtu_fft_metrics(times, displacement, search_band_hz):
    times = np.asarray(times, dtype=np.float64)
    signal = detrend(np.asarray(displacement, dtype=np.float64), type='linear')
    dt = float(np.median(np.diff(times)))
    window = np.hanning(len(signal))
    transform = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(len(signal), dt)
    magnitude = np.abs(transform)
    amplitude_spectrum = 2.0 * magnitude / max(float(np.sum(window)), 1e-15)
    amplitude_spectrum[0] = magnitude[0] / max(float(np.sum(window)), 1e-15)
    if len(signal) % 2 == 0:
        amplitude_spectrum[-1] *= 0.5
    valid = ((frequencies >= float(search_band_hz[0]))
             & (frequencies <= float(search_band_hz[1])))
    candidates = np.flatnonzero(valid)
    if len(candidates) == 0:
        raise RuntimeError(f'频谱搜索范围{search_band_hz}中没有频点')
    peak_index = int(candidates[np.argmax(magnitude[candidates])])
    return {
        'frequencies': frequencies,
        'magnitude': magnitude,
        'amplitude_spectrum': amplitude_spectrum,
        'peak_index': peak_index,
        'frequency_hz': xjtu_quadratic_peak(
            frequencies, magnitude, peak_index),
        'amplitude': float(amplitude_spectrum[peak_index]),
    }

def xjtu_detect_ldv_impact(times, velocity):
    baseline_mask = times < min(0.5, float(times[-1]) / 4.0)
    baseline_velocity = float(np.median(velocity[baseline_mask]))
    centered = velocity - baseline_velocity
    absolute_velocity = np.abs(centered)
    baseline = absolute_velocity[baseline_mask]
    baseline_median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - baseline_median)))
    # 直接在原始速度上检测，避免Hilbert包络在锤击前的非因果前振铃。
    threshold = float(baseline_median + 12.0 * max(mad, 1e-12))
    candidates = np.flatnonzero(absolute_velocity > threshold)
    if len(candidates) == 0:
        raise RuntimeError('LDV信号中未检测到锤击')
    return (float(times[candidates[0]]), baseline_velocity,
            absolute_velocity, threshold)

def xjtu_detect_event_impact(events):
    times = events['t'].astype(np.float64) * 1e-6
    bin_width_s = 0.005
    edges = np.arange(0.0, float(times[-1]) + bin_width_s, bin_width_s)
    counts, _ = np.histogram(times, bins=edges)
    centers = edges[:-1] + 0.5 * bin_width_s
    baseline = counts[centers < min(2.0, 0.4 * float(times[-1]))]
    mad = float(np.median(np.abs(baseline - np.median(baseline))))
    threshold = float(np.median(baseline) + 20.0 * max(mad, 1.0))
    candidates = np.flatnonzero(counts > threshold)
    if len(candidates) == 0:
        raise RuntimeError('事件流中未检测到锤击')
    return float(edges[candidates[0]]), centers, counts, threshold

def xjtu_select_roi_window(events, start_s, duration_s, roi):
    xmin, xmax, ymin, ymax = roi
    start_us = round(start_s * 1e6)
    end_us = start_us + round(duration_s * 1e6)
    mask = (
        (events['t'] >= start_us) & (events['t'] < end_us)
        & (events['x'] >= xmin) & (events['x'] < xmax)
        & (events['y'] >= ymin) & (events['y'] < ymax))
    selected = events[mask].copy()
    if len(selected) < 1000:
        raise RuntimeError(f'公共ROI {roi}内锤击后事件不足')
    return selected

def xjtu_pack_events(events):
    packed = np.empty(len(events), dtype=[(k, events.dtype.fields[k][0]) for k in events.dtype.names])
    for key in events.dtype.names:
        packed[key] = events[key]
    return packed
