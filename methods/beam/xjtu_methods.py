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
) -> Dict[str, Any]:
    """Fit frequency and exponential decay using notebook variable projection."""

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
        np.linspace(fmin, fmax, 7),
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
