"""3DFIT adapter for direct fitting of XJTU beam events."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import find_peaks

try:
    import finufft
except ImportError:  # pragma: no cover
    finufft = None

from ..xjtu_common import fft_metrics


def fit_3dfit_polarity(
    events: np.ndarray,
    polarity: int,
    segment_start_s: float,
    search_band_hz: Tuple[float, float],
    decay_bounds_per_s: Tuple[float, float],
    maximum_fit_events: int = 200000,
    use_analytic_gradient: bool = False,
) -> Dict[str, Any]:
    selected = events[events["p"] == int(polarity)]
    if len(selected) < 1000:
        raise RuntimeError("3DFIT has too few events for one polarity")
    stride = max(1, int(np.ceil(len(selected) / maximum_fit_events)))
    fit_events = selected[::stride]
    x = fit_events["x"].astype(np.float64)
    y = fit_events["y"].astype(np.float64)
    elapsed = fit_events["t"].astype(np.float64) * 1e-6 - segment_start_s
    centered_x, centered_y = x - np.mean(x), y - np.mean(y)
    covariance = np.cov(np.stack((centered_x, centered_y)))
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if normal[0] < 0:
        normal = -normal
    coordinate = normal[0] * centered_x + normal[1] * centered_y
    coordinate -= np.mean(coordinate)
    coordinate_scale = float(np.std(coordinate))
    weights = np.ascontiguousarray((coordinate / max(coordinate_scale, 1e-12)).astype(np.complex128))
    fmin, fmax = map(float, search_band_hz)
    step_hz = 0.02
    frequency_grid = np.arange(fmin, fmax + 0.5 * step_hz, step_hz)
    if finufft is not None:
        transform = finufft.nufft1d3(
            np.ascontiguousarray(elapsed),
            weights,
            np.ascontiguousarray(2.0 * np.pi * frequency_grid),
            isign=-1,
            eps=1e-7,
        )
        backend = "finufft_type3"
    else:  # pragma: no cover
        transform = np.array([
            np.sum(weights * np.exp(-2j * np.pi * frequency * elapsed))
            for frequency in frequency_grid
        ])
        backend = "direct_nonuniform_dft"
    power = np.abs(transform)
    peaks, _ = find_peaks(power, distance=max(1, int(round(0.5 / step_hz))))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(power))])
    ordered = peaks[np.argsort(power[peaks])[::-1]][:5]
    best = None
    for spectrum_index in ordered:
        initial_frequency = float(frequency_grid[spectrum_index])
        coefficient = transform[spectrum_index]
        initial_amplitude = max(2.0 * abs(coefficient) / len(elapsed) * coordinate_scale, 1e-6)
        initial_phase = float((np.angle(coefficient) - 0.5 * np.pi + np.pi) % (2.0 * np.pi) - np.pi)
        initial = np.array([
            float(normal[0]), float(normal[1]), initial_amplitude,
            initial_frequency, initial_phase, 1.0, 0.0,
        ])

        def objective(model: np.ndarray):
            a, b, amplitude, frequency, phase, decay, constant = model
            envelope = np.exp(-decay * elapsed)
            angle = 2.0 * np.pi * frequency * elapsed + phase
            sine = np.sin(angle)
            cosine = np.cos(angle)
            vibration = amplitude * envelope * sine
            residual = a * centered_x + b * centered_y + vibration + constant
            normal_length = np.hypot(a, b)
            score = float(np.mean(residual ** 2) + 1e6 * (normal_length - 1.0) ** 2)
            if not use_analytic_gradient:
                return score
            mean_factor = 2.0 / len(residual)
            penalty_factor = 0.0 if normal_length <= 1e-15 else 2e6 * (normal_length - 1.0) / normal_length
            common_frequency = amplitude * envelope * cosine
            gradient = np.array([
                mean_factor * np.dot(residual, centered_x) + penalty_factor * a,
                mean_factor * np.dot(residual, centered_y) + penalty_factor * b,
                mean_factor * np.dot(residual, envelope * sine),
                mean_factor * np.dot(residual, common_frequency * (2.0 * np.pi * elapsed)),
                mean_factor * np.dot(residual, common_frequency),
                mean_factor * np.dot(residual, -amplitude * elapsed * envelope * sine),
                mean_factor * np.sum(residual),
            ], dtype=np.float64)
            return score, gradient

        half_width = min(1.0, 0.25 * (fmax - fmin))
        bounds = [
            (-1.0, 1.0), (-1.0, 1.0), (0.0, None),
            (max(fmin, initial_frequency - half_width), min(fmax, initial_frequency + half_width)),
            (-np.pi, np.pi), decay_bounds_per_s, (None, None),
        ]
        optimization = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True if use_analytic_gradient else None,
            bounds=bounds,
            options={"maxiter": 800, "maxls": 50},
        )
        if np.all(np.isfinite(optimization.x)):
            evaluated = objective(optimization.x)
            score = float(evaluated[0] if use_analytic_gradient else evaluated)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, optimization.x.copy(), initial_frequency)
    if best is None:
        raise RuntimeError("3DFIT optimization failed")
    a, b, amplitude, frequency, phase, decay, _ = best[1]
    return {
        "frequency_hz": float(frequency),
        "amplitude_px": float(abs(amplitude) / np.hypot(a, b)),
        "phase_rad": float(phase),
        "decay_per_s": float(decay),
        "normal": (float(a), float(b)),
        "event_count": int(len(selected)),
        "fit_event_count": int(len(fit_events)),
        "initial_frequency_hz": float(best[2]),
        "objective": float(best[0]),
        "backend": backend,
    }


def run_3dfit(
    events: np.ndarray,
    segment_start_s: float,
    duration_s: float,
    dt_s: float,
    search_band_hz: Tuple[float, float],
    decay_bounds_per_s: Tuple[float, float],
    maximum_fit_events_per_polarity: int = 200000,
    use_analytic_gradient: bool = False,
) -> Dict[str, Any]:
    positive = fit_3dfit_polarity(
        events, 1, segment_start_s, search_band_hz, decay_bounds_per_s,
        maximum_fit_events=maximum_fit_events_per_polarity,
        use_analytic_gradient=use_analytic_gradient,
    )
    negative = fit_3dfit_polarity(
        events, 0, segment_start_s, search_band_hz, decay_bounds_per_s,
        maximum_fit_events=maximum_fit_events_per_polarity,
        use_analytic_gradient=use_analytic_gradient,
    )
    dominant_name, dominant = max(
        (("positive", positive), ("negative", negative)),
        key=lambda item: item[1]["event_count"],
    )
    frequency = float(dominant["frequency_hz"])
    amplitude = float(dominant["amplitude_px"])
    decay = float(dominant["decay_per_s"])
    phase = float(dominant["phase_rad"])
    frame_count = int(round(duration_s / dt_s))
    times = (np.arange(frame_count, dtype=np.float64) + 0.5) * dt_s
    displacement = -amplitude * np.exp(-decay * times) * np.sin(2.0 * np.pi * frequency * times + phase)
    return {
        "method": "3DFIT", "times": times, "displacement": displacement,
        "fft": fft_metrics(times, displacement, search_band_hz),
        "reported_frequency_hz": frequency,
        "fitted_amplitude_px": amplitude,
        "native_decay_per_s": decay,
        "event_count": int(len(events)), "valid_window_ratio": 1.0,
        "positive_fit": positive, "negative_fit": negative,
        "dominant_polarity": dominant_name,
        "polarity_frequency_disagreement_hz": abs(positive["frequency_hz"] - negative["frequency_hz"]),
        "frequency_fusion": "dominant_event_count_polarity",
    }



