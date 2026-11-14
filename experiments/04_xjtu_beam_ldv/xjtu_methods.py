"""XJTU beam preprocessing, LDV-reference, and plotting helpers.

The three event-based estimators are maintained in their respective method
packages.  This module contains only the experiment-specific impact detection,
LDV processing, ROI selection, and display alignment.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize

from methods.xjtu_common import fft_metrics, quadratic_peak
from methods.gpe.xjtu import run_gpe
from methods.ect.xjtu import run_ect
from methods.three_dfit.xjtu import fit_3dfit_polarity, run_3dfit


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


def detect_ldv_impact(times: np.ndarray, velocity: np.ndarray):
    baseline_mask = times < min(0.5, float(times[-1]) / 4.0)
    baseline_velocity = float(np.median(velocity[baseline_mask]))
    centered = velocity - baseline_velocity
    absolute_velocity = np.abs(centered)
    baseline = absolute_velocity[baseline_mask]
    baseline_median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - baseline_median)))
    threshold = float(baseline_median + 12.0 * max(mad, 1e-12))
    candidates = np.flatnonzero(absolute_velocity > threshold)
    if len(candidates) == 0:
        raise RuntimeError("No impact detected in the LDV signal")
    return float(times[candidates[0]]), baseline_velocity, threshold


def event_impact_from_histogram(
    counts: np.ndarray,
    bin_width_s: float,
    duration_s: float,
) -> Tuple[float, float]:
    centers = (np.arange(len(counts), dtype=np.float64) + 0.5) * bin_width_s
    baseline = counts[centers < min(2.0, 0.4 * duration_s)]
    if len(baseline) == 0:
        raise RuntimeError("No baseline bins for event impact detection")
    mad = float(np.median(np.abs(baseline - np.median(baseline))))
    threshold = float(np.median(baseline) + 20.0 * max(mad, 1.0))
    candidates = np.flatnonzero(counts > threshold)
    if len(candidates) == 0:
        raise RuntimeError("No impact detected in the event stream")
    return float(candidates[0] * bin_width_s), threshold


def select_roi(events: np.ndarray, roi: Tuple[int, int, int, int], minimum_events: int = 1000) -> np.ndarray:
    xmin, xmax, ymin, ymax = roi
    mask = (
        (events["x"] >= xmin) & (events["x"] < xmax)
        & (events["y"] >= ymin) & (events["y"] < ymax)
    )
    selected = events[mask].copy()
    if len(selected) < minimum_events:
        raise RuntimeError("Too few events in the common ROI")
    return selected


def prepare_plot_displacements(results: Dict[str, Dict[str, Any]]) -> None:
    """Mean-center and align signs only; never normalize amplitudes."""

    reference = np.asarray(results["3DFIT"]["displacement"], dtype=np.float64)
    reference -= np.mean(reference)
    for method, result in results.items():
        copied = np.asarray(result["displacement"], dtype=np.float64).copy()
        copied -= np.mean(copied)
        on_reference = np.interp(result["times"], results["3DFIT"]["times"], reference)
        reflected = bool(method != "3DFIT" and np.corrcoef(copied, on_reference)[0, 1] < 0)
        if reflected:
            copied = -copied
        result["plot_displacement"] = copied
        result["plot_direction_reflected"] = reflected


def integrate_ldv_segment(
    full_times: np.ndarray,
    full_velocity: np.ndarray,
    start_s: float,
    duration_s: float,
    baseline_velocity: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = (full_times >= start_s) & (full_times < start_s + duration_s)
    absolute_times = full_times[mask]
    times = absolute_times - start_s
    velocity = full_velocity[mask] - baseline_velocity
    displacement = cumulative_trapezoid(velocity, absolute_times, initial=0.0)
    displacement -= np.mean(displacement)
    return times, velocity, displacement


