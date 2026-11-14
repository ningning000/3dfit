"""Shared configuration and signal-processing utilities for the three estimators.

This module is frozen from the implementation used to produce the revised-paper
results.  In particular, the frequency reported by 3DFIT is the continuous
optimized frequency; the sampled FFT peak is retained only for visualization
and auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.signal import czt, detrend, find_peaks

try:
    import finufft
except ImportError:  # pragma: no cover - exercised only without FINUFFT
    finufft = None


@dataclass(frozen=True)
class FrozenMethodConfig:
    """Immutable parameters used by all three frozen estimators."""

    roi: tuple[int, int, int, int] = (650, 950, 330, 380)
    duration_s: float = 0.1
    dt_s: float = 0.001
    frequency_search_band_hz: tuple[float, float] | None = None

    gpe_minimum_events: int = 6
    gpe_kernel_size: tuple[int, int] = (77, 77)
    gpe_sigma_px: float = 22.0
    gpe_wavelength_px: float = 62.0
    gpe_aspect_ratio: float = 0.5
    gpe_reliable_percentile: float = 70.0
    gpe_theta_rad: float = np.pi / 2.0

    ect_minimum_events: int = 5
    ect_sigma_bins: float = 0.0
    ect_coordinate: str = "y"

    max_fit_events_per_polarity: int = 200_000
    nufft_step_hz: float = 0.1273
    nufft_offset_hz: float = 0.017
    nufft_top_initials: int = 8
    nufft_eps: float = 1e-7
    initial_decay_per_s: float = 0.05
    decay_bounds_per_s: tuple[float, float] = (0.0, 1.0)
    optimizer_maxiter: int = 1000
    optimizer_maxls: int = 50
    use_analytic_gradient: bool = False
    normal_penalty: float = 1e6
    polarity_disagreement_hz: float = 5.0
    polarity_disagreement_fraction: float = 0.05
    normal_preferred_axis: str = "y"

    @property
    def sampling_hz(self) -> float:
        return 1.0 / self.dt_s

    @property
    def nyquist_hz(self) -> float:
        return 0.5 * self.sampling_hz


def _roi_events(
    raw: np.ndarray,
    config: FrozenMethodConfig,
    polarity: int | None = None,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = config.roi
    mask = (
        (raw["x"] >= xmin)
        & (raw["x"] < xmax)
        & (raw["y"] >= ymin)
        & (raw["y"] < ymax)
    )
    if polarity is not None:
        mask &= raw["p"] == int(polarity)
    return raw[mask]


def _observable_fft_band(
    target_hz: float,
    config: FrozenMethodConfig,
) -> tuple[tuple[float, float], bool]:
    """Return the original notebook FFT band and alias-state flag."""

    target = float(target_hz)
    if config.frequency_search_band_hz is not None:
        lower, upper = map(float, config.frequency_search_band_hz)
        observable_upper = min(config.nyquist_hz, upper)
        if lower >= observable_upper:
            raise RuntimeError(
                "Configured frequency band has no observable FFT interval"
            )
        return (max(0.0, lower), observable_upper), target > config.nyquist_hz

    target_band = (0.75 * target, 1.25 * target)
    if target <= config.nyquist_hz:
        return (
            max(1.0, target_band[0]),
            min(config.nyquist_hz, target_band[1]),
        ), False
    return (1.0, config.nyquist_hz - 1.0), True


def _fft_metrics(
    times: np.ndarray,
    displacement: np.ndarray,
    search_band_hz: tuple[float, float],
) -> dict[str, Any]:
    signal = detrend(np.asarray(displacement, dtype=np.float64))
    dt = float(np.median(np.diff(times)))
    frequencies = np.fft.rfftfreq(len(signal), dt)
    transform = np.fft.rfft(signal)
    magnitude = np.abs(transform)
    amplitude_spectrum = 2.0 * magnitude / len(signal)
    amplitude_spectrum[0] = magnitude[0] / len(signal)
    if len(signal) % 2 == 0:
        amplitude_spectrum[-1] = magnitude[-1] / len(signal)

    valid = (
        (frequencies >= float(search_band_hz[0]))
        & (frequencies <= float(search_band_hz[1]))
    )
    candidates = np.flatnonzero(valid)
    if len(candidates) == 0:
        raise RuntimeError(f"FFT search band {search_band_hz} has no bins")

    peak_index = int(candidates[np.argmax(magnitude[candidates])])
    reported_frequency = float(frequencies[peak_index])
    subbin_offset = 0.0
    if 0 < peak_index < len(magnitude) - 1:
        left, center, right = np.log(
            np.maximum(magnitude[peak_index - 1 : peak_index + 2], 1e-12)
        )
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            subbin_offset = float(
                np.clip(0.5 * (left - right) / denominator, -0.5, 0.5)
            )
            candidate_frequency = frequencies[peak_index] + subbin_offset * float(
                frequencies[1] - frequencies[0]
            )
            if search_band_hz[0] <= candidate_frequency <= search_band_hz[1]:
                reported_frequency = float(candidate_frequency)

    return {
        "frequencies": frequencies,
        "magnitude": magnitude,
        "amplitude_spectrum": amplitude_spectrum,
        "peak_index": peak_index,
        "fft_peak_frequency_hz": float(frequencies[peak_index]),
        "reported_frequency_hz": reported_frequency,
        "amplitude_px": float(amplitude_spectrum[peak_index]),
    }


def spectrum_marker(
    result: Mapping[str, Any],
    frequencies: np.ndarray | None = None,
    magnitude: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return the frequency and height for the spectrum's reported marker.

    The x-coordinate always equals ``reported_frequency_hz``.  For a fitted
    3DFIT frequency between FFT bins, the marker height is linearly
    interpolated from the displayed spectrum.  This keeps the method output,
    plot annotation, and red marker numerically consistent.
    """

    marker_frequency = float(result["reported_frequency_hz"])
    fft = result["fft"]
    if frequencies is None:
        frequencies = np.asarray(fft["frequencies"], dtype=np.float64)
    if magnitude is None:
        magnitude = np.asarray(fft["magnitude"], dtype=np.float64)
    marker_height = float(
        np.interp(marker_frequency, frequencies, magnitude, left=0.0, right=0.0)
    )
    return marker_frequency, marker_height

