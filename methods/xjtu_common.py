"""Shared spectral utilities for the XJTU beam adapters."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import detrend


def quadratic_peak(frequencies: np.ndarray, magnitude: np.ndarray, index: int) -> float:
    frequency = float(frequencies[index])
    if 0 < index < len(magnitude) - 1:
        left, center, right = np.log(np.maximum(magnitude[index - 1:index + 2], 1e-15))
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-15:
            offset = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
            frequency += offset * float(frequencies[1] - frequencies[0])
    return frequency


def fft_metrics(
    times: np.ndarray,
    displacement: np.ndarray,
    search_band_hz: Tuple[float, float],
) -> Dict[str, Any]:
    times = np.asarray(times, dtype=np.float64)
    signal = detrend(np.asarray(displacement, dtype=np.float64), type="linear")
    dt = float(np.median(np.diff(times)))
    window = np.hanning(len(signal))
    transform = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(len(signal), dt)
    magnitude = np.abs(transform)
    amplitude_spectrum = 2.0 * magnitude / max(float(np.sum(window)), 1e-15)
    amplitude_spectrum[0] = magnitude[0] / max(float(np.sum(window)), 1e-15)
    if len(signal) % 2 == 0:
        amplitude_spectrum[-1] *= 0.5
    valid = (frequencies >= float(search_band_hz[0])) & (frequencies <= float(search_band_hz[1]))
    candidates = np.flatnonzero(valid)
    if len(candidates) == 0:
        raise RuntimeError("The frequency search band contains no FFT bins")
    peak_index = int(candidates[np.argmax(magnitude[candidates])])
    return {
        "frequencies": frequencies,
        "magnitude": magnitude,
        "amplitude_spectrum": amplitude_spectrum,
        "peak_index": peak_index,
        "frequency_hz": quadratic_peak(frequencies, magnitude, peak_index),
        "amplitude": float(amplitude_spectrum[peak_index]),
    }


