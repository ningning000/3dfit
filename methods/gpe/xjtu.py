"""GPE adapter for the XJTU post-impact beam interval."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy.interpolate import interp1d

from ..xjtu_common import fft_metrics


def run_gpe(
    events: np.ndarray,
    segment_start_s: float,
    duration_s: float,
    dt_s: float,
    roi: Tuple[int, int, int, int],
    search_band_hz: Tuple[float, float],
) -> Dict[str, Any]:
    xmin, xmax, ymin, ymax = roi
    positive = events[events["p"] == 1]
    relative_t = positive["t"].astype(np.float64) * 1e-6 - segment_start_s
    frame_count = int(round(duration_s / dt_s))
    frame_index = np.floor(relative_t / dt_s).astype(np.int64)
    x = positive["x"].astype(np.int32) - xmin
    y = positive["y"].astype(np.int32) - ymin
    inside = (frame_index >= 0) & (frame_index < frame_count)
    frame_index, x, y = frame_index[inside], x[inside], y[inside]
    counts = np.bincount(frame_index, minlength=frame_count)
    minimum_events, wavelength = 10, 62.0
    valid_indices = np.flatnonzero(counts >= minimum_events)
    if len(valid_indices) < 0.5 * frame_count:
        raise RuntimeError("GPE has too few valid event frames")
    real_kernel = cv2.getGaborKernel((77, 77), 22.0, 0.0, wavelength, 0.5, 0.0)
    imag_kernel = cv2.getGaborKernel((77, 77), 22.0, 0.0, wavelength, 0.5, np.pi / 2.0)
    responses = []
    for index in valid_indices:
        frame = np.zeros((ymax - ymin, xmax - xmin), dtype=np.float32)
        in_frame = frame_index == index
        np.add.at(frame, (y[in_frame], x[in_frame]), 1.0)
        frame = cv2.GaussianBlur(frame, (5, 5), 0)
        response = cv2.filter2D(frame, cv2.CV_32F, real_kernel) + 1j * cv2.filter2D(frame, cv2.CV_32F, imag_kernel)
        responses.append(response.astype(np.complex64))
    responses = np.asarray(responses)
    if len(valid_indices) != frame_count:
        responses = interp1d(
            valid_indices,
            responses,
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value=(responses[0], responses[-1]),
        )(np.arange(frame_count)).astype(np.complex64)
    strength = np.median(np.abs(responses), axis=0)
    reliable = strength >= np.percentile(strength, 70.0)
    cross = responses[1:] * np.conj(responses[:-1])
    weights = np.sqrt(np.abs(responses[1:]) * np.abs(responses[:-1]))
    increments = np.sum(np.angle(cross)[:, reliable] * weights[:, reliable], axis=1) / (np.sum(weights[:, reliable], axis=1) + 1e-12)
    displacement = np.r_[0.0, np.cumsum(increments)] * wavelength / (2.0 * np.pi)
    times = (np.arange(frame_count, dtype=np.float64) + 0.5) * dt_s
    return {
        "method": "GPE", "times": times, "displacement": displacement,
        "fft": fft_metrics(times, displacement, search_band_hz),
        "event_count": int(len(positive)),
        "valid_window_ratio": float(len(valid_indices) / frame_count),
    }



