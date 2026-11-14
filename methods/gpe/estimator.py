"""Gabor phase-based event-vibration estimator used in the paper."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.interpolate import interp1d

from ..common import FrozenMethodConfig, _fft_metrics, _observable_fft_band, _roi_events


class GPEEstimator:
    """Frame-based Gabor phase estimator."""

    def __init__(self, config: FrozenMethodConfig) -> None:
        self.config = config

    def run(
        self,
        raw: np.ndarray,
        reference_us: int,
        target_hz: float,
    ) -> dict[str, Any]:
        config = self.config
        events = _roi_events(raw, config, polarity=1)
        xmin, xmax, ymin, ymax = config.roi
        relative_t = (events["t"].astype(np.float64) - reference_us) * 1e-6
        x = events["x"].astype(np.int32) - xmin
        y = events["y"].astype(np.int32) - ymin
        frame_count = int(round(config.duration_s / config.dt_s))
        frame_index = np.floor(relative_t / config.dt_s).astype(np.int64)
        inside = (frame_index >= 0) & (frame_index < frame_count)
        frame_index, x, y = frame_index[inside], x[inside], y[inside]
        counts = np.bincount(frame_index, minlength=frame_count)
        valid_indices = np.flatnonzero(counts >= config.gpe_minimum_events)
        if len(valid_indices) < max(20, int(0.5 * frame_count)):
            raise RuntimeError("GPE has too few valid event frames")

        real_kernel = cv2.getGaborKernel(
            config.gpe_kernel_size,
            config.gpe_sigma_px,
            config.gpe_theta_rad,
            config.gpe_wavelength_px,
            config.gpe_aspect_ratio,
            0.0,
        )
        imag_kernel = cv2.getGaborKernel(
            config.gpe_kernel_size,
            config.gpe_sigma_px,
            config.gpe_theta_rad,
            config.gpe_wavelength_px,
            config.gpe_aspect_ratio,
            np.pi / 2.0,
        )
        valid_responses = []
        for index in valid_indices:
            frame = np.zeros((ymax - ymin, xmax - xmin), dtype=np.float32)
            in_frame = frame_index == index
            np.add.at(frame, (y[in_frame], x[in_frame]), 1.0)
            frame = cv2.GaussianBlur(frame, (5, 5), 0)
            response = cv2.filter2D(
                frame, cv2.CV_32F, real_kernel
            ) + 1j * cv2.filter2D(frame, cv2.CV_32F, imag_kernel)
            valid_responses.append(response.astype(np.complex64))
        valid_responses = np.asarray(valid_responses)

        if len(valid_indices) == frame_count:
            responses = valid_responses
        else:
            interpolator = interp1d(
                valid_indices,
                valid_responses,
                axis=0,
                kind="linear",
                bounds_error=False,
                fill_value=(valid_responses[0], valid_responses[-1]),
            )
            responses = interpolator(np.arange(frame_count)).astype(np.complex64)

        median_strength = np.median(np.abs(responses), axis=0)
        reliable_mask = median_strength >= np.percentile(
            median_strength, config.gpe_reliable_percentile
        )
        cross = responses[1:] * np.conj(responses[:-1])
        increment_maps = np.angle(cross)
        increment_weights = np.sqrt(
            np.abs(responses[1:]) * np.abs(responses[:-1])
        )
        increment = np.sum(
            increment_maps[:, reliable_mask] * increment_weights[:, reliable_mask],
            axis=1,
        ) / (np.sum(increment_weights[:, reliable_mask], axis=1) + 1e-12)
        displacement = (
            np.r_[0.0, np.cumsum(increment)]
            * config.gpe_wavelength_px
            / (2.0 * np.pi)
        )
        times = np.arange(frame_count, dtype=np.float64) * config.dt_s
        fft_band, aliased = _observable_fft_band(target_hz, config)
        fft = _fft_metrics(times, displacement, fft_band)
        frequency = float(fft["reported_frequency_hz"])
        return {
            "method": "GPE",
            "times": times,
            "displacement": displacement,
            "fft": fft,
            "reported_frequency_hz": frequency,
            "display_frequency_hz": frequency,
            "spectrum_peak_frequency_hz": frequency,
            "amplitude_fft_px": fft["amplitude_px"],
            "event_count": int(len(events)),
            "valid_window_ratio": float(len(valid_indices) / frame_count),
            "frequency_is_aliased": aliased,
            "parameters": {
                "frame_dt_s": config.dt_s,
                "minimum_events": config.gpe_minimum_events,
                "wavelength_px": config.gpe_wavelength_px,
                "reliable_mask_percentile": config.gpe_reliable_percentile,
                "missing_frame_interpolation": "nonperiodic_linear",
                "phase_integration": "time_domain_cumsum",
                "temporal_bandpass": None,
            },
        }
