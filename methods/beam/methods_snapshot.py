"""Frozen GPE, ECT, and 3DFIT estimators from the first 11-11 notebook cell.

This module separates the estimators from HDF5 loading, plotting, and output
serialization.  The defaults reproduce the first code cell of ``11-11.ipynb``
for the 100 Hz loudspeaker record.  A different experiment may construct a
new :class:`FrozenMethodConfig`, but the configuration itself is immutable.

Frequency contract
------------------
``result["reported_frequency_hz"]`` is the method output.  For 3DFIT it is
the continuous L-BFGS-B fitted frequency, not a later FFT peak.  Plotting code
must call :func:`spectrum_marker`; the returned marker frequency is therefore
identical to the reported method output.  The independently sampled spectrum
peak remains available as ``result["spectrum_peak_frequency_hz"]`` for audit.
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


class ThreeMethodExperiment:
    """Frozen implementations of GPE, ECT, and 3DFIT."""

    def __init__(self, config: FrozenMethodConfig | None = None) -> None:
        self.config = config or FrozenMethodConfig()

    def run_gpe(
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

    def run_ect(
        self,
        raw: np.ndarray,
        reference_us: int,
        target_hz: float,
    ) -> dict[str, Any]:
        config = self.config
        events = _roi_events(raw, config, polarity=1)
        relative_t = (events["t"].astype(np.float64) - reference_us) * 1e-6
        if config.ect_coordinate not in {"x", "y"}:
            raise ValueError("ect_coordinate must be 'x' or 'y'")
        coordinate = events[config.ect_coordinate].astype(np.float64)
        window_count = int(round(config.duration_s / config.dt_s))
        indices = np.floor(relative_t / config.dt_s).astype(np.int64)
        inside = (indices >= 0) & (indices < window_count)
        counts = np.bincount(indices[inside], minlength=window_count)
        sums = np.bincount(
            indices[inside], weights=coordinate[inside], minlength=window_count
        )
        valid = np.flatnonzero(counts >= config.ect_minimum_events)
        if len(valid) < 2:
            raise RuntimeError("ECT has too few valid time windows")
        centroid = np.interp(
            np.arange(window_count, dtype=np.float64),
            valid.astype(np.float64),
            sums[valid] / counts[valid],
        )
        displacement = centroid - np.mean(centroid)
        times = np.arange(window_count, dtype=np.float64) * config.dt_s
        fft_band, aliased = _observable_fft_band(target_hz, config)
        fft = _fft_metrics(times, displacement, fft_band)
        frequency = float(fft["reported_frequency_hz"])
        return {
            "method": "ECT",
            "times": times,
            "displacement": displacement,
            "fft": fft,
            "reported_frequency_hz": frequency,
            "display_frequency_hz": frequency,
            "spectrum_peak_frequency_hz": frequency,
            "amplitude_fft_px": fft["amplitude_px"],
            "event_count": int(len(events)),
            "valid_window_ratio": float(len(valid) / window_count),
            "frequency_is_aliased": aliased,
            "parameters": {
                "window_dt_s": config.dt_s,
                "minimum_events": config.ect_minimum_events,
                "sigma": config.ect_sigma_bins,
                "coordinate": config.ect_coordinate,
            },
        }

    def _fit_3dfit_polarity(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        polarity_mask: np.ndarray,
        reference_time: float,
        search_band_hz: tuple[float, float],
    ) -> dict[str, Any]:
        config = self.config
        full_x, full_y, full_t = (
            x[polarity_mask],
            y[polarity_mask],
            t[polarity_mask],
        )
        if len(full_t) < 100:
            raise RuntimeError("3DFIT has too few events for one polarity")

        stride = max(
            1,
            int(np.ceil(len(full_t) / config.max_fit_events_per_polarity)),
        )
        fit_x, fit_y = full_x[::stride], full_y[::stride]
        elapsed_t = full_t[::stride] - reference_time
        centered_x = fit_x - np.mean(fit_x)
        centered_y = fit_y - np.mean(fit_y)
        covariance = np.cov(np.stack((centered_x, centered_y)))
        _, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        if config.normal_preferred_axis not in {"x", "y"}:
            raise ValueError("normal_preferred_axis must be 'x' or 'y'")
        preferred_index = 0 if config.normal_preferred_axis == "x" else 1
        if normal[preferred_index] < 0:
            normal = -normal
        coordinate = normal[0] * centered_x + normal[1] * centered_y
        coordinate -= np.mean(coordinate)
        coordinate_scale = float(np.std(coordinate))
        if not np.isfinite(coordinate_scale) or coordinate_scale <= 1e-12:
            raise RuntimeError("3DFIT normal coordinate has negligible variance")

        nufft_weights = np.ascontiguousarray(
            (coordinate / coordinate_scale).astype(np.complex128)
        )
        fmin, fmax = map(float, search_band_hz)
        grid_start = fmin + config.nufft_offset_hz
        frequency_grid = np.arange(
            grid_start,
            fmax + 0.5 * config.nufft_step_hz,
            config.nufft_step_hz,
        )
        frequency_grid = frequency_grid[frequency_grid <= fmax]
        if len(frequency_grid) == 0:
            raise RuntimeError("3DFIT search band has no NUFFT grid points")

        if finufft is not None:
            transform = finufft.nufft1d3(
                np.ascontiguousarray(elapsed_t),
                nufft_weights,
                np.ascontiguousarray(2.0 * np.pi * frequency_grid),
                isign=-1,
                eps=config.nufft_eps,
            )
            backend = "finufft_type3"
        else:
            microsecond_step = 1e-6
            sample_index = np.rint(elapsed_t / microsecond_step).astype(np.int64)
            gridded = np.bincount(
                sample_index,
                weights=np.real(nufft_weights),
                minlength=int(sample_index.max()) + 1,
            ) + 1j * np.bincount(
                sample_index,
                weights=np.imag(nufft_weights),
                minlength=int(sample_index.max()) + 1,
            )
            transform = czt(
                gridded,
                m=len(frequency_grid),
                w=np.exp(-2j * np.pi * config.nufft_step_hz * microsecond_step),
                a=np.exp(2j * np.pi * grid_start * microsecond_step),
            )
            backend = "scipy_czt_microsecond_grid"

        power = np.abs(transform)
        separation_hz = max(0.5, 1.0 / max(float(np.ptp(elapsed_t)), 1e-6))
        peaks, _ = find_peaks(
            power,
            distance=max(1, int(round(separation_hz / config.nufft_step_hz))),
        )
        if len(peaks) == 0:
            peaks = np.array([int(np.argmax(power))])
        ordered = peaks[np.argsort(power[peaks])[::-1]]
        initial_frequencies = [
            float(frequency_grid[index])
            for index in ordered[: config.nufft_top_initials]
        ]

        best: tuple[float, np.ndarray, float] | None = None
        for initial_frequency in initial_frequencies:
            spectrum_index = int(
                np.argmin(np.abs(frequency_grid - initial_frequency))
            )
            coefficient = transform[spectrum_index]
            initial_amplitude = (
                2.0 * abs(coefficient) / len(elapsed_t) * coordinate_scale
            )
            initial_phase = float(
                (np.angle(coefficient) - 0.5 * np.pi + np.pi)
                % (2.0 * np.pi)
                - np.pi
            )
            initial = np.array(
                [
                    float(normal[0]),
                    float(normal[1]),
                    max(float(initial_amplitude), 1e-6),
                    initial_frequency,
                    initial_phase,
                    config.initial_decay_per_s,
                    0.0,
                ]
            )

            def objective(model: np.ndarray) -> float:
                a, b, amplitude, frequency, phase, decay, constant = model
                vibration = amplitude * np.exp(-decay * elapsed_t) * np.sin(
                    2.0 * np.pi * frequency * elapsed_t + phase
                )
                residual = a * centered_x + b * centered_y + vibration + constant
                return float(
                    np.mean(residual**2)
                    + config.normal_penalty * (np.hypot(a, b) - 1.0) ** 2
                )

            half_window = max(0.3, 0.01 * initial_frequency)
            bounds = [
                (-1.0, 1.0),
                (-1.0, 1.0),
                (0.0, None),
                (
                    max(fmin, initial_frequency - half_window),
                    min(fmax, initial_frequency + half_window),
                ),
                (-np.pi, np.pi),
                config.decay_bounds_per_s,
                (None, None),
            ]
            optimization = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": config.optimizer_maxiter,
                    "maxls": config.optimizer_maxls,
                },
            )
            if not np.all(np.isfinite(optimization.x)):
                continue
            score = objective(optimization.x)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, optimization.x.copy(), initial_frequency)

        if best is None:
            raise RuntimeError("3DFIT fitting failed for one polarity")
        a, b, amplitude, frequency, phase, decay, constant = best[1]
        return {
            "frequency_hz": float(frequency),
            "amplitude_px": float(abs(amplitude) / np.hypot(a, b)),
            "phase_rad": float(phase),
            "decay_per_s": float(decay),
            "constant": float(constant),
            "event_count": int(len(full_t)),
            "fit_event_count": int(len(elapsed_t)),
            "initial_frequency_hz": float(best[2]),
            "nufft_backend": backend,
        }

    def _event_activity_frequency(
        self,
        events: np.ndarray,
        reference_us: int,
        search_band_hz: tuple[float, float],
    ) -> float:
        config = self.config
        fine_dt_s = 20e-6
        sample_count = int(round(config.duration_s / fine_dt_s))
        relative_t = (events["t"].astype(np.float64) - reference_us) * 1e-6
        indices = np.floor(relative_t / fine_dt_s).astype(np.int64)
        inside = (indices >= 0) & (indices < sample_count)
        signed_weights = np.where(events["p"][inside] == 1, 1.0, -1.0)
        activity = np.bincount(
            indices[inside], weights=signed_weights, minlength=sample_count
        )
        activity = detrend(activity) * np.hanning(sample_count)
        frequencies = np.fft.rfftfreq(sample_count, fine_dt_s)
        magnitude = np.abs(np.fft.rfft(activity))
        valid = (
            (frequencies >= float(search_band_hz[0]))
            & (frequencies <= float(search_band_hz[1]))
        )
        candidates = np.flatnonzero(valid)
        if len(candidates) == 0:
            raise RuntimeError("Event-activity search band has no bins")
        peak = int(candidates[np.argmax(magnitude[candidates])])
        frequency = float(frequencies[peak])
        if 0 < peak < len(magnitude) - 1:
            left, center, right = np.log(
                np.maximum(magnitude[peak - 1 : peak + 2], 1e-12)
            )
            denominator = left - 2.0 * center + right
            if abs(denominator) > 1e-12:
                offset = float(
                    np.clip(0.5 * (left - right) / denominator, -0.5, 0.5)
                )
                frequency += offset * float(frequencies[1] - frequencies[0])
        return frequency

    def run_3dfit(
        self,
        raw: np.ndarray,
        reference_us: int,
        target_hz: float,
    ) -> dict[str, Any]:
        config = self.config
        events = _roi_events(raw, config, polarity=None)
        x = events["x"].astype(np.float64)
        y = events["y"].astype(np.float64)
        p = events["p"].astype(np.int8)
        t = events["t"].astype(np.float64) * 1e-6
        reference_time = reference_us * 1e-6
        if config.frequency_search_band_hz is None:
            initial_search_band = (0.75 * target_hz, 1.25 * target_hz)
        else:
            initial_search_band = tuple(
                map(float, config.frequency_search_band_hz)
            )
        final_search_band = initial_search_band

        positive = self._fit_3dfit_polarity(
            x, y, t, p == 1, reference_time, initial_search_band
        )
        negative = self._fit_3dfit_polarity(
            x, y, t, p == 0, reference_time, initial_search_band
        )
        mean_polarity_frequency = 0.5 * (
            positive["frequency_hz"] + negative["frequency_hz"]
        )
        polarity_disagreement = abs(
            positive["frequency_hz"] - negative["frequency_hz"]
        )
        fallback_seed = np.nan
        fallback_used = bool(
            polarity_disagreement
            > max(
                config.polarity_disagreement_hz,
                config.polarity_disagreement_fraction * mean_polarity_frequency,
            )
        )
        if fallback_used:
            fallback_seed = self._event_activity_frequency(
                events, reference_us, initial_search_band
            )
            half_width = max(10.0, 0.03 * fallback_seed)
            final_search_band = (
                max(initial_search_band[0], fallback_seed - half_width),
                min(initial_search_band[1], fallback_seed + half_width),
            )
            positive = self._fit_3dfit_polarity(
                x, y, t, p == 1, reference_time, final_search_band
            )
            negative = self._fit_3dfit_polarity(
                x, y, t, p == 0, reference_time, final_search_band
            )

        total = positive["event_count"] + negative["event_count"]
        fitted_frequency = float(
            (
                positive["frequency_hz"] * positive["event_count"]
                + negative["frequency_hz"] * negative["event_count"]
            )
            / total
        )
        sample_count = int(round(config.duration_s / config.dt_s))
        times = np.arange(sample_count, dtype=np.float64) * config.dt_s
        positive_displacement = (
            -positive["amplitude_px"]
            * np.exp(-positive["decay_per_s"] * times)
            * np.sin(
                2.0 * np.pi * fitted_frequency * times + positive["phase_rad"]
            )
        )
        negative_displacement = (
            -negative["amplitude_px"]
            * np.exp(-negative["decay_per_s"] * times)
            * np.sin(
                2.0 * np.pi * fitted_frequency * times + positive["phase_rad"]
            )
        )
        displacement = 0.5 * (positive_displacement + negative_displacement)
        displacement -= np.mean(displacement)
        fft_band, aliased_grid = _observable_fft_band(target_hz, config)
        fft = _fft_metrics(times, displacement, fft_band)

        # The continuous fit is the authoritative 3DFIT estimate.  Keep the
        # sampled FFT peak only as diagnostic metadata.
        return {
            "method": "3DFIT",
            "times": times,
            "displacement": displacement,
            "fft": fft,
            "reported_frequency_hz": fitted_frequency,
            "display_frequency_hz": fitted_frequency,
            "spectrum_peak_frequency_hz": float(fft["reported_frequency_hz"]),
            "amplitude_fft_px": fft["amplitude_px"],
            "event_count": int(len(events)),
            "valid_window_ratio": 1.0,
            "frequency_is_aliased": False,
            "displacement_grid_is_aliased": bool(aliased_grid),
            "positive_fit": positive,
            "negative_fit": negative,
            "parameters": {
                "time_step_s": config.dt_s,
                "nufft_step_hz": config.nufft_step_hz,
                "top_initials": config.nufft_top_initials,
                "initial_fit_search_band_hz": initial_search_band,
                "final_fit_search_band_hz": final_search_band,
                "polarity_consistency_fallback_used": fallback_used,
                "event_activity_fallback_seed_hz": fallback_seed,
                "frequency_contract": "continuous_fit_is_reported_and_displayed",
            },
        }
