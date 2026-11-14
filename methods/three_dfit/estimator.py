"""Continuous raw-event 3DFIT estimator used in the revised paper."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.signal import czt, detrend, find_peaks

from ..common import (
    FrozenMethodConfig,
    _fft_metrics,
    _observable_fft_band,
    _roi_events,
    finufft,
)


class ThreeDFITEstimator:
    """Fit a continuous damped-oscillatory surface directly to raw events."""

    def __init__(self, config: FrozenMethodConfig) -> None:
        self.config = config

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

            def objective(model: np.ndarray):
                a, b, amplitude, frequency, phase, decay, constant = model
                envelope = np.exp(-decay * elapsed_t)
                angle = 2.0 * np.pi * frequency * elapsed_t + phase
                sine = np.sin(angle)
                cosine = np.cos(angle)
                vibration = amplitude * envelope * sine
                residual = a * centered_x + b * centered_y + vibration + constant
                normal_length = np.hypot(a, b)
                score = float(
                    np.mean(residual**2)
                    + config.normal_penalty * (normal_length - 1.0) ** 2
                )
                if not config.use_analytic_gradient:
                    return score
                mean_factor = 2.0 / len(residual)
                if normal_length > 1e-15:
                    penalty_factor = (
                        2.0
                        * config.normal_penalty
                        * (normal_length - 1.0)
                        / normal_length
                    )
                else:
                    penalty_factor = 0.0
                common_frequency = amplitude * envelope * cosine
                gradient = np.array(
                    [
                        mean_factor * np.dot(residual, centered_x) + penalty_factor * a,
                        mean_factor * np.dot(residual, centered_y) + penalty_factor * b,
                        mean_factor * np.dot(residual, envelope * sine),
                        mean_factor * np.dot(
                            residual, common_frequency * (2.0 * np.pi * elapsed_t)
                        ),
                        mean_factor * np.dot(residual, common_frequency),
                        mean_factor * np.dot(
                            residual, -amplitude * elapsed_t * envelope * sine
                        ),
                        mean_factor * np.sum(residual),
                    ],
                    dtype=np.float64,
                )
                return score, gradient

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
                jac=True if config.use_analytic_gradient else None,
                bounds=bounds,
                options={
                    "maxiter": config.optimizer_maxiter,
                    "maxls": config.optimizer_maxls,
                },
            )
            if not np.all(np.isfinite(optimization.x)):
                continue
            evaluated = objective(optimization.x)
            score = float(evaluated[0] if config.use_analytic_gradient else evaluated)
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

    def run(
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
