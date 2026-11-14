"""Event-centroid tracking estimator used in the paper."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..common import FrozenMethodConfig, _fft_metrics, _observable_fft_band, _roi_events


class ECTEstimator:
    """Windowed event-centroid tracking estimator."""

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
