"""ECT adapter for the XJTU post-impact beam interval."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from ..xjtu_common import fft_metrics


def run_ect(
    events: np.ndarray,
    segment_start_s: float,
    duration_s: float,
    dt_s: float,
    roi: Tuple[int, int, int, int],
    search_band_hz: Tuple[float, float],
) -> Dict[str, Any]:
    positive = events[events["p"] == 1]
    relative_t = positive["t"].astype(np.float64) * 1e-6 - segment_start_s
    frame_count = int(round(duration_s / dt_s))
    indices = np.floor(relative_t / dt_s).astype(np.int64)
    inside = (indices >= 0) & (indices < frame_count)
    indices = indices[inside]
    coordinate = positive["x"].astype(np.float64)[inside]
    counts = np.bincount(indices, minlength=frame_count)
    sums = np.bincount(indices, weights=coordinate, minlength=frame_count)
    valid = np.flatnonzero(counts >= 10)
    if len(valid) < 2:
        raise RuntimeError("ECT has too few valid event frames")
    displacement = np.interp(np.arange(frame_count, dtype=np.float64), valid.astype(np.float64), sums[valid] / counts[valid])
    times = (np.arange(frame_count, dtype=np.float64) + 0.5) * dt_s
    return {
        "method": "ECT", "times": times, "displacement": displacement,
        "fft": fft_metrics(times, displacement, search_band_hz),
        "event_count": int(len(positive)),
        "valid_window_ratio": float(len(valid) / frame_count),
    }



