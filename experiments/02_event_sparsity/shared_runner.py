"""Run Experiment 03: real-event sparsity on the 300 Hz loudspeaker record."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp03-sparsity")

import cv2
import h5py
import matplotlib
import numpy as np
import pandas as pd
import scipy

CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR
WORKSPACE_ROOT = CODE_DIR.parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from methods import FrozenMethodConfig, ThreeMethodExperiment
from plot_results import make_plots


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_roi_events(
    path: Path, roi: tuple[int, int, int, int], duration_s: float
) -> tuple[np.ndarray, int, dict[str, Any]]:
    xmin, xmax, ymin, ymax = roi
    selected: list[np.ndarray] = []
    with h5py.File(path, "r") as handle:
        events = handle["CD/events"]
        full_event_count = int(len(events))
        reference_us = int(events[0]["t"])
        full_duration_s = (int(events[-1]["t"]) - reference_us) * 1e-6
        end_us = reference_us + int(round(duration_s * 1e6))
        for start in range(0, len(events), 1_000_000):
            chunk = events[start : start + 1_000_000]
            in_time = chunk["t"] < end_us
            if not np.any(in_time):
                break
            window = chunk[in_time]
            in_roi = (
                (window["x"] >= xmin)
                & (window["x"] < xmax)
                & (window["y"] >= ymin)
                & (window["y"] < ymax)
            )
            if np.any(in_roi):
                selected.append(window[in_roi])
            if not np.all(in_time):
                break
    if not selected:
        raise RuntimeError(f"No events in ROI {roi}: {path}")
    raw = np.concatenate(selected)
    return raw, reference_us, {
        "full_file_event_count": full_event_count,
        "full_file_duration_s": full_duration_s,
        "roi_event_count": int(len(raw)),
        "positive_roi_event_count": int(np.count_nonzero(raw["p"] == 1)),
        "negative_roi_event_count": int(np.count_nonzero(raw["p"] == 0)),
    }


def nested_polarity_orders(raw: np.ndarray, seed: int) -> dict[int, np.ndarray]:
    """Return fixed random orders so every lower retention is a true subset."""

    orders: dict[int, np.ndarray] = {}
    for polarity in (0, 1):
        indices = np.flatnonzero(raw["p"] == polarity)
        rng = np.random.default_rng(seed + polarity)
        orders[polarity] = rng.permutation(indices)
    return orders


def retain_events(
    raw: np.ndarray, orders: dict[int, np.ndarray], retention_percent: float
) -> tuple[np.ndarray, np.ndarray]:
    fraction = float(retention_percent) / 100.0
    retained_parts = []
    for polarity in (0, 1):
        order = orders[polarity]
        count = max(1, int(round(fraction * len(order))))
        retained_parts.append(order[:count])
    retained_indices = np.sort(np.concatenate(retained_parts))
    return raw[retained_indices], retained_indices


def estimator_config(
    config: dict[str, Any], dt_s: float
) -> FrozenMethodConfig:
    method = config["method_parameters"]
    return FrozenMethodConfig(
        roi=tuple(config["roi"]),
        duration_s=float(config["duration_s"]),
        dt_s=float(dt_s),
        frequency_search_band_hz=tuple(config["frequency_search_band_hz"]),
        gpe_minimum_events=int(method["gpe_minimum_events"]),
        gpe_kernel_size=tuple(method["gpe_kernel_size"]),
        gpe_sigma_px=float(method["gpe_sigma_px"]),
        gpe_wavelength_px=float(method["gpe_wavelength_px"]),
        gpe_aspect_ratio=float(method["gpe_aspect_ratio"]),
        gpe_reliable_percentile=float(method["gpe_reliable_percentile"]),
        gpe_theta_rad=float(method["gpe_theta_rad"]),
        ect_minimum_events=int(method["ect_minimum_events"]),
        ect_sigma_bins=float(method["ect_sigma_bins"]),
        ect_coordinate=str(method["ect_coordinate"]),
        max_fit_events_per_polarity=int(method["max_fit_events_per_polarity"]),
        nufft_step_hz=float(method["nufft_step_hz"]),
        nufft_offset_hz=float(method["nufft_offset_hz"]),
        nufft_top_initials=int(method["nufft_top_initials"]),
        nufft_eps=float(method["nufft_eps"]),
        initial_decay_per_s=float(method["initial_decay_per_s"]),
        decay_bounds_per_s=tuple(method["decay_bounds_per_s"]),
        optimizer_maxiter=int(method["optimizer_maxiter"]),
        optimizer_maxls=int(method["optimizer_maxls"]),
        normal_penalty=float(method["normal_penalty"]),
        normal_preferred_axis=str(method["normal_preferred_axis"]),
    )


def retention_tag(value: float) -> str:
    return f"p{value:g}".replace(".", "p")


def save_signal(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fft = result["fft"]
    payload = {
        "times": np.asarray(result["times"]),
        "displacement": np.asarray(result["displacement"]),
        "frequencies": np.asarray(fft["frequencies"]),
        "magnitude": np.asarray(fft["magnitude"]),
        "amplitude_spectrum": np.asarray(fft["amplitude_spectrum"]),
        "reported_frequency_hz": float(result["reported_frequency_hz"]),
        "spectrum_peak_frequency_hz": float(result["spectrum_peak_frequency_hz"]),
    }
    if result.get("method") == "3DFIT":
        positive = result["positive_fit"]
        negative = result["negative_fit"]
        payload.update(
            {
                "positive_amplitude_px": float(positive["amplitude_px"]),
                "negative_amplitude_px": float(negative["amplitude_px"]),
                "positive_decay_per_s": float(positive["decay_per_s"]),
                "negative_decay_per_s": float(negative["decay_per_s"]),
                "positive_phase_rad": float(positive["phase_rad"]),
                "negative_phase_rad": float(negative["phase_rad"]),
            }
        )
    np.savez_compressed(path, **payload)


def make_result_row(
    method: str,
    retention: float,
    retained: np.ndarray,
    selected_indices: np.ndarray,
    reference_frequency: float,
    window_ms: float | None,
    runtime_s: float,
    result: dict[str, Any] | None,
    error: str = "",
) -> dict[str, Any]:
    estimate = np.nan if result is None else float(result["reported_frequency_hz"])
    absolute_error = np.nan if result is None else abs(estimate - reference_frequency)
    return {
        "retention_percent": retention,
        "method": method,
        "window_ms": window_ms,
        "reference_frequency_hz": reference_frequency,
        "estimated_frequency_hz": estimate,
        "absolute_error_hz": absolute_error,
        "relative_error_percent": (
            np.nan if result is None else 100.0 * absolute_error / reference_frequency
        ),
        "fft_amplitude_px": (
            np.nan if result is None else float(result["amplitude_fft_px"])
        ),
        "retained_event_count": int(len(retained)),
        "retained_positive_count": int(np.count_nonzero(retained["p"] == 1)),
        "retained_negative_count": int(np.count_nonzero(retained["p"] == 0)),
        "selection_sha256": hashlib.sha256(selected_indices.tobytes()).hexdigest(),
        "method_event_count": np.nan if result is None else int(result["event_count"]),
        "valid_window_ratio": (
            np.nan if result is None else float(result["valid_window_ratio"])
        ),
        "runtime_s": runtime_s,
        "success": result is not None,
        "error_message": error,
    }


def write_manifest(
    config_path: Path, data_path: Path, results_dir: Path, config: dict[str, Any]
) -> None:
    sources = [
        CODE_DIR / "shared_runner.py",
        CODE_DIR / "plot_results.py",
        WORKSPACE_ROOT / "methods/common.py",
        WORKSPACE_ROOT / "methods/gpe/estimator.py",
        WORKSPACE_ROOT / "methods/ect/estimator.py",
        WORKSPACE_ROOT / "methods/three_dfit/estimator.py",
        config_path,
    ]
    stat = data_path.stat()
    manifest = {
        "experiment_id": config["experiment_id"],
        "created_unix_time": time.time(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "opencv": cv2.__version__,
            "h5py": h5py.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source_sha256": {
            str(path.relative_to(WORKSPACE_ROOT)): sha256_file(path) for path in sources
        },
        "input": {
            "path": str(data_path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(data_path),
        },
    }
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=WORKSPACE_ROOT / "configs/loudspeaker/event_sparsity.json")
    parser.add_argument("--results", type=Path, default=WORKSPACE_ROOT / "results/02_event_sparsity")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    results_dir = args.results.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    data_path = (WORKSPACE_ROOT / config["data_file"]).resolve()
    reference_frequency = float(config["reference_frequency_hz"])
    raw, reference_us, inventory = load_roi_events(
        data_path, tuple(config["roi"]), float(config["duration_s"])
    )
    orders = nested_polarity_orders(raw, int(config["random_seed"]))
    rows: list[dict[str, Any]] = []

    print(
        f"Loaded {len(raw):,} ROI events from {data_path.name}; "
        f"reference = {reference_frequency:g} Hz",
        flush=True,
    )
    for retention in map(float, config["retention_percent"]):
        retained, selected_indices = retain_events(raw, orders, retention)
        print(f"\n===== retained {retention:g}% ({len(retained):,} events) =====", flush=True)
        for method in ("GPE", "ECT", "3DFIT"):
            dt_ms = (
                float(config["three_dfit_display_dt_ms"])
                if method == "3DFIT"
                else float(config["frame_window_ms"])
            )
            estimator = ThreeMethodExperiment(estimator_config(config, dt_ms * 1e-3))
            runner = {
                "GPE": estimator.run_gpe,
                "ECT": estimator.run_ect,
                "3DFIT": estimator.run_3dfit,
            }[method]
            start = time.perf_counter()
            try:
                result = runner(retained, reference_us, reference_frequency)
                runtime = time.perf_counter() - start
                if method == "3DFIT":
                    assert result["reported_frequency_hz"] == result["display_frequency_hz"]
                save_signal(
                    results_dir / "signals" / retention_tag(retention)
                    / f"{method.lower()}.npz",
                    result,
                )
                row = make_result_row(
                    method,
                    retention,
                    retained,
                    selected_indices,
                    reference_frequency,
                    None if method == "3DFIT" else dt_ms,
                    runtime,
                    result,
                )
                print(
                    f"{method}: {row['estimated_frequency_hz']:.6f} Hz, "
                    f"error={row['absolute_error_hz']:.6f} Hz, "
                    f"valid={row['valid_window_ratio']:.3f}, {runtime:.3f} s",
                    flush=True,
                )
            except Exception as exc:
                runtime = time.perf_counter() - start
                row = make_result_row(
                    method,
                    retention,
                    retained,
                    selected_indices,
                    reference_frequency,
                    None if method == "3DFIT" else dt_ms,
                    runtime,
                    None,
                    f"{type(exc).__name__}: {exc}",
                )
                print(f"{method} FAILED: {row['error_message']}", flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(results_dir / "per_run_results.partial.csv", index=False)

    results = pd.DataFrame(rows)
    order = {value: index for index, value in enumerate(config["retention_percent"])}
    results["_order"] = results["retention_percent"].map(order)
    results = results.sort_values(["_order", "method"]).drop(columns="_order")
    results.to_csv(results_dir / "per_run_results.csv", index=False)
    amplitude_reference = (
        results[
            np.isclose(results["retention_percent"], 100.0)
            & results["success"].astype(bool)
        ]
        .set_index("method")["fft_amplitude_px"]
        .to_dict()
    )
    summary = results[
        [
            "retention_percent", "method", "retained_event_count",
            "estimated_frequency_hz", "absolute_error_hz",
            "relative_error_percent", "fft_amplitude_px",
            "valid_window_ratio", "success",
        ]
    ].copy()
    summary["amplitude_relative_to_full_percent"] = [
        (
            100.0 * float(amplitude) / float(amplitude_reference[method])
            if bool(success) and method in amplitude_reference
            else np.nan
        )
        for method, amplitude, success in zip(
            summary["method"], summary["fft_amplitude_px"], summary["success"]
        )
    ]
    summary.to_csv(results_dir / "summary_metrics.csv", index=False)
    pd.DataFrame([{**inventory, "data_file": str(data_path), "roi": json.dumps(config["roi"])}]).to_csv(
        results_dir / "data_inventory.csv", index=False
    )
    (results_dir / "resolved_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_manifest(config_path, data_path, results_dir, config)
    make_plots(results_dir)
    print(f"\nCompleted: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
