"""Run the reproducible wideband/window experiment on the loudspeaker data."""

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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp01")

import cv2
import h5py
import matplotlib
import numpy as np
import pandas as pd
import scipy

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
for location in (REPO_ROOT, CODE_DIR):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from methods import FrozenMethodConfig, ThreeMethodExperiment
from plot_results import make_plots


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_roi_events(
    path: Path,
    roi: tuple[int, int, int, int],
    duration_s: float,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    xmin, xmax, ymin, ymax = roi
    selected = []
    with h5py.File(path, "r") as handle:
        events = handle["CD/events"]
        full_event_count = int(len(events))
        reference_us = int(events[0]["t"])
        full_duration_s = (int(events[-1]["t"]) - reference_us) * 1e-6
        end_us = reference_us + int(round(duration_s * 1e6))
        for start in range(0, len(events), 1_000_000):
            chunk = events[start : start + 1_000_000]
            time_mask = chunk["t"] < end_us
            if not np.any(time_mask):
                break
            window = chunk[time_mask]
            roi_mask = (
                (window["x"] >= xmin)
                & (window["x"] < xmax)
                & (window["y"] >= ymin)
                & (window["y"] < ymax)
            )
            if np.any(roi_mask):
                selected.append(window[roi_mask])
            if not np.all(time_mask):
                break
    if not selected:
        raise RuntimeError(f"No events in ROI {roi} for {path}")
    raw = np.concatenate(selected)
    metadata = {
        "full_event_count": full_event_count,
        "full_duration_s": full_duration_s,
        "roi_event_count": int(len(raw)),
        "positive_roi_event_count": int(np.count_nonzero(raw["p"] == 1)),
        "negative_roi_event_count": int(np.count_nonzero(raw["p"] == 0)),
    }
    return raw, reference_us, metadata


def method_config(
    config: dict[str, Any],
    roi: tuple[int, int, int, int],
    dt_s: float,
) -> FrozenMethodConfig:
    method = config["method_parameters"]
    return FrozenMethodConfig(
        roi=roi,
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


def predicted_alias(frequency_hz: float, sampling_hz: float) -> float:
    return abs(((float(frequency_hz) + 0.5 * sampling_hz) % sampling_hz) - 0.5 * sampling_hz)


def save_signal(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fft = result["fft"]
    np.savez_compressed(
        path,
        times=np.asarray(result["times"]),
        displacement=np.asarray(result["displacement"]),
        frequencies=np.asarray(fft["frequencies"]),
        magnitude=np.asarray(fft["magnitude"]),
        amplitude_spectrum=np.asarray(fft["amplitude_spectrum"]),
        reported_frequency_hz=float(result["reported_frequency_hz"]),
        spectrum_peak_frequency_hz=float(result["spectrum_peak_frequency_hz"]),
    )


def result_row(
    dataset: dict[str, Any],
    data_path: Path,
    method: str,
    window_ms: float | None,
    result: dict[str, Any] | None,
    runtime_s: float,
    metadata: dict[str, Any],
    error: str = "",
) -> dict[str, Any]:
    true_frequency = float(dataset["frequency_hz"])
    estimated = np.nan if result is None else float(result["reported_frequency_hz"])
    sampling_hz = np.nan if window_ms is None else 1000.0 / float(window_ms)
    absolute_error = np.nan if result is None else abs(estimated - true_frequency)
    relative_error = np.nan if result is None else 100.0 * absolute_error / true_frequency
    row = {
        "true_frequency_hz": true_frequency,
        "profile": dataset["profile"],
        "data_file": str(data_path),
        "roi": json.dumps(dataset["roi"]),
        "duration_s": metadata["analysis_duration_s"],
        "method": method,
        "mode": "continuous" if window_ms is None else "fixed_window",
        "window_ms": window_ms,
        "effective_sampling_hz": sampling_hz,
        "nyquist_hz": np.nan if window_ms is None else 0.5 * sampling_hz,
        "predicted_alias_hz": np.nan if window_ms is None else predicted_alias(true_frequency, sampling_hz),
        "estimated_frequency_hz": estimated,
        "display_frequency_hz": np.nan if result is None else float(result["display_frequency_hz"]),
        "spectrum_peak_frequency_hz": np.nan if result is None else float(result["spectrum_peak_frequency_hz"]),
        "absolute_error_hz": absolute_error,
        "relative_error_percent": relative_error,
        "fft_amplitude_px": np.nan if result is None else float(result["amplitude_fft_px"]),
        "roi_event_count": metadata["roi_event_count"],
        "method_event_count": np.nan if result is None else int(result["event_count"]),
        "valid_window_ratio": np.nan if result is None else float(result["valid_window_ratio"]),
        "runtime_s": runtime_s,
        "success": result is not None,
        "error_message": error,
        "search_lower_hz": 5.0,
        "search_upper_hz": 1500.0,
        "positive_initial_frequency_hz": np.nan,
        "negative_initial_frequency_hz": np.nan,
        "positive_fitted_frequency_hz": np.nan,
        "negative_fitted_frequency_hz": np.nan,
    }
    if result is not None and method == "3DFIT":
        row.update(
            {
                "positive_initial_frequency_hz": result["positive_fit"]["initial_frequency_hz"],
                "negative_initial_frequency_hz": result["negative_fit"]["initial_frequency_hz"],
                "positive_fitted_frequency_hz": result["positive_fit"]["frequency_hz"],
                "negative_fitted_frequency_hz": result["negative_fit"]["frequency_hz"],
            }
        )
    return row


def choose_adapted(raw: pd.DataFrame, minimum_samples: float) -> pd.DataFrame:
    rows = []
    successful = raw[raw["success"].astype(bool)].copy()
    for frequency in sorted(successful["true_frequency_hz"].unique()):
        for method in ("GPE", "ECT"):
            candidates = successful[
                (successful["true_frequency_hz"] == frequency)
                & (successful["method"] == method)
            ].copy()
            maximum_window_ms = 1000.0 / (minimum_samples * float(frequency))
            candidates = candidates[candidates["window_ms"] <= maximum_window_ms + 1e-12]
            if len(candidates):
                rows.append(candidates.sort_values("window_ms").iloc[-1].to_dict())
        continuous = successful[
            (successful["true_frequency_hz"] == frequency)
            & (successful["method"] == "3DFIT")
        ]
        if len(continuous):
            rows.append(continuous.iloc[0].to_dict())
    adapted = pd.DataFrame(rows)
    adapted["mode"] = np.where(
        adapted["method"] == "3DFIT", "continuous", "oracle_adapted_window"
    )
    return adapted


def add_frequency_band(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    values = output["true_frequency_hz"]
    output["frequency_band"] = np.select(
        [values <= 100.0, (values >= 200.0) & (values <= 500.0), values >= 600.0],
        ["20-100", "200-500", "600-1000"],
        default="other",
    )
    return output


def summarize(raw: pd.DataFrame, adapted: pd.DataFrame) -> pd.DataFrame:
    records = []
    for comparison, source in (("fixed", raw), ("adapted", adapted)):
        successful = add_frequency_band(source[source["success"].astype(bool)])
        group_columns = ["method"]
        if comparison == "fixed":
            group_columns.append("window_ms")
        for keys, group in successful.groupby(group_columns, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            method = keys[0]
            window = keys[1] if len(keys) > 1 else np.nan
            for band in ("all", "20-100", "200-500", "600-1000"):
                selected = group if band == "all" else group[group["frequency_band"] == band]
                if selected.empty:
                    continue
                errors = selected["estimated_frequency_hz"] - selected["true_frequency_hz"]
                records.append(
                    {
                        "comparison": comparison,
                        "method": method,
                        "window_ms": window,
                        "frequency_band": band,
                        "measurements": len(selected),
                        "rmse_hz": float(np.sqrt(np.mean(errors**2))),
                        "mean_absolute_error_hz": float(np.mean(np.abs(errors))),
                        "mean_relative_error_percent": float(np.mean(selected["relative_error_percent"])),
                        "mean_runtime_s": float(np.mean(selected["runtime_s"])),
                        "mean_valid_window_ratio": float(np.mean(selected["valid_window_ratio"])),
                    }
                )
    return pd.DataFrame(records)


def write_manifest(
    experiment_root: Path,
    config_path: Path,
    config: dict[str, Any],
    results_dir: Path,
) -> None:
    data_root = (REPO_ROOT / config["data_root"]).resolve()
    inputs = []
    for dataset in config["datasets"]:
        path = data_root / dataset["path"]
        stat = path.stat()
        inputs.append(
            {
                "frequency_hz": dataset["frequency_hz"],
                "path": str(path),
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha256_file(path),
            }
        )
    source_files = [
        experiment_root / "run_experiment.py",
        experiment_root / "plot_results.py",
        experiment_root / "method_plots.py",
        experiment_root / "plot_fig3_real_20_1000.py",
        REPO_ROOT / "methods/common.py",
        REPO_ROOT / "methods/gpe/estimator.py",
        REPO_ROOT / "methods/ect/estimator.py",
        REPO_ROOT / "methods/three_dfit/estimator.py",
        config_path,
    ]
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
        "source_sha256": {str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in source_files},
        "inputs": inputs,
    }
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/loudspeaker/temporal_window.json")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results/01_temporal_window")
    parser.add_argument("--frequencies", type=float, nargs="*")
    parser.add_argument("--methods", choices=["GPE", "ECT", "3DFIT"], nargs="*")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment_root = CODE_DIR
    results_dir = args.results.resolve()
    signals_dir = results_dir / "signals"
    results_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)
    selected_frequencies = None if not args.frequencies else set(args.frequencies)
    selected_methods = set(args.methods or ["GPE", "ECT", "3DFIT"])
    data_root = (REPO_ROOT / config["data_root"]).resolve()
    rows: list[dict[str, Any]] = []
    inventory_rows = []

    for dataset in config["datasets"]:
        frequency = float(dataset["frequency_hz"])
        if selected_frequencies is not None and frequency not in selected_frequencies:
            continue
        path = data_root / dataset["path"]
        roi = tuple(dataset["roi"])
        print(f"\n===== {frequency:g} Hz: {path.name}, ROI={roi} =====", flush=True)
        raw, reference_us, metadata = load_roi_events(path, roi, float(config["duration_s"]))
        metadata["analysis_duration_s"] = float(config["duration_s"])
        inventory_rows.append({"frequency_hz": frequency, "profile": dataset["profile"], "data_file": str(path), "roi": json.dumps(roi), **metadata})

        if "3DFIT" in selected_methods:
            dt_s = float(config["three_dfit_display_dt_ms"]) * 1e-3
            estimator = ThreeMethodExperiment(method_config(config, roi, dt_s))
            start = time.perf_counter()
            try:
                result = estimator.run_3dfit(raw, reference_us, frequency)
                runtime_s = time.perf_counter() - start
                assert result["reported_frequency_hz"] == result["display_frequency_hz"]
                save_signal(signals_dir / f"{frequency:g}hz/3dfit.npz", result)
                row = result_row(dataset, path, "3DFIT", None, result, runtime_s, metadata)
                print(f"3DFIT: {row['estimated_frequency_hz']:.6f} Hz ({runtime_s:.3f} s)", flush=True)
            except Exception as error:
                runtime_s = time.perf_counter() - start
                row = result_row(dataset, path, "3DFIT", None, None, runtime_s, metadata, f"{type(error).__name__}: {error}")
                print(f"3DFIT FAILED: {row['error_message']}", flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(results_dir / "raw_results.partial.csv", index=False)

        for window_ms in config["window_ms"]:
            dt_s = float(window_ms) * 1e-3
            estimator = ThreeMethodExperiment(method_config(config, roi, dt_s))
            for method, runner in (("GPE", estimator.run_gpe), ("ECT", estimator.run_ect)):
                if method not in selected_methods:
                    continue
                start = time.perf_counter()
                try:
                    result = runner(raw, reference_us, frequency)
                    runtime_s = time.perf_counter() - start
                    save_signal(signals_dir / f"{frequency:g}hz/{method.lower()}_{window_ms:g}ms.npz", result)
                    row = result_row(dataset, path, method, float(window_ms), result, runtime_s, metadata)
                    print(f"{method} {window_ms:g} ms: {row['estimated_frequency_hz']:.6f} Hz ({runtime_s:.3f} s)", flush=True)
                except Exception as error:
                    runtime_s = time.perf_counter() - start
                    row = result_row(dataset, path, method, float(window_ms), None, runtime_s, metadata, f"{type(error).__name__}: {error}")
                    print(f"{method} {window_ms:g} ms FAILED: {row['error_message']}", flush=True)
                rows.append(row)
                pd.DataFrame(rows).to_csv(results_dir / "raw_results.partial.csv", index=False)

    raw_results = pd.DataFrame(rows).sort_values(["true_frequency_hz", "method", "window_ms"], na_position="first")
    raw_results.to_csv(results_dir / "raw_results.csv", index=False)
    pd.DataFrame(inventory_rows).to_csv(results_dir / "data_inventory.csv", index=False)
    adapted = choose_adapted(raw_results, float(config["adapted_minimum_samples_per_cycle"]))
    adapted.to_csv(results_dir / "adapted_results.csv", index=False)
    summarize(raw_results, adapted).to_csv(results_dir / "summary_metrics.csv", index=False)
    (results_dir / "resolved_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(experiment_root, config_path, config, results_dir)
    make_plots(results_dir)
    print(f"\nCompleted. Results: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
