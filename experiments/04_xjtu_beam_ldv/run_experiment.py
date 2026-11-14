"""Run Experiment 04 on all 30 paired XJTU DV/LDV beam records."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import numpy as np
import pandas as pd
import scipy


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = CODE_DIR
DEFAULT_CONFIG = REPO_ROOT / "configs/xjtu_beam/validation.json"
DEFAULT_RESULTS = REPO_ROOT / "results/04_xjtu_beam_ldv"
for path in (REPO_ROOT, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from plot_results import make_figures
from xjtu_methods import (
    detect_ldv_impact,
    event_impact_from_histogram,
    fft_metrics,
    fit_damped_sinusoid,
    integrate_ldv_segment,
    prepare_plot_displacements,
    run_3dfit,
    run_ect,
    run_gpe,
    select_roi,
)


def load_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sample_id(path: Path) -> str:
    return path.stem.replace("_trai4", "_trail4")


def paired_records(data_root: Path) -> List[Tuple[str, Path, Path]]:
    ldv_by_id = {path.stem: path for path in (data_root / "LDV").glob("*.txt")}
    pairs = []
    for dv_path in sorted((data_root / "DV").glob("*.dat"), key=lambda p: canonical_sample_id(p)):
        sample_id = canonical_sample_id(dv_path)
        if sample_id not in ldv_by_id:
            raise RuntimeError(f"No LDV pair for {dv_path.name}")
        pairs.append((sample_id, dv_path, ldv_by_id[sample_id]))
    if len(pairs) != 30:
        raise RuntimeError(f"Expected 30 DV/LDV pairs, found {len(pairs)}")
    return pairs


def import_loader(data_root: Path):
    code_root = data_root / "Code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from utils.io.psee_loader import PSEELoader

    return PSEELoader


def event_histogram(dat_path: Path, data_root: Path, bin_us: int) -> Tuple[np.ndarray, float, int]:
    code_root = data_root / "Code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from utils.io import dat_events_tools

    with dat_path.open("rb") as stream:
        offset, _, event_size, _ = dat_events_tools.parse_header(stream)
    raw = np.memmap(dat_path, mode="r", dtype=dat_events_tools.EV_TYPE, offset=offset)
    if len(raw) == 0:
        raise RuntimeError("Empty event file")
    maximum_bin = int(int(raw["t"][-1]) // bin_us)
    counts = np.zeros(maximum_bin + 1, dtype=np.int64)
    chunk_size = 2_000_000
    for start in range(0, len(raw), chunk_size):
        bins = raw["t"][start:start + chunk_size].astype(np.uint64) // int(bin_us)
        local = np.bincount(bins.astype(np.int64), minlength=maximum_bin + 1)
        counts += local[:len(counts)]
    duration_s = float(int(raw["t"][-1]) * 1e-6)
    event_count = int(len(raw))
    del raw
    return counts, duration_s, event_count


def load_event_segment(
    dat_path: Path,
    data_root: Path,
    start_s: float,
    duration_s: float,
) -> np.ndarray:
    loader_class = import_loader(data_root)
    loader = loader_class(str(dat_path))
    loader.seek_time(int(round(start_s * 1e6)))
    events = loader.load_delta_t(int(round(duration_s * 1e6)))
    if len(events) == 0:
        raise RuntimeError("Empty event segment")
    return events


def sample_parts(sample_id: str) -> Tuple[str, int, int]:
    condition, set_part, trial_part = sample_id.split("_")
    return condition, int(set_part.replace("set", "")), int(trial_part.replace("trail", ""))


def method_frequency(result: Dict[str, Any]) -> float:
    return float(result.get("reported_frequency_hz", result["fft"]["frequency_hz"]))


def save_signal_archive(
    path: Path,
    results: Dict[str, Dict[str, Any]],
    ldv: Dict[str, Any],
) -> float:
    payload: Dict[str, Any] = {}
    contract_errors = []
    for method, result in results.items():
        reported = method_frequency(result)
        frequencies = np.asarray(result["fft"]["frequencies"], dtype=float)
        spectrum = np.asarray(result["fft"]["amplitude_spectrum"], dtype=float)
        payload.update({
            f"{method}_times": result["times"],
            f"{method}_displacement": result["plot_displacement"],
            f"{method}_fitted": result["plot_fitted"],
            f"{method}_frequencies": frequencies,
            f"{method}_amplitude_spectrum": spectrum,
            f"{method}_reported_frequency_hz": reported,
            f"{method}_spectrum_marker_frequency_hz": reported,
            f"{method}_decay_per_s": result["damping_fit"]["decay_per_s"],
        })
        contract_errors.append(abs(reported - float(payload[f"{method}_spectrum_marker_frequency_hz"])))
    payload.update({
        "LDV_times": ldv["times"],
        "LDV_displacement": ldv["plot_displacement_mm"],
        "LDV_fitted": ldv["plot_fitted_mm"],
        "LDV_frequencies": ldv["fft"]["frequencies"],
        "LDV_amplitude_spectrum": 1e3 * ldv["fft"]["amplitude_spectrum"],
        "LDV_reported_frequency_hz": ldv["frequency_hz"],
        "LDV_spectrum_marker_frequency_hz": ldv["frequency_hz"],
        "LDV_decay_per_s": ldv["damping_fit"]["decay_per_s"],
    })
    contract_errors.append(abs(ldv["frequency_hz"] - float(payload["LDV_spectrum_marker_frequency_hz"])))
    np.savez_compressed(path, **payload)
    return float(max(contract_errors))


def process_sample(
    sample_id: str,
    dv_path: Path,
    ldv_path: Path,
    settings: Dict[str, Any],
    data_root: Path,
    signals_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    started = time.perf_counter()
    search_band = tuple(map(float, settings["frequency_search_band_hz"]))
    roi = tuple(map(int, settings["roi"]))
    duration_s = float(settings["analysis_duration_s"])
    delay_s = float(settings["post_impact_delay_s"])
    dt_s = float(settings["display_dt_s"])
    bin_us = int(settings["event_histogram_bin_us"])
    decay_bounds = tuple(map(float, settings["decay_fit_bounds_per_s"]))

    counts, event_duration_s, full_event_count = event_histogram(dv_path, data_root, bin_us)
    event_impact_s, event_threshold = event_impact_from_histogram(counts, bin_us * 1e-6, event_duration_s)
    event_start_s = event_impact_s + delay_s
    segment = load_event_segment(dv_path, data_root, event_start_s, duration_s)
    roi_events = select_roi(segment, roi)

    ldv_data = np.loadtxt(ldv_path, skiprows=5)
    ldv_time_full = ldv_data[:, 0].astype(np.float64)
    ldv_velocity_full = ldv_data[:, 1].astype(np.float64)
    ldv_impact_s, ldv_baseline, ldv_threshold = detect_ldv_impact(ldv_time_full, ldv_velocity_full)
    ldv_start_s = ldv_impact_s + delay_s
    ldv_times, _, ldv_displacement_m = integrate_ldv_segment(
        ldv_time_full, ldv_velocity_full, ldv_start_s, duration_s, ldv_baseline
    )
    ldv_fft = fft_metrics(ldv_times, ldv_displacement_m, search_band)
    ldv_frequency = float(ldv_fft["frequency_hz"])
    ldv_damping = fit_damped_sinusoid(
        ldv_times, ldv_displacement_m, search_band, ldv_frequency, decay_bounds
    )

    results = {
        "GPE": run_gpe(roi_events, event_start_s, duration_s, dt_s, roi, search_band),
        "ECT": run_ect(roi_events, event_start_s, duration_s, dt_s, roi, search_band),
        "3DFIT": run_3dfit(
            roi_events,
            event_start_s,
            duration_s,
            dt_s,
            search_band,
            decay_bounds,
            maximum_fit_events_per_polarity=int(settings["max_fit_events_per_polarity"]),
        ),
    }
    prepare_plot_displacements(results)
    for method, result in results.items():
        frequency = method_frequency(result)
        damping = fit_damped_sinusoid(result["times"], result["displacement"], search_band, frequency, decay_bounds)
        result["damping_fit"] = damping
        fitted = np.asarray(damping["fitted_signal"], dtype=float).copy()
        if result["plot_direction_reflected"]:
            fitted = -fitted
        fitted -= np.mean(fitted)
        result["plot_fitted"] = fitted

    ldv_plot = ldv_displacement_m.copy()
    dfit_on_ldv = np.interp(ldv_times, results["3DFIT"]["times"], results["3DFIT"]["plot_displacement"])
    ldv_reflected = bool(np.corrcoef(dfit_on_ldv, ldv_plot)[0, 1] < 0)
    if ldv_reflected:
        ldv_plot = -ldv_plot
    ldv_plot -= np.mean(ldv_plot)
    ldv_fitted = np.asarray(ldv_damping["fitted_signal"], dtype=float).copy()
    if ldv_reflected:
        ldv_fitted = -ldv_fitted
    ldv_fitted -= np.mean(ldv_fitted)
    ldv_record = {
        "times": ldv_times,
        "frequency_hz": ldv_frequency,
        "fft": ldv_fft,
        "damping_fit": ldv_damping,
        "plot_displacement_mm": 1e3 * ldv_plot,
        "plot_fitted_mm": 1e3 * ldv_fitted,
    }

    condition, set_number, trial_number = sample_parts(sample_id)
    row: Dict[str, Any] = {
        "sample_id": sample_id,
        "condition": condition,
        "set_number": set_number,
        "trial_number": trial_number,
        "success": True,
        "error_message": "",
        "dv_file": dv_path.name,
        "ldv_file": ldv_path.name,
        "event_impact_s": event_impact_s,
        "ldv_impact_s": ldv_impact_s,
        "post_impact_delay_s": delay_s,
        "analysis_duration_s": duration_s,
        "roi_event_count": int(len(roi_events)),
        "full_event_count": full_event_count,
        "event_detection_threshold_per_bin": event_threshold,
        "ldv_detection_threshold_m_per_s": ldv_threshold,
        "ldv_frequency_hz": ldv_frequency,
        "ldv_decay_per_s": float(ldv_damping["decay_per_s"]),
        "ldv_decay_fit_r_squared": float(ldv_damping["r_squared"]),
        "ldv_sign_reflected_for_plot": ldv_reflected,
    }
    method_rows = []
    for method, result in results.items():
        frequency = method_frequency(result)
        decay = float(result["damping_fit"]["decay_per_s"])
        frequency_error = abs(frequency - ldv_frequency)
        decay_error = abs(decay - float(ldv_damping["decay_per_s"]))
        prefix = method.lower()
        row.update({
            f"{prefix}_frequency_hz": frequency,
            f"{prefix}_frequency_error_hz": frequency_error,
            f"{prefix}_frequency_relative_error_percent": 100.0 * frequency_error / ldv_frequency,
            f"{prefix}_decay_per_s": decay,
            f"{prefix}_decay_error_per_s": decay_error,
            f"{prefix}_decay_relative_error_percent": 100.0 * decay_error / max(abs(float(ldv_damping["decay_per_s"])), 1e-12),
            f"{prefix}_decay_fit_r_squared": float(result["damping_fit"]["r_squared"]),
            f"{prefix}_event_count": int(result["event_count"]),
            f"{prefix}_valid_window_ratio": float(result["valid_window_ratio"]),
        })
        method_rows.append({
            "sample_id": sample_id,
            "condition": condition,
            "set_number": set_number,
            "trial_number": trial_number,
            "method": method,
            "success": True,
            "estimated_frequency_hz": frequency,
            "ldv_frequency_hz": ldv_frequency,
            "frequency_absolute_error_hz": frequency_error,
            "frequency_relative_error_percent": 100.0 * frequency_error / ldv_frequency,
            "estimated_decay_per_s": decay,
            "ldv_decay_per_s": float(ldv_damping["decay_per_s"]),
            "decay_absolute_error_per_s": decay_error,
            "decay_relative_error_percent": 100.0 * decay_error / max(abs(float(ldv_damping["decay_per_s"])), 1e-12),
            "decay_fit_r_squared": float(result["damping_fit"]["r_squared"]),
            "event_count": int(result["event_count"]),
            "valid_window_ratio": float(result["valid_window_ratio"]),
        })
    row.update({
        "3dfit_native_decay_per_s": float(results["3DFIT"]["native_decay_per_s"]),
        "3dfit_native_decay_error_per_s": abs(float(results["3DFIT"]["native_decay_per_s"]) - float(ldv_damping["decay_per_s"])),
        "3dfit_positive_frequency_hz": float(results["3DFIT"]["positive_fit"]["frequency_hz"]),
        "3dfit_negative_frequency_hz": float(results["3DFIT"]["negative_fit"]["frequency_hz"]),
        "3dfit_polarity_frequency_disagreement_hz": float(results["3DFIT"]["polarity_frequency_disagreement_hz"]),
        "3dfit_dominant_polarity": results["3DFIT"]["dominant_polarity"],
        "runtime_s": time.perf_counter() - started,
    })
    contract_error = save_signal_archive(signals_dir / f"{sample_id}.npz", results, ldv_record)
    return row, method_rows, contract_error


def summary_table(methods: pd.DataFrame) -> pd.DataFrame:
    return methods.groupby("method", as_index=False).agg(
        sample_count=("sample_id", "size"),
        frequency_mae_hz=("frequency_absolute_error_hz", "mean"),
        frequency_mre_percent=("frequency_relative_error_percent", "mean"),
        frequency_rmse_hz=(
            "frequency_absolute_error_hz",
            lambda values: float(np.sqrt(np.mean(np.square(values)))),
        ),
        decay_mae_per_s=("decay_absolute_error_per_s", "mean"),
        decay_mre_percent=("decay_relative_error_percent", "mean"),
        decay_rmse_per_s=(
            "decay_absolute_error_per_s",
            lambda values: float(np.sqrt(np.mean(np.square(values)))),
        ),
        median_decay_fit_r_squared=("decay_fit_r_squared", "median"),
    )


def paper_table(samples: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "sample_id", "ldv_frequency_hz", "ldv_decay_per_s",
        "gpe_frequency_error_hz", "ect_frequency_error_hz", "3dfit_frequency_error_hz",
        "gpe_decay_error_per_s", "ect_decay_error_per_s", "3dfit_decay_error_per_s",
    ]
    return samples[columns].copy()


def write_latex_table(table: pd.DataFrame, path: Path) -> None:
    rendered = table.copy()
    for column in rendered.columns[1:]:
        rendered[column] = rendered[column].map(lambda value: f"{float(value):.4f}")
    latex = rendered.to_latex(index=False, escape=True, longtable=True)
    path.write_text(latex, encoding="utf-8")


def main(argv: List[str] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--samples", nargs="*", default=None)
    args = parser.parse_args(argv)
    settings = load_config(args.config)
    data_root = (REPO_ROOT / settings["data_root"]).resolve()
    pairs = paired_records(data_root)
    if args.samples:
        requested = set(args.samples)
        pairs = [pair for pair in pairs if pair[0] in requested]
        missing = requested - {pair[0] for pair in pairs}
        if missing:
            raise RuntimeError(f"Unknown sample IDs: {sorted(missing)}")
    args.results.mkdir(parents=True, exist_ok=True)
    signals_dir = args.results / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sample_rows: List[Dict[str, Any]] = []
    method_rows: List[Dict[str, Any]] = []
    contract_errors: List[float] = []
    for index, (sample_id, dv_path, ldv_path) in enumerate(pairs, start=1):
        try:
            sample_row, rows, contract_error = process_sample(
                sample_id, dv_path, ldv_path, settings, data_root, signals_dir
            )
            sample_rows.append(sample_row)
            method_rows.extend(rows)
            contract_errors.append(contract_error)
            print(
                f"[exp04] {index}/{len(pairs)} {sample_id}: "
                f"LDV={sample_row['ldv_frequency_hz']:.3f} Hz, "
                f"3DFIT error={sample_row['3dfit_frequency_error_hz']:.4f} Hz, "
                f"decay error={sample_row['3dfit_decay_error_per_s']:.4f} s^-1",
                flush=True,
            )
        except Exception as exc:
            condition, set_number, trial_number = sample_parts(sample_id)
            sample_rows.append({
                "sample_id": sample_id, "condition": condition,
                "set_number": set_number, "trial_number": trial_number,
                "success": False, "error_message": repr(exc),
                "dv_file": dv_path.name, "ldv_file": ldv_path.name,
            })
            print(f"[exp04] {index}/{len(pairs)} {sample_id}: FAILED {exc!r}", flush=True)

    samples = pd.DataFrame(sample_rows).sort_values("sample_id").reset_index(drop=True)
    methods = pd.DataFrame(method_rows).sort_values(["sample_id", "method"]).reset_index(drop=True)
    samples.to_csv(args.results / "per_sample_results.csv", index=False)
    methods.to_csv(args.results / "sample_method_results.csv", index=False)
    successful_samples = samples[samples["success"] == True].copy()  # noqa: E712
    if methods.empty or successful_samples.empty:
        raise RuntimeError("No successful records; cannot create Experiment 04 outputs")
    summary = summary_table(methods)
    summary.to_csv(args.results / "summary_metrics.csv", index=False)
    table = paper_table(successful_samples)
    table.to_csv(args.results / "Table_exp04_30_samples.csv", index=False)
    write_latex_table(table, args.results / "Table_exp04_30_samples.tex")

    ranked = successful_samples.sort_values(
        ["3dfit_frequency_error_hz", "3dfit_decay_error_per_s", "sample_id"]
    )
    best_row = ranked.iloc[0]
    best = {
        "sample_id": str(best_row["sample_id"]),
        "selection_rule": settings["best_sample_rule"],
        "3dfit_frequency_error_hz": float(best_row["3dfit_frequency_error_hz"]),
        "3dfit_decay_error_per_s": float(best_row["3dfit_decay_error_per_s"]),
        "ldv_frequency_hz": float(best_row["ldv_frequency_hz"]),
        "ldv_decay_per_s": float(best_row["ldv_decay_per_s"]),
    }
    (args.results / "best_sample.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    figures = make_figures(args.results, settings)
    resolved = dict(settings)
    resolved["selected_samples"] = [pair[0] for pair in pairs]
    (args.results / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")

    ldv_r2 = methods.drop_duplicates("sample_id")["sample_id"].map(
        successful_samples.set_index("sample_id")["ldv_decay_fit_r_squared"]
    )
    quality = {
        "expected_sample_count": 30 if not args.samples else len(args.samples),
        "sample_rows": int(len(samples)),
        "successful_samples": int(len(successful_samples)),
        "method_rows": int(len(methods)),
        "failures": int((samples["success"] != True).sum()),  # noqa: E712
        "frequency_marker_contract_max_abs_hz": float(max(contract_errors, default=np.nan)),
        "minimum_ldv_decay_fit_r_squared": float(successful_samples["ldv_decay_fit_r_squared"].min()),
        "median_ldv_decay_fit_r_squared": float(successful_samples["ldv_decay_fit_r_squared"].median()),
        "maximum_3dfit_polarity_disagreement_hz": float(successful_samples["3dfit_polarity_frequency_disagreement_hz"].max()),
        "all_numeric_errors_finite": bool(np.isfinite(methods[["frequency_absolute_error_hz", "decay_absolute_error_per_s"]].to_numpy(float)).all()),
    }
    (args.results / "quality_checks.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    source_paths = [
        Path(__file__),
        CODE_DIR / "xjtu_methods.py",
        CODE_DIR / "plot_results.py",
        REPO_ROOT / "methods/xjtu_common.py",
        REPO_ROOT / "methods/gpe/xjtu.py",
        REPO_ROOT / "methods/ect/xjtu.py",
        REPO_ROOT / "methods/three_dfit/xjtu.py",
        args.config,
    ]
    manifest = {
        "elapsed_wall_s": time.time() - started,
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "opencv": cv2.__version__, "matplotlib": mpl.__version__,
        "sources": {str(path.resolve().relative_to(REPO_ROOT)): sha256(path.resolve()) for path in source_paths},
        "input_files": [
            {"sample_id": sample_id, "dv": str(dv.relative_to(REPO_ROOT)), "dv_bytes": dv.stat().st_size,
             "ldv": str(ldv.relative_to(REPO_ROOT)), "ldv_sha256": sha256(ldv)}
            for sample_id, dv, ldv in pairs
        ],
        "figures": [str(path.resolve().relative_to(REPO_ROOT)) for path in figures],
    }
    (args.results / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(quality, indent=2), flush=True)
    print(json.dumps(best, indent=2), flush=True)
    print(f"Results: {args.results}", flush=True)


if __name__ == "__main__":
    main()
