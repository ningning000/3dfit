"""Benchmark GPE, ECT, and 3DFIT on the real loudspeaker and XJTU datasets."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("HDF5_PLUGIN_PATH", "/usr/local/lib/hdf5/plugin")

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
LOUDSPEAKER_CONFIG = REPO_ROOT / "configs/loudspeaker/runtime.json"
XJTU_CONFIG = REPO_ROOT / "configs/xjtu_beam/runtime.json"
RESULTS_DIR = REPO_ROOT / "results/05_runtime"
EXP04_CODE = REPO_ROOT / "experiments/04_xjtu_beam_ldv"
for location in (REPO_ROOT, EXP04_CODE):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from methods import FrozenMethodConfig, ThreeMethodExperiment
from xjtu_methods import event_impact_from_histogram, run_3dfit as beam_3dfit
from xjtu_methods import run_ect as beam_ect
from xjtu_methods import run_gpe as beam_gpe
from xjtu_methods import select_roi


METHODS = ("GPE", "ECT", "3DFIT")


def load_config() -> dict[str, Any]:
    loudspeaker = json.loads(LOUDSPEAKER_CONFIG.read_text(encoding="utf-8"))
    xjtu = json.loads(XJTU_CONFIG.read_text(encoding="utf-8"))
    return {
        "experiment_id": "exp05_runtime_real_datasets",
        "thread_count": loudspeaker["thread_count"],
        "warmup": loudspeaker["warmup"],
        "three_dfit_analytic_gradient": loudspeaker["three_dfit_analytic_gradient"],
        "timing_scope": loudspeaker["timing_scope"],
        "loudspeaker": loudspeaker["loudspeaker"],
        "xjtu_beam": xjtu["xjtu_beam"],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_to_one_logical_cpu() -> int | None:
    """Pin the benchmark process to one available logical CPU when supported."""

    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return None
    available = sorted(os.sched_getaffinity(0))
    if not available:
        return None
    logical_cpu = int(available[0])
    os.sched_setaffinity(0, {logical_cpu})
    return logical_cpu


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def load_audio_roi_events(path: Path, roi: tuple[int, int, int, int], duration_s: float):
    xmin, xmax, ymin, ymax = roi
    selected = []
    with h5py.File(path, "r") as handle:
        events = handle["CD/events"]
        reference_us = int(events[0]["t"])
        end_us = reference_us + int(round(duration_s * 1e6))
        for start in range(0, len(events), 1_000_000):
            chunk = events[start : start + 1_000_000]
            time_mask = chunk["t"] < end_us
            if not np.any(time_mask):
                break
            window = chunk[time_mask]
            roi_mask = (
                (window["x"] >= xmin) & (window["x"] < xmax)
                & (window["y"] >= ymin) & (window["y"] < ymax)
            )
            if np.any(roi_mask):
                selected.append(window[roi_mask])
            if not np.all(time_mask):
                break
    if not selected:
        raise RuntimeError(f"No events in ROI for {path}")
    return np.concatenate(selected), reference_us


def audio_method_config(settings: dict[str, Any], roi: tuple[int, int, int, int]):
    method = settings["method_parameters"]
    return FrozenMethodConfig(
        roi=roi,
        duration_s=float(settings["duration_s"]),
        dt_s=float(settings["window_ms"]) * 1e-3,
        frequency_search_band_hz=tuple(settings["frequency_search_band_hz"]),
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
        use_analytic_gradient=bool(method.get("use_analytic_gradient", False)),
        normal_penalty=float(method["normal_penalty"]),
        normal_preferred_axis=str(method["normal_preferred_axis"]),
    )


def dat_layout(dat_path: Path, data_root: Path):
    code_root = data_root / "Code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from utils.io import dat_events_tools

    with dat_path.open("rb") as stream:
        offset, _, event_size, _ = dat_events_tools.parse_header(stream)
    return dat_events_tools, offset, event_size


def event_histogram(dat_path: Path, data_root: Path, bin_us: int):
    tools, offset, _ = dat_layout(dat_path, data_root)
    raw = np.memmap(dat_path, mode="r", dtype=tools.EV_TYPE, offset=offset)
    maximum_bin = int(int(raw["t"][-1]) // bin_us)
    counts = np.zeros(maximum_bin + 1, dtype=np.int64)
    for start in range(0, len(raw), 2_000_000):
        bins = raw["t"][start : start + 2_000_000].astype(np.uint64) // int(bin_us)
        local = np.bincount(bins.astype(np.int64), minlength=maximum_bin + 1)
        counts += local[: len(counts)]
    duration_s = float(int(raw["t"][-1]) * 1e-6)
    del raw
    return counts, duration_s


def load_event_segment(dat_path: Path, data_root: Path, start_s: float, duration_s: float):
    code_root = data_root / "Code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from utils.io.psee_loader import PSEELoader

    loader = PSEELoader(str(dat_path))
    loader.seek_time(int(round(start_s * 1e6)))
    events = loader.load_delta_t(int(round(duration_s * 1e6)))
    if len(events) == 0:
        raise RuntimeError(f"Empty event segment for {dat_path}")
    return events


def canonical_sample_id(path: Path) -> str:
    return path.stem.replace("_trai4", "_trail4")


def time_call(call: Callable[[], dict[str, Any]]):
    started = time.perf_counter()
    try:
        result = call()
        runtime = time.perf_counter() - started
        frequency = result.get("reported_frequency_hz")
        if frequency is None and "fft" in result:
            frequency = result["fft"].get("frequency_hz")
        decay = result.get("native_decay_per_s")
        return (
            runtime,
            True,
            "",
            None if frequency is None else float(frequency),
            None if decay is None else float(decay),
        )
    except Exception as exc:  # preserve failed-call timing for audit
        return time.perf_counter() - started, False, f"{type(exc).__name__}: {exc}", None, None


def audio_records(settings: dict[str, Any]):
    root = REPO_ROOT / settings["data_root"]
    for item in settings["datasets"]:
        path = root / item["path"]
        roi = tuple(map(int, item["roi"]))
        raw, reference_us = load_audio_roi_events(path, roi, float(settings["duration_s"]))
        runner = ThreeMethodExperiment(audio_method_config(settings, roi))
        frequency = float(item["frequency_hz"])
        calls = {
            "GPE": lambda r=runner, x=raw, t=reference_us, f=frequency: r.run_gpe(x, t, f),
            "ECT": lambda r=runner, x=raw, t=reference_us, f=frequency: r.run_ect(x, t, f),
            "3DFIT": lambda r=runner, x=raw, t=reference_us, f=frequency: r.run_3dfit(x, t, f),
        }
        yield path.stem, path, len(raw), frequency, calls


def beam_records(settings: dict[str, Any]):
    root = REPO_ROOT / settings["data_root"]
    paths = sorted((root / "DV").glob("*.dat"), key=canonical_sample_id)
    if len(paths) != int(settings["expected_records"]):
        raise RuntimeError(f"Expected {settings['expected_records']} beam records, found {len(paths)}")
    duration = float(settings["duration_s"])
    dt_s = float(settings["window_ms"]) * 1e-3
    delay = float(settings["post_impact_delay_s"])
    bin_us = int(settings["event_histogram_bin_us"])
    roi = tuple(map(int, settings["roi"]))
    band = tuple(map(float, settings["frequency_search_band_hz"]))
    decay_bounds = tuple(map(float, settings["decay_fit_bounds_per_s"]))
    for path in paths:
        counts, event_duration = event_histogram(path, root, bin_us)
        impact_s, _ = event_impact_from_histogram(counts, bin_us * 1e-6, event_duration)
        start_s = impact_s + delay
        segment = load_event_segment(path, root, start_s, duration)
        events = select_roi(segment, roi)
        calls = {
            "GPE": lambda x=events, s=start_s: beam_gpe(x, s, duration, dt_s, roi, band),
            "ECT": lambda x=events, s=start_s: beam_ect(x, s, duration, dt_s, roi, band),
            "3DFIT": lambda x=events, s=start_s: beam_3dfit(
                x, s, duration, dt_s, band, decay_bounds,
                maximum_fit_events_per_polarity=int(settings["max_fit_events_per_polarity"]),
                use_analytic_gradient=bool(settings.get("use_analytic_gradient", False)),
            ),
        }
        yield canonical_sample_id(path), path, len(events), None, calls


def benchmark_dataset(
    dataset_name: str,
    record_factory: Callable[[], Any],
    record_count: int,
    duration_s: float,
    window_ms: float,
    warmup: bool,
):
    if warmup:
        warmup_record = next(iter(record_factory()))
        for method in METHODS:
            runtime, success, error, _, _ = time_call(warmup_record[4][method])
            if not success:
                print(f"Warmup warning [{dataset_name}/{method}] {error}", flush=True)
            else:
                print(f"Warmup [{dataset_name}/{method}] {runtime:.3f} s", flush=True)
        del warmup_record
        gc.collect()
    rows = []
    for index, (sample_id, path, event_count, target_hz, calls) in enumerate(record_factory(), 1):
        print(f"[{dataset_name}] {index}/{record_count} {sample_id}: {event_count:,} events", flush=True)
        for method in METHODS:
            runtime, success, error, estimated_hz, estimated_decay = time_call(calls[method])
            print(f"  {method:5s} {runtime:8.3f} s {'OK' if success else error}", flush=True)
            rows.append({
                "dataset": dataset_name,
                "sample_id": sample_id,
                "data_file": str(path.relative_to(REPO_ROOT)),
                "method": method,
                "event_count": int(event_count),
                "duration_s": float(duration_s),
                "window_ms": "" if method == "3DFIT" else float(window_ms),
                "runtime_s": float(runtime),
                "success": bool(success),
                "target_frequency_hz": "" if target_hz is None else float(target_hz),
                "estimated_frequency_hz": "" if estimated_hz is None else float(estimated_hz),
                "estimated_decay_per_s": "" if estimated_decay is None else float(estimated_decay),
                "error": error,
            })
        del calls
        gc.collect()
    return rows


def summarize(rows: list[dict[str, Any]]):
    summaries = []
    for method in METHODS:
        for dataset in ("Loudspeaker", "XJTU beam"):
            group = [row for row in rows if row["method"] == method and row["dataset"] == dataset]
            successful = [row for row in group if row["success"]]
            runtimes = np.asarray([row["runtime_s"] for row in successful], dtype=float)
            event_counts = np.asarray([row["event_count"] for row in group], dtype=float)
            summaries.append({
                "method": method,
                "dataset": dataset,
                "records": int(len(group)),
                "successful_records": int(len(successful)),
                "failed_records": int(len(group) - len(successful)),
                "average_event_count": float(np.mean(event_counts)),
                "duration_s": float(group[0]["duration_s"]),
                "window_ms": group[0]["window_ms"],
                "mean_runtime_s": float(np.mean(runtimes)) if len(runtimes) else None,
                "std_runtime_s": float(np.std(runtimes, ddof=1)) if len(runtimes) > 1 else 0.0,
                "median_runtime_s": float(np.median(runtimes)) if len(runtimes) else None,
                "minimum_runtime_s": float(np.min(runtimes)) if len(runtimes) else None,
                "maximum_runtime_s": float(np.max(runtimes)) if len(runtimes) else None,
            })
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def event_label(value: float) -> str:
    return f"{value / 1e6:.3f} million"


def write_latex(path: Path, summaries: list[dict[str, Any]]):
    by_key = {(row["method"], row["dataset"]): row for row in summaries}
    lines = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Runtime on the real datasets using one logical CPU core. Loudspeaker values average 16 records and XJTU beam values average 30 records. Timings exclude data loading, impact detection, ROI extraction, plotting, and result serialization.}",
        r"\label{tab:real_runtime}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.3}",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Experiment data} & \textbf{Records} & \textbf{ROI events} & \textbf{Duration (s)} & \textbf{Window (ms)} & \textbf{Runtime (s)} \\",
        r"\midrule",
    ]
    for method_index, method in enumerate(METHODS):
        for dataset_index, dataset in enumerate(("Loudspeaker", "XJTU beam")):
            row = by_key[(method, dataset)]
            method_cell = rf"\multirow{{2}}{{*}}{{\textbf{{{method}}}}}" if dataset_index == 0 else ""
            window = "--" if row["window_ms"] == "" else f"{float(row['window_ms']):.1f}"
            lines.append(
                f"{method_cell} & {dataset} & {row['records']} & {event_label(row['average_event_count'])} "
                f"& {row['duration_s']:.1f} & {window} & {row['mean_runtime_s']:.3f} \\\\"
            )
        if method_index < len(METHODS) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    cv2.setNumThreads(1)
    logical_cpu = pin_to_one_logical_cpu()
    config = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    legacy_rows_path = RESULTS_DIR / "per_record_runtime_legacy.json"
    current_rows_path = RESULTS_DIR / "per_record_runtime.json"
    if current_rows_path.exists() and not legacy_rows_path.exists():
        legacy_rows_path.write_text(current_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
        legacy_summary = RESULTS_DIR / "dataset_runtime_summary_legacy.json"
        current_summary = RESULTS_DIR / "dataset_runtime_summary.json"
        legacy_summary.write_text(current_summary.read_text(encoding="utf-8"), encoding="utf-8")
        write_csv(
            RESULTS_DIR / "per_record_runtime_legacy.csv",
            json.loads(legacy_rows_path.read_text(encoding="utf-8")),
        )
        write_csv(
            RESULTS_DIR / "dataset_runtime_summary_legacy.csv",
            json.loads(legacy_summary.read_text(encoding="utf-8")),
        )
    previous_cap_rows = RESULTS_DIR / "per_record_runtime_cap100_80.json"
    if current_rows_path.exists() and not previous_cap_rows.exists():
        previous_cap_rows.write_text(current_rows_path.read_text(encoding="utf-8"), encoding="utf-8")
        previous_cap_summary = RESULTS_DIR / "dataset_runtime_summary_cap100_80.json"
        previous_cap_summary.write_text(
            (RESULTS_DIR / "dataset_runtime_summary.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    audio_count = len(config["loudspeaker"]["datasets"])
    beam_count = int(config["xjtu_beam"]["expected_records"])
    print(
        f"Streaming {audio_count} loudspeaker and {beam_count} XJTU beam records "
        f"on logical CPU {logical_cpu}",
        flush=True,
    )
    rows = benchmark_dataset(
        "Loudspeaker", lambda: audio_records(config["loudspeaker"]), audio_count,
        config["loudspeaker"]["duration_s"],
        config["loudspeaker"]["window_ms"], bool(config["warmup"]),
    )
    rows.extend(benchmark_dataset(
        "XJTU beam", lambda: beam_records(config["xjtu_beam"]), beam_count,
        config["xjtu_beam"]["duration_s"],
        config["xjtu_beam"]["window_ms"], bool(config["warmup"]),
    ))
    summaries = summarize(rows)
    write_csv(RESULTS_DIR / "per_record_runtime.csv", rows)
    write_csv(RESULTS_DIR / "dataset_runtime_summary.csv", summaries)
    (RESULTS_DIR / "per_record_runtime.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (RESULTS_DIR / "dataset_runtime_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    write_latex(RESULTS_DIR / "runtime_table.tex", summaries)
    failures = [row for row in rows if not row["success"]]
    manifest = {
        "experiment_id": config["experiment_id"],
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "logical_cpu_affinity": logical_cpu,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "h5py": h5py.__version__,
        "thread_count": config["thread_count"],
        "timing_scope": config["timing_scope"],
        "warmup": config["warmup"],
        "three_dfit_analytic_gradient": config["three_dfit_analytic_gradient"],
        "records": {"Loudspeaker": audio_count, "XJTU beam": beam_count},
        "max_fit_events_per_polarity": {
            "Loudspeaker": config["loudspeaker"]["method_parameters"]["max_fit_events_per_polarity"],
            "XJTU beam": config["xjtu_beam"]["max_fit_events_per_polarity"],
        },
        "timed_calls": len(rows),
        "failed_calls": len(failures),
        "config_sha256": {
            "loudspeaker": sha256(LOUDSPEAKER_CONFIG),
            "xjtu_beam": sha256(XJTU_CONFIG),
        },
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256(path)
            for path in (
                Path(__file__),
                REPO_ROOT / "methods/common.py",
                REPO_ROOT / "methods/gpe/estimator.py",
                REPO_ROOT / "methods/ect/estimator.py",
                REPO_ROOT / "methods/three_dfit/estimator.py",
                REPO_ROOT / "methods/gpe/xjtu.py",
                REPO_ROOT / "methods/ect/xjtu.py",
                REPO_ROOT / "methods/three_dfit/xjtu.py",
            )
        },
    }
    (RESULTS_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nSummary", flush=True)
    for row in summaries:
        print(json.dumps(row), flush=True)
    if failures:
        print(f"WARNING: {len(failures)} timed calls failed", flush=True)


if __name__ == "__main__":
    main()
