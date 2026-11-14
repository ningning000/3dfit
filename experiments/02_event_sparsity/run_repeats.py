"""Repeat the 200 Hz / 20 ms thinning protocol over fixed random seeds."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR
WORKSPACE_ROOT = CODE_DIR.parents[1]
BASE_CODE_DIR = CODE_DIR
BASE_RUNNER = CODE_DIR / "shared_runner.py"
if str(BASE_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_CODE_DIR))

spec = importlib.util.spec_from_file_location("exp03_shared_runner", BASE_RUNNER)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load shared runner: {BASE_RUNNER}")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    config = json.loads((WORKSPACE_ROOT / "configs/loudspeaker/event_sparsity.json").read_text(encoding="utf-8"))
    results_dir = WORKSPACE_ROOT / "results/02_event_sparsity"
    results_dir.mkdir(parents=True, exist_ok=True)
    data_path = WORKSPACE_ROOT / config["data_file"]
    reference = float(config["reference_frequency_hz"])
    raw, reference_us, _ = shared.load_roi_events(
        data_path, tuple(config["roi"]), float(config["duration_s"])
    )
    seed_start = int(config["random_seed"])
    seeds = list(range(seed_start, seed_start + 20))
    rows = []
    for seed_index, seed in enumerate(seeds, start=1):
        orders = shared.nested_polarity_orders(raw, seed)
        print(f"Seed {seed_index:02d}/20: {seed}", flush=True)
        for retention in map(float, config["retention_percent"]):
            retained, selected_indices = shared.retain_events(raw, orders, retention)
            for method in ("GPE", "ECT", "3DFIT"):
                dt_ms = (
                    float(config["three_dfit_display_dt_ms"])
                    if method == "3DFIT"
                    else float(config["frame_window_ms"])
                )
                estimator = shared.ThreeMethodExperiment(
                    shared.estimator_config(config, dt_ms * 1e-3)
                )
                runner = {
                    "GPE": estimator.run_gpe,
                    "ECT": estimator.run_ect,
                    "3DFIT": estimator.run_3dfit,
                }[method]
                start = time.perf_counter()
                try:
                    result = runner(retained, reference_us, reference)
                    runtime = time.perf_counter() - start
                    row = shared.make_result_row(
                        method, retention, retained, selected_indices, reference,
                        None if method == "3DFIT" else dt_ms, runtime, result,
                    )
                except Exception as exc:
                    runtime = time.perf_counter() - start
                    row = shared.make_result_row(
                        method, retention, retained, selected_indices, reference,
                        None if method == "3DFIT" else dt_ms, runtime, None,
                        f"{type(exc).__name__}: {exc}",
                    )
                row["seed"] = seed
                rows.append(row)
        pd.DataFrame(rows).to_csv(results_dir / "repeat_results.partial.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(results_dir / "repeat_results_20_seeds.csv", index=False)
    successful = results[results["success"].astype(bool)].copy()
    winning = (
        successful.sort_values("absolute_error_hz")
        .groupby(["seed", "retention_percent"], as_index=False)
        .first()[["seed", "retention_percent", "method"]]
        .rename(columns={"method": "winning_method"})
    )
    results = results.merge(winning, on=["seed", "retention_percent"], how="left")
    summary_rows = []
    for retention in map(float, config["retention_percent"]):
        for method in ("GPE", "ECT", "3DFIT"):
            group = results[
                np.isclose(results["retention_percent"], retention)
                & (results["method"] == method)
            ]
            valid = group[group["success"].astype(bool)]
            errors = valid["absolute_error_hz"].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "retention_percent": retention,
                    "method": method,
                    "runs": len(group),
                    "successful_runs": len(valid),
                    "success_rate_percent": 100.0 * len(valid) / len(group),
                    "median_absolute_error_hz": (
                        float(np.median(errors)) if len(errors) else np.nan
                    ),
                    "q25_absolute_error_hz": (
                        float(np.quantile(errors, 0.25)) if len(errors) else np.nan
                    ),
                    "q75_absolute_error_hz": (
                        float(np.quantile(errors, 0.75)) if len(errors) else np.nan
                    ),
                    "mean_absolute_error_hz": (
                        float(np.mean(errors)) if len(errors) else np.nan
                    ),
                    "within_5_hz_count": int(np.count_nonzero(errors <= 5.0)),
                    "greater_than_10_hz_count": int(np.count_nonzero(errors > 10.0)),
                    "maximum_absolute_error_hz": (
                        float(np.max(errors)) if len(errors) else np.nan
                    ),
                    "median_valid_window_ratio": (
                        float(np.nanmedian(valid["valid_window_ratio"]))
                        if len(valid) else np.nan
                    ),
                    "frequency_win_count": int(
                        np.count_nonzero(group["winning_method"] == method)
                    ),
                }
            )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "repeat_summary_20_seeds.csv", index=False
    )
    manifest_path = results_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    script_path = Path(__file__).resolve()
    manifest["source_sha256"][str(script_path.relative_to(WORKSPACE_ROOT))] = sha256_file(
        script_path
    )
    manifest["repeat_protocol"] = {
        "seed_start": seed_start,
        "seed_count": len(seeds),
        "seeds": seeds,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_path = CODE_DIR / "plot_compact_results.py"
    plot_spec = importlib.util.spec_from_file_location(
        "exp03_200hz_plot_compact_results", plot_path
    )
    if plot_spec is None or plot_spec.loader is None:
        raise RuntimeError(f"Cannot load plotting module: {plot_path}")
    plotting = importlib.util.module_from_spec(plot_spec)
    plot_spec.loader.exec_module(plotting)
    plotting.make_plots(results_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for source in (Path(__file__).resolve(), plot_path):
        manifest["source_sha256"][str(source.relative_to(WORKSPACE_ROOT))] = (
            sha256_file(source)
        )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Completed repeated runs: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
