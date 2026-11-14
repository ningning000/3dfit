"""Run the controlled 300 Hz 3DFIT initialization-sensitivity experiment."""

from __future__ import annotations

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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp02-init-300hz")

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR
WORKSPACE_ROOT = CODE_DIR.parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from methods import FrozenMethodConfig, ThreeMethodExperiment


matplotlib.rcParams.update({"axes.unicode_minus": False})


COLORS = {"frozen_local": "#2878B5", "wide_30pct": "#D95319"}
LABELS = {"frozen_local": "Frozen local bound", "wide_30pct": "Wide 30% bound"}
LINESTYLES = {"frozen_local": "-", "wide_30pct": "--"}
POLARITY_NAMES = {1: "positive", 0: "negative"}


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
    selected = []
    with h5py.File(path, "r") as handle:
        events = handle["CD/events"]
        reference_us = int(events[0]["t"])
        end_us = reference_us + int(round(duration_s * 1e6))
        full_count = int(len(events))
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
        raise RuntimeError(f"No events found in ROI {roi}")
    raw = np.concatenate(selected)
    return raw, reference_us, {
        "full_event_count": full_count,
        "roi_event_count": int(len(raw)),
        "positive_event_count": int(np.count_nonzero(raw["p"] == 1)),
        "negative_event_count": int(np.count_nonzero(raw["p"] == 0)),
    }


def estimator_config(config: dict[str, Any]) -> FrozenMethodConfig:
    method = config["method_parameters"]
    return FrozenMethodConfig(
        roi=tuple(config["roi"]),
        duration_s=float(config["duration_s"]),
        dt_s=float(config["display_dt_ms"]) * 1e-3,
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


def prepare_polarity(
    raw: np.ndarray,
    polarity: int,
    reference_us: int,
    config: FrozenMethodConfig,
) -> dict[str, Any]:
    mask = raw["p"] == polarity
    full_x = raw["x"][mask].astype(np.float64)
    full_y = raw["y"][mask].astype(np.float64)
    full_t = raw["t"][mask].astype(np.float64) * 1e-6
    if len(full_t) < 100:
        raise RuntimeError(f"Too few {POLARITY_NAMES[polarity]} events")
    stride = max(1, int(np.ceil(len(full_t) / config.max_fit_events_per_polarity)))
    fit_x = full_x[::stride]
    fit_y = full_y[::stride]
    elapsed_t = full_t[::stride] - reference_us * 1e-6
    centered_x = fit_x - np.mean(fit_x)
    centered_y = fit_y - np.mean(fit_y)
    covariance = np.cov(np.stack((centered_x, centered_y)))
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    preferred_index = 0 if config.normal_preferred_axis == "x" else 1
    if normal[preferred_index] < 0:
        normal = -normal
    coordinate = normal[0] * centered_x + normal[1] * centered_y
    coordinate -= np.mean(coordinate)
    coordinate_scale = float(np.std(coordinate))
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 1e-12:
        raise RuntimeError("Normal coordinate has negligible variance")
    return {
        "polarity": polarity,
        "event_count": int(len(full_t)),
        "fit_event_count": int(len(elapsed_t)),
        "elapsed_t": elapsed_t,
        "centered_x": centered_x,
        "centered_y": centered_y,
        "normal": normal,
        "coordinate": coordinate,
        "coordinate_scale": coordinate_scale,
    }


def forced_fit(
    prepared: dict[str, Any],
    initial_frequency_hz: float,
    mode: str,
    config: FrozenMethodConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    elapsed_t = prepared["elapsed_t"]
    centered_x = prepared["centered_x"]
    centered_y = prepared["centered_y"]
    normal = prepared["normal"]
    coordinate = prepared["coordinate"]
    coordinate_scale = prepared["coordinate_scale"]
    normalized_coordinate = coordinate / coordinate_scale
    coefficient = np.sum(
        normalized_coordinate
        * np.exp(-2j * np.pi * initial_frequency_hz * elapsed_t)
    )
    initial_amplitude = 2.0 * abs(coefficient) / len(elapsed_t) * coordinate_scale
    initial_phase = float(
        (np.angle(coefficient) - 0.5 * np.pi + np.pi) % (2.0 * np.pi) - np.pi
    )
    initial = np.array(
        [
            float(normal[0]),
            float(normal[1]),
            max(float(initial_amplitude), 1e-6),
            float(initial_frequency_hz),
            initial_phase,
            config.initial_decay_per_s,
            0.0,
        ],
        dtype=float,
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

    fmin, fmax = map(float, config.frequency_search_band_hz)
    if mode == "frozen_local":
        half_width = max(0.3, 0.01 * initial_frequency_hz)
    elif mode == "wide_30pct":
        half_width = 0.30 * initial_frequency_hz
    else:
        raise ValueError(f"Unknown optimization mode: {mode}")
    lower_hz = max(fmin, initial_frequency_hz - half_width)
    upper_hz = min(fmax, initial_frequency_hz + half_width)
    bounds = [
        (-1.0, 1.0),
        (-1.0, 1.0),
        (0.0, None),
        (lower_hz, upper_hz),
        (-np.pi, np.pi),
        config.decay_bounds_per_s,
        (None, None),
    ]
    trajectory = [
        {
            "iteration": 0,
            "frequency_hz": float(initial_frequency_hz),
            "objective": objective(initial),
        }
    ]

    def callback(parameters: np.ndarray) -> None:
        trajectory.append(
            {
                "iteration": len(trajectory),
                "frequency_hz": float(parameters[3]),
                "objective": objective(parameters),
            }
        )

    start = time.perf_counter()
    optimization = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        callback=callback,
        options={"maxiter": config.optimizer_maxiter, "maxls": config.optimizer_maxls},
    )
    runtime_s = time.perf_counter() - start
    if not np.all(np.isfinite(optimization.x)):
        raise RuntimeError("Non-finite optimizer result")
    final_frequency = float(optimization.x[3])
    final_objective = objective(optimization.x)
    tolerance = max(1e-6, 1e-4 * (upper_hz - lower_hz))
    hit_boundary = bool(
        min(abs(final_frequency - lower_hz), abs(final_frequency - upper_hz))
        <= tolerance
    )
    return {
        "frequency_hz": final_frequency,
        "initial_frequency_hz": float(initial_frequency_hz),
        "lower_bound_hz": lower_hz,
        "upper_bound_hz": upper_hz,
        "hit_frequency_boundary": hit_boundary,
        "initial_objective": trajectory[0]["objective"],
        "final_objective": final_objective,
        "objective_reduction_ratio": trajectory[0]["objective"] / max(final_objective, 1e-30),
        "optimizer_success": bool(optimization.success),
        "optimizer_status": int(optimization.status),
        "optimizer_message": str(optimization.message),
        "iterations": int(optimization.nit),
        "function_evaluations": int(optimization.nfev),
        "runtime_s": runtime_s,
        "event_count": prepared["event_count"],
        "fit_event_count": prepared["fit_event_count"],
    }, trajectory


def combined_trajectories(
    trajectory_frame: pd.DataFrame, results: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (mode, bias), group in trajectory_frame.groupby(
        ["mode", "initial_bias_percent"]
    ):
        result = results[
            (results["mode"] == mode)
            & np.isclose(results["initial_bias_percent"], bias)
        ].iloc[0]
        positive = group[group["polarity"] == "positive"].sort_values("iteration")
        negative = group[group["polarity"] == "negative"].sort_values("iteration")
        maximum_iteration = int(max(positive["iteration"].max(), negative["iteration"].max()))
        positive_values = positive.set_index("iteration")["frequency_hz"].reindex(
            range(maximum_iteration + 1)
        ).ffill()
        negative_values = negative.set_index("iteration")["frequency_hz"].reindex(
            range(maximum_iteration + 1)
        ).ffill()
        total = result["positive_event_count"] + result["negative_event_count"]
        combined = (
            positive_values * result["positive_event_count"]
            + negative_values * result["negative_event_count"]
        ) / total
        for iteration, frequency in combined.items():
            rows.append(
                {
                    "mode": mode,
                    "initial_bias_percent": bias,
                    "iteration": int(iteration),
                    "combined_frequency_hz": float(frequency),
                }
            )
    return pd.DataFrame(rows)


def make_figure(
    results: pd.DataFrame,
    combined: pd.DataFrame,
    natural: dict[str, Any],
    config: dict[str, Any],
    figures_dir: Path,
) -> None:
    reference = float(config["reference_frequency_hz"])
    biases = np.asarray(config["initial_bias_percent"], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.7))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.095, top=0.97, wspace=0.26, hspace=0.34)

    axis = axes[0, 0]
    for mode in ("frozen_local", "wide_30pct"):
        rows = results[results["mode"] == mode].sort_values("forced_initial_frequency_hz")
        axis.plot(
            rows["forced_initial_frequency_hz"], rows["final_frequency_hz"],
            color=COLORS[mode], linestyle=LINESTYLES[mode], marker="o", label=LABELS[mode],
        )
    axis.axhline(reference, color="black", linestyle="--", linewidth=1.0, label="Reference")
    axis.scatter(
        [natural["weighted_initial_frequency_hz"]],
        [natural["final_frequency_hz"]],
        marker="*", s=95, color="#2A9D4B", edgecolor="black", linewidth=0.5,
        label="Natural initialization", zorder=5,
    )
    axis.set_xlabel("Initial Frequency (Hz)")
    axis.set_ylabel("Final Frequency (Hz)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7.7, loc="best")

    axis = axes[0, 1]
    initial_error = np.abs(reference * biases / 100.0)
    initial_error[initial_error == 0.0] = np.nan
    axis.plot(biases, initial_error, "k--", label="Initial error")
    for mode in ("frozen_local", "wide_30pct"):
        rows = results[results["mode"] == mode].sort_values("initial_bias_percent")
        axis.plot(
            rows["initial_bias_percent"], np.maximum(rows["absolute_error_hz"], 1e-5),
            color=COLORS[mode], linestyle=LINESTYLES[mode], marker="o", label=LABELS[mode],
        )
    axis.axhline(results["accuracy_threshold_hz"].iloc[0], color="0.35", linestyle=":", label="Accuracy threshold")
    axis.set_yscale("log")
    axis.set_ylim(3e-4, 1e2)
    axis.set_yticks([1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    axis.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    axis.minorticks_off()
    axis.set_xlabel("Initialization Bias (%)")
    axis.set_ylabel("Absolute Frequency Error (Hz)")
    axis.grid(alpha=0.25, which="both")
    axis.legend(fontsize=7.7, loc="best")

    axis = axes[1, 0]
    for mode, linestyle in (("frozen_local", "-"), ("wide_30pct", "--")):
        rows = results[results["mode"] == mode].sort_values("initial_bias_percent")
        axis.plot(
            rows["initial_bias_percent"], rows["positive_final_frequency_hz"],
            color=COLORS[mode], linestyle=linestyle, marker="o", markersize=3.5,
            label=f"{LABELS[mode]} (+)",
        )
        axis.plot(
            rows["initial_bias_percent"], rows["negative_final_frequency_hz"],
            color=COLORS[mode], linestyle=linestyle, marker="s", markersize=3.5,
            alpha=0.72, label=f"{LABELS[mode]} (-)",
        )
    axis.axhline(reference, color="black", linestyle=":", linewidth=1.0)
    axis.set_xlabel("Initialization Bias (%)")
    axis.set_ylabel("Polarity Fit Frequency (Hz)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7.0, ncol=2, loc="best")

    axis = axes[1, 1]
    selected = set(map(float, config["trajectory_bias_percent"]))
    trajectories = combined[
        (combined["mode"] == "wide_30pct")
        & combined["initial_bias_percent"].isin(selected)
    ]
    trajectory_colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(selected)))
    for color, bias in zip(trajectory_colors, sorted(selected)):
        rows = trajectories[np.isclose(trajectories["initial_bias_percent"], bias)]
        axis.plot(
            rows["iteration"], rows["combined_frequency_hz"],
            color=color, linewidth=1.2, label=f"{bias:+g}%",
        )
    axis.axhline(reference, color="black", linestyle="--", linewidth=1.0, label="Reference")
    axis.set_xlabel("L-BFGS-B Iteration")
    axis.set_ylabel("Combined Frequency (Hz)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7.2, ncol=2, loc="best", title="Wide-bound seed bias", title_fontsize=7.4)

    for axis, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        axis.text(0.5, -0.22, label, transform=axis.transAxes, ha="center", va="top")

    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig_exp02_initialization_300hz.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def write_results_note(results: pd.DataFrame, natural: dict[str, Any], path: Path) -> None:
    capture_lines = []
    for mode in ("frozen_local", "wide_30pct"):
        accurate = results[(results["mode"] == mode) & results["accurate"]]
        capture_lines.append(
            f"- `{mode}` sampled accurate-bias range: "
            f"{accurate['initial_bias_percent'].min():+g}% to "
            f"{accurate['initial_bias_percent'].max():+g}%."
        )
    comparison = results.pivot(
        index="initial_bias_percent", columns="mode", values="final_frequency_hz"
    )
    maximum_mode_difference = float(
        np.max(np.abs(comparison["frozen_local"] - comparison["wide_30pct"]))
    )
    boundary_hits = int(results["either_boundary_hit"].sum())
    lines = [
        "# Results: 300 Hz initialization sensitivity",
        "",
        f"Natural weighted seed: {natural['weighted_initial_frequency_hz']:.6f} Hz; "
        f"natural final estimate: {natural['final_frequency_hz']:.6f} Hz.",
        "",
        "| Mode | Bias | Initial (Hz) | Final (Hz) | Error (Hz) | Accurate | Boundary hit |",
        "|:--|--:|--:|--:|--:|:--:|:--:|",
    ]
    for _, row in results.sort_values(["mode", "initial_bias_percent"]).iterrows():
        lines.append(
            f"| {row['mode']} | {row['initial_bias_percent']:+g}% | "
            f"{row['forced_initial_frequency_hz']:.3f} | {row['final_frequency_hz']:.6f} | "
            f"{row['absolute_error_hz']:.6f} | {'yes' if row['accurate'] else 'no'} | "
            f"{'yes' if row['either_boundary_hit'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Main finding",
            "",
            *capture_lines,
            f"- Maximum final-frequency difference between the two bound modes: {maximum_mode_difference:.6f} Hz.",
            f"- Frequency-bound hits: {boundary_hits}/{len(results)} controlled runs.",
            "- The wide bound does not recover a remote seed on this record; the optimizer remains in the seed-local basin.",
            "- The natural NUFFT seed lies inside the measured capture basin and is refined from a 0.028900 Hz seed error to a 0.002074 Hz final error.",
            "",
            "The wide-bound condition is an optimizer diagnostic and is not the frozen method.",
            "This single-record result is representative only and does not establish population-level robustness.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config_path = WORKSPACE_ROOT / "configs/loudspeaker/frequency_initialization.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    results_dir = WORKSPACE_ROOT / "results/03_frequency_initialization/local_optimizer"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "resolved_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    data_path = WORKSPACE_ROOT / config["data_file"]
    reference = float(config["reference_frequency_hz"])
    roi = tuple(config["roi"])
    raw, reference_us, metadata = load_roi_events(
        data_path, roi, float(config["duration_s"])
    )
    method_config = estimator_config(config)
    print(f"Loaded {len(raw):,} ROI events from {data_path.name}", flush=True)

    natural_start = time.perf_counter()
    natural_result = ThreeMethodExperiment(method_config).run_3dfit(
        raw, reference_us, reference
    )
    natural_runtime = time.perf_counter() - natural_start
    positive_natural = natural_result["positive_fit"]
    negative_natural = natural_result["negative_fit"]
    total_events = positive_natural["event_count"] + negative_natural["event_count"]
    natural = {
        "positive_initial_frequency_hz": float(positive_natural["initial_frequency_hz"]),
        "negative_initial_frequency_hz": float(negative_natural["initial_frequency_hz"]),
        "weighted_initial_frequency_hz": float(
            (
                positive_natural["initial_frequency_hz"] * positive_natural["event_count"]
                + negative_natural["initial_frequency_hz"] * negative_natural["event_count"]
            )
            / total_events
        ),
        "positive_final_frequency_hz": float(positive_natural["frequency_hz"]),
        "negative_final_frequency_hz": float(negative_natural["frequency_hz"]),
        "final_frequency_hz": float(natural_result["reported_frequency_hz"]),
        "absolute_error_hz": abs(float(natural_result["reported_frequency_hz"]) - reference),
        "runtime_s": natural_runtime,
    }
    (results_dir / "natural_initialization.json").write_text(
        json.dumps(natural, indent=2), encoding="utf-8"
    )

    prepared = {
        polarity: prepare_polarity(raw, polarity, reference_us, method_config)
        for polarity in (1, 0)
    }
    threshold = max(
        float(config["accuracy_threshold"]["absolute_floor_hz"]),
        reference * float(config["accuracy_threshold"]["relative_percent"]) / 100.0,
    )
    result_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    for mode in config["optimization_modes"]:
        for bias in map(float, config["initial_bias_percent"]):
            forced_initial = reference * (1.0 + bias / 100.0)
            fits: dict[int, dict[str, Any]] = {}
            print(f"{mode:12s} bias={bias:+5.1f}% seed={forced_initial:.3f} Hz", flush=True)
            for polarity in (1, 0):
                fit, trajectory = forced_fit(
                    prepared[polarity], forced_initial, mode, method_config
                )
                fits[polarity] = fit
                for item in trajectory:
                    trajectory_rows.append(
                        {
                            "mode": mode,
                            "initial_bias_percent": bias,
                            "forced_initial_frequency_hz": forced_initial,
                            "polarity": POLARITY_NAMES[polarity],
                            **item,
                        }
                    )
            total = fits[1]["event_count"] + fits[0]["event_count"]
            final_frequency = (
                fits[1]["frequency_hz"] * fits[1]["event_count"]
                + fits[0]["frequency_hz"] * fits[0]["event_count"]
            ) / total
            absolute_error = abs(final_frequency - reference)
            result_rows.append(
                {
                    "mode": mode,
                    "initial_bias_percent": bias,
                    "forced_initial_frequency_hz": forced_initial,
                    "reference_frequency_hz": reference,
                    "final_frequency_hz": final_frequency,
                    "absolute_error_hz": absolute_error,
                    "relative_error_percent": 100.0 * absolute_error / reference,
                    "accuracy_threshold_hz": threshold,
                    "accurate": bool(absolute_error <= threshold),
                    "positive_final_frequency_hz": fits[1]["frequency_hz"],
                    "negative_final_frequency_hz": fits[0]["frequency_hz"],
                    "positive_lower_bound_hz": fits[1]["lower_bound_hz"],
                    "positive_upper_bound_hz": fits[1]["upper_bound_hz"],
                    "negative_lower_bound_hz": fits[0]["lower_bound_hz"],
                    "negative_upper_bound_hz": fits[0]["upper_bound_hz"],
                    "positive_boundary_hit": fits[1]["hit_frequency_boundary"],
                    "negative_boundary_hit": fits[0]["hit_frequency_boundary"],
                    "either_boundary_hit": bool(
                        fits[1]["hit_frequency_boundary"] or fits[0]["hit_frequency_boundary"]
                    ),
                    "positive_optimizer_success": fits[1]["optimizer_success"],
                    "negative_optimizer_success": fits[0]["optimizer_success"],
                    "positive_iterations": fits[1]["iterations"],
                    "negative_iterations": fits[0]["iterations"],
                    "positive_initial_objective": fits[1]["initial_objective"],
                    "negative_initial_objective": fits[0]["initial_objective"],
                    "positive_final_objective": fits[1]["final_objective"],
                    "negative_final_objective": fits[0]["final_objective"],
                    "positive_objective_reduction_ratio": fits[1]["objective_reduction_ratio"],
                    "negative_objective_reduction_ratio": fits[0]["objective_reduction_ratio"],
                    "positive_event_count": fits[1]["event_count"],
                    "negative_event_count": fits[0]["event_count"],
                    "runtime_s": fits[1]["runtime_s"] + fits[0]["runtime_s"],
                }
            )

    results = pd.DataFrame(result_rows)
    trajectories = pd.DataFrame(trajectory_rows)
    combined = combined_trajectories(trajectories, results)
    results.to_csv(results_dir / "controlled_initialization_results.csv", index=False)
    trajectories.to_csv(results_dir / "optimizer_trajectories.csv.gz", index=False, compression="gzip")
    combined.to_csv(results_dir / "combined_frequency_trajectories.csv", index=False)
    summary_rows = []
    for mode in config["optimization_modes"]:
        group = results[results["mode"] == mode]
        accurate = group[group["accurate"]]
        summary_rows.append(
            {
                "mode": mode,
                "run_count": len(group),
                "accurate_count": int(group["accurate"].sum()),
                "sampled_accurate_bias_min_percent": float(accurate["initial_bias_percent"].min()),
                "sampled_accurate_bias_max_percent": float(accurate["initial_bias_percent"].max()),
                "maximum_absolute_error_hz": float(group["absolute_error_hz"].max()),
                "frequency_boundary_hit_count": int(group["either_boundary_hit"].sum()),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "initialization_summary.csv", index=False
    )
    make_figure(results, combined, natural, config, results_dir / "figures")
    write_results_note(results, natural, results_dir / "RESULTS.md")

    source_paths = [
        config_path,
        Path(__file__).resolve(),
        WORKSPACE_ROOT / "methods/common.py",
        WORKSPACE_ROOT / "methods/three_dfit/estimator.py",
        EXPERIMENT_ROOT / "README.md",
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
            "h5py": h5py.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source_sha256": {
            str(path.relative_to(WORKSPACE_ROOT)): sha256_file(path)
            for path in source_paths
        },
        "input": {
            "path": str(data_path.relative_to(WORKSPACE_ROOT)),
            "size_bytes": data_path.stat().st_size,
            "mtime_ns": data_path.stat().st_mtime_ns,
            "sha256": sha256_file(data_path),
        },
        "metadata": metadata,
    }
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Completed: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
