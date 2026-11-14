"""Measure the initialization capture range of profile-multistart 3DFIT at 300 Hz."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-profile-capture-300hz")
os.environ.setdefault("HDF5_PLUGIN_PATH", "/usr/local/lib/hdf5/plugin")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR
WORKSPACE_ROOT = CODE_DIR.parents[1]
RUNNER_PATH = CODE_DIR / "run_experiment.py"
OUTPUT_DIR = WORKSPACE_ROOT / "results/03_frequency_initialization/capture_range"

INITIAL_BIASES_PERCENT = np.arange(-15.0, 15.0 + 0.5, 1.0)
FINAL_ERROR_THRESHOLD_PERCENT = 2.0
PROFILE_HALF_WIDTH_FRACTION = 0.08
PROFILE_STEP_HZ = 0.1
PROFILE_TOP_CANDIDATES = 8
PROFILE_MIN_SEPARATION_HZ = 0.5


def load_experiment_helpers():
    spec = importlib.util.spec_from_file_location("exp02_capture_helpers", RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load experiment helpers from {RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile_loss_one_polarity(
    prepared: dict[str, Any], frequency_hz: float, initial_decay_per_s: float
) -> float:
    """Profile amplitude, phase, and offset analytically at a fixed frequency."""
    elapsed_t = prepared["elapsed_t"]
    target = -prepared["coordinate"]
    envelope = np.exp(-initial_decay_per_s * elapsed_t)
    phase = 2.0 * np.pi * float(frequency_hz) * elapsed_t
    sine = envelope * np.sin(phase)
    cosine = envelope * np.cos(phase)
    design = np.column_stack((sine, cosine, np.ones_like(elapsed_t)))
    gram = design.T @ design
    rhs = design.T @ target
    coefficients = np.linalg.solve(gram, rhs)
    residual_energy = max(float(target @ target - rhs @ coefficients), 0.0)
    return residual_energy / (
        len(elapsed_t) * float(prepared["coordinate_scale"]) ** 2
    )


def select_separated_candidates(local_profile: pd.DataFrame) -> list[float]:
    selected: list[float] = []
    for row in local_profile.sort_values("combined_profile_loss").itertuples():
        value = float(row.frequency_hz)
        if all(abs(value - previous) >= PROFILE_MIN_SEPARATION_HZ for previous in selected):
            selected.append(value)
        if len(selected) == PROFILE_TOP_CANDIDATES:
            break
    return selected


def run() -> tuple[pd.DataFrame, dict[str, Any], Path]:
    exp02 = load_experiment_helpers()
    config = json.loads((WORKSPACE_ROOT / "configs/loudspeaker/frequency_initialization.json").read_text(encoding="utf-8"))
    reference_hz = float(config["reference_frequency_hz"])
    data_path = WORKSPACE_ROOT / config["data_file"]
    raw, reference_us, metadata = exp02.load_roi_events(
        data_path, tuple(config["roi"]), float(config["duration_s"])
    )
    method_config = exp02.estimator_config(config)
    prepared = {
        polarity: exp02.prepare_polarity(raw, polarity, reference_us, method_config)
        for polarity in (1, 0)
    }

    seeds = reference_hz * (1.0 + INITIAL_BIASES_PERCENT / 100.0)
    profile_lower_hz = float(np.min(seeds * (1.0 - PROFILE_HALF_WIDTH_FRACTION)))
    profile_upper_hz = float(np.max(seeds * (1.0 + PROFILE_HALF_WIDTH_FRACTION)))
    profile_grid_hz = np.arange(
        profile_lower_hz,
        profile_upper_hz + 0.5 * PROFILE_STEP_HZ,
        PROFILE_STEP_HZ,
    )

    total_events = sum(prepared[p]["fit_event_count"] for p in (1, 0))
    profile_rows = []
    print(
        f"Computing one shared profile grid: {profile_lower_hz:.1f}-"
        f"{profile_upper_hz:.1f} Hz ({len(profile_grid_hz)} points)"
    )
    for index, frequency_hz in enumerate(profile_grid_hz, start=1):
        positive_loss = profile_loss_one_polarity(
            prepared[1], frequency_hz, method_config.initial_decay_per_s
        )
        negative_loss = profile_loss_one_polarity(
            prepared[0], frequency_hz, method_config.initial_decay_per_s
        )
        combined_loss = (
            positive_loss * prepared[1]["fit_event_count"]
            + negative_loss * prepared[0]["fit_event_count"]
        ) / total_events
        profile_rows.append(
            {
                "frequency_hz": float(frequency_hz),
                "combined_profile_loss": combined_loss,
                "positive_profile_loss": positive_loss,
                "negative_profile_loss": negative_loss,
            }
        )
        if index % 250 == 0 or index == len(profile_grid_hz):
            print(f"  profile {index}/{len(profile_grid_hz)}")
    profile_df = pd.DataFrame(profile_rows)

    fit_cache: dict[float, dict[str, Any]] = {}

    def refine_candidate(candidate_hz: float) -> dict[str, Any]:
        cache_key = round(float(candidate_hz), 6)
        if cache_key in fit_cache:
            return fit_cache[cache_key]
        fits = {}
        for polarity in (1, 0):
            fits[polarity], _ = exp02.forced_fit(
                prepared[polarity], candidate_hz, "frozen_local", method_config
            )
        event_total = fits[1]["event_count"] + fits[0]["event_count"]
        final_hz = (
            fits[1]["frequency_hz"] * fits[1]["event_count"]
            + fits[0]["frequency_hz"] * fits[0]["event_count"]
        ) / event_total
        fit_total = fits[1]["fit_event_count"] + fits[0]["fit_event_count"]
        normalized_final_loss = (
            fits[1]["final_objective"] / prepared[1]["coordinate_scale"] ** 2
            * fits[1]["fit_event_count"]
            + fits[0]["final_objective"] / prepared[0]["coordinate_scale"] ** 2
            * fits[0]["fit_event_count"]
        ) / fit_total
        result = {
            "candidate_frequency_hz": float(candidate_hz),
            "positive_final_frequency_hz": float(fits[1]["frequency_hz"]),
            "negative_final_frequency_hz": float(fits[0]["frequency_hz"]),
            "final_frequency_hz": float(final_hz),
            "normalized_final_loss": float(normalized_final_loss),
            "runtime_s": float(fits[1]["runtime_s"] + fits[0]["runtime_s"]),
        }
        fit_cache[cache_key] = result
        return result

    summary_rows = []
    candidate_rows = []
    for bias_index, initial_bias_percent in enumerate(INITIAL_BIASES_PERCENT, start=1):
        forced_seed_hz = reference_hz * (1.0 + initial_bias_percent / 100.0)
        local_lower_hz = forced_seed_hz * (1.0 - PROFILE_HALF_WIDTH_FRACTION)
        local_upper_hz = forced_seed_hz * (1.0 + PROFILE_HALF_WIDTH_FRACTION)
        local_profile = profile_df[
            (profile_df["frequency_hz"] >= local_lower_hz - 1e-9)
            & (profile_df["frequency_hz"] <= local_upper_hz + 1e-9)
        ]
        candidates = select_separated_candidates(local_profile)
        local_results = []
        for rank, candidate_hz in enumerate(candidates, start=1):
            refined = dict(refine_candidate(candidate_hz))
            profile_index = (local_profile["frequency_hz"] - candidate_hz).abs().idxmin()
            row = {
                "initial_bias_percent": float(initial_bias_percent),
                "forced_seed_hz": float(forced_seed_hz),
                "candidate_rank_by_profile": rank,
                "candidate_profile_loss": float(
                    local_profile.loc[profile_index, "combined_profile_loss"]
                ),
                **refined,
            }
            candidate_rows.append(row)
            local_results.append(row)
        best = min(local_results, key=lambda item: item["normalized_final_loss"])
        final_absolute_error_hz = abs(best["final_frequency_hz"] - reference_hz)
        final_relative_error_percent = final_absolute_error_hz / reference_hz * 100.0
        summary_rows.append(
            {
                "mode": "profile_multistart",
                "initial_bias_percent": float(initial_bias_percent),
                "forced_seed_hz": float(forced_seed_hz),
                "selected_candidate_hz": best["candidate_frequency_hz"],
                "final_frequency_hz": best["final_frequency_hz"],
                "final_absolute_error_hz": final_absolute_error_hz,
                "final_relative_error_percent": final_relative_error_percent,
                "accurate_within_2_percent": bool(
                    final_relative_error_percent <= FINAL_ERROR_THRESHOLD_PERCENT
                ),
                "selected_final_loss": best["normalized_final_loss"],
                "candidate_count": len(local_results),
            }
        )
        print(
            f"  bias {initial_bias_percent:+.0f}% ({bias_index}/{len(INITIAL_BIASES_PERCENT)}): "
            f"final={best['final_frequency_hz']:.6f} Hz, "
            f"error={final_relative_error_percent:.3f}%"
        )

    summary_df = pd.DataFrame(summary_rows)
    candidate_df = pd.DataFrame(candidate_rows)
    accurate_df = summary_df[summary_df["accurate_within_2_percent"]]
    if accurate_df.empty:
        lower_accurate_bias = None
        upper_accurate_bias = None
        lower_crossing_bias = None
        upper_crossing_bias = None
    else:
        lower_accurate_bias = float(accurate_df["initial_bias_percent"].min())
        upper_accurate_bias = float(accurate_df["initial_bias_percent"].max())
        lower_failure = summary_df[
            summary_df["initial_bias_percent"] < lower_accurate_bias
        ].tail(1)
        upper_failure = summary_df[
            summary_df["initial_bias_percent"] > upper_accurate_bias
        ].head(1)

        def interpolate_threshold(first: pd.Series, second: pd.Series) -> float:
            x1 = float(first["initial_bias_percent"])
            y1 = float(first["final_relative_error_percent"])
            x2 = float(second["initial_bias_percent"])
            y2 = float(second["final_relative_error_percent"])
            return x1 + (FINAL_ERROR_THRESHOLD_PERCENT - y1) * (x2 - x1) / (y2 - y1)

        lower_crossing_bias = (
            interpolate_threshold(lower_failure.iloc[0], accurate_df.iloc[0])
            if not lower_failure.empty else None
        )
        upper_crossing_bias = (
            interpolate_threshold(accurate_df.iloc[-1], upper_failure.iloc[0])
            if not upper_failure.empty else None
        )
    boundary_summary = {
        "accuracy_definition": "final relative frequency error <= 2%",
        "tested_initial_bias_min_percent": float(INITIAL_BIASES_PERCENT.min()),
        "tested_initial_bias_max_percent": float(INITIAL_BIASES_PERCENT.max()),
        "tested_bias_step_percent": 1.0,
        "lowest_accurate_initial_bias_percent": lower_accurate_bias,
        "highest_accurate_initial_bias_percent": upper_accurate_bias,
        "interpolated_lower_2_percent_crossing": lower_crossing_bias,
        "interpolated_upper_2_percent_crossing": upper_crossing_bias,
        "accurate_count": int(summary_df["accurate_within_2_percent"].sum()),
        "failed_count": int((~summary_df["accurate_within_2_percent"]).sum()),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profile_df.to_csv(OUTPUT_DIR / "shared_frequency_profile.csv", index=False)
    candidate_df.to_csv(OUTPUT_DIR / "candidate_refinements.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "initialization_capture_range.csv", index=False)
    (OUTPUT_DIR / "boundary_summary.json").write_text(
        json.dumps(boundary_summary, indent=2), encoding="utf-8"
    )
    protocol = {
        "data_file": config["data_file"],
        "reference_frequency_hz": reference_hz,
        "initial_bias_percent": INITIAL_BIASES_PERCENT.tolist(),
        "final_error_threshold_percent": FINAL_ERROR_THRESHOLD_PERCENT,
        "profile_half_width_fraction": PROFILE_HALF_WIDTH_FRACTION,
        "profile_step_hz": PROFILE_STEP_HZ,
        "profile_top_candidates": PROFILE_TOP_CANDIDATES,
        "profile_minimum_candidate_separation_hz": PROFILE_MIN_SEPARATION_HZ,
        "selection_rule": "minimum normalized final objective among refined candidates",
        "event_metadata": metadata,
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    fig, axis = plt.subplots(figsize=(7.1, 4.8))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.20, top=0.96)
    x = summary_df["initial_bias_percent"].to_numpy()
    y = summary_df["final_relative_error_percent"].to_numpy()
    accurate = summary_df["accurate_within_2_percent"].to_numpy(dtype=bool)
    axis.plot(x, y, color="black", linewidth=1.8, label="Error trend", zorder=1)
    axis.scatter(
        x[accurate], y[accurate], s=42, facecolors="white", edgecolors="#6B6B6B",
        linewidths=1.2, label="Accurate (error <= 2%)", zorder=3
    )
    axis.scatter(
        x[~accurate], y[~accurate], s=50, color="#E64B45", marker="x",
        linewidths=1.5, label="Failed (error > 2%)", zorder=3
    )
    axis.axhline(
        FINAL_ERROR_THRESHOLD_PERCENT, color="#4D4D4D", linestyle="--",
        linewidth=1.3, label="2% threshold", zorder=0
    )
    if lower_crossing_bias is not None and upper_crossing_bias is not None:
        axis.text(
            0.5, 0.10,
            f"Interpolated 2% capture range: {lower_crossing_bias:+.2f}% to {upper_crossing_bias:+.2f}%",
            transform=axis.transAxes, ha="center", va="bottom", fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88,
                  "edgecolor": "0.75"},
        )
    axis.set_xlim(float(x.min()) - 0.6, float(x.max()) + 0.6)
    axis.set_ylim(bottom=-0.35, top=max(2.5, float(np.nanmax(y)) * 1.10))
    axis.set_xlabel("Initial Frequency Deviation (%)")
    axis.set_ylabel("Final Relative Frequency Error (%)")
    axis.grid(alpha=0.22)
    axis.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True)
    axis.text(0.5, -0.23, "(a)", transform=axis.transAxes, ha="center", va="top")
    for suffix in ("pdf", "png"):
        fig.savefig(
            OUTPUT_DIR / f"Fig_profile_multistart_capture_range_300hz.{suffix}",
            dpi=300 if suffix == "png" else None,
        )
    plt.close(fig)

    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(json.dumps(boundary_summary, indent=2))
    return summary_df, boundary_summary, OUTPUT_DIR


if __name__ == "__main__":
    run()
