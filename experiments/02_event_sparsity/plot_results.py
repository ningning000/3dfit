"""Plot archived Experiment 03 signals without amplitude normalization."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp03-sparsity")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["axes.unicode_minus"] = False
COLORS = {"GPE": "#2878B5", "ECT": "#F28522", "3DFIT": "#2A9D4B"}
METHODS = ("GPE", "ECT", "3DFIT")


def retention_tag(value: float) -> str:
    return f"p{value:g}".replace(".", "p")


def load_signals(results_dir: Path, results: pd.DataFrame) -> dict[tuple[float, str], dict[str, np.ndarray]]:
    loaded: dict[tuple[float, str], dict[str, np.ndarray]] = {}
    for _, row in results[results["success"].astype(bool)].iterrows():
        retention = float(row["retention_percent"])
        method = str(row["method"])
        path = results_dir / "signals" / retention_tag(retention) / f"{method.lower()}.npz"
        with np.load(path) as archive:
            loaded[(retention, method)] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
    return loaded


def make_plots(results_dir: Path) -> None:
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(results_dir / "per_run_results.csv")
    config = json.loads((results_dir / "resolved_config.json").read_text(encoding="utf-8"))
    retentions = [float(value) for value in config["retention_percent"]]
    time_min, time_max = map(float, config["time_plot_range_s"])
    spectrum_min, spectrum_max = map(float, config["spectrum_plot_range_hz"])
    reference = float(config["reference_frequency_hz"])
    loaded = load_signals(results_dir, results)

    displacement_limit = 0.0
    spectrum_limit = 0.0
    curve_rows = []
    for (retention, method), signal in loaded.items():
        time_mask = (signal["times"] >= time_min) & (signal["times"] <= time_max)
        spectrum_mask = (
            (signal["frequencies"] >= spectrum_min)
            & (signal["frequencies"] <= spectrum_max)
        )
        displacement_limit = max(
            displacement_limit, float(np.max(np.abs(signal["displacement"][time_mask])))
        )
        spectrum_limit = max(
            spectrum_limit, float(np.max(signal["amplitude_spectrum"][spectrum_mask]))
        )
        for x_value, y_value in zip(signal["times"][time_mask], signal["displacement"][time_mask]):
            curve_rows.append(
                {"retention_percent": retention, "method": method,
                 "curve": "time_displacement_px", "x": float(x_value), "y": float(y_value)}
            )
        for x_value, y_value in zip(signal["frequencies"][spectrum_mask], signal["amplitude_spectrum"][spectrum_mask]):
            curve_rows.append(
                {"retention_percent": retention, "method": method,
                 "curve": "amplitude_spectrum_px", "x": float(x_value), "y": float(y_value)}
            )
    displacement_limit = max(1e-9, 1.05 * displacement_limit)
    spectrum_limit = max(1e-12, 1.05 * spectrum_limit)
    pd.DataFrame(curve_rows).to_csv(
        results_dir / "figure_curve_data.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(
        [{
            "time_xmin_s": time_min,
            "time_xmax_s": time_max,
            "displacement_ymin_px": -displacement_limit,
            "displacement_ymax_px": displacement_limit,
            "spectrum_xmin_hz": spectrum_min,
            "spectrum_xmax_hz": spectrum_max,
            "spectrum_ymin_px": 0.0,
            "spectrum_ymax_px": spectrum_limit,
            "normalization": "none",
        }]
    ).to_csv(results_dir / "figure_axes.csv", index=False)

    fig, axes = plt.subplots(
        len(retentions), len(METHODS), figsize=(12.0, 2.15 * len(retentions)),
        sharex=False, sharey=False, constrained_layout=True,
    )
    for row_index, retention in enumerate(retentions):
        for column_index, method in enumerate(METHODS):
            axis = axes[row_index, column_index]
            key = (retention, method)
            result_row = results[
                (np.isclose(results["retention_percent"], retention))
                & (results["method"] == method)
            ].iloc[0]
            if key in loaded:
                signal = loaded[key]
                mask = (signal["times"] >= time_min) & (signal["times"] <= time_max)
                axis.plot(
                    signal["times"][mask] * 1000.0,
                    signal["displacement"][mask],
                    color=COLORS[method], lw=0.85,
                )
                estimate = float(result_row["estimated_frequency_hz"])
                annotation = f"$\\hat{{f}}$={estimate:.3f} Hz"
            else:
                annotation = "Failed"
                axis.text(0.5, 0.5, str(result_row["error_message"]), ha="center", va="center", transform=axis.transAxes, fontsize=7, wrap=True)
            axis.text(0.98, 0.92, annotation, ha="right", va="top", transform=axis.transAxes, fontsize=8)
            axis.set_xlim(time_min * 1000.0, time_max * 1000.0)
            axis.set_ylim(-displacement_limit, displacement_limit)
            axis.set_xlabel("Time (ms)")
            axis.set_ylabel("Displacement (px)")
            axis.set_title(f"{method}, retained {retention:g}%")
            axis.grid(alpha=0.22)
    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig_exp03_300hz_sparsity_time.{suffix}",
            dpi=300 if suffix == "png" else None, bbox_inches="tight",
        )
    plt.close(fig)

    fig, axes = plt.subplots(
        len(retentions), len(METHODS), figsize=(12.0, 2.15 * len(retentions)),
        sharex=False, sharey=False, constrained_layout=True,
    )
    for row_index, retention in enumerate(retentions):
        for column_index, method in enumerate(METHODS):
            axis = axes[row_index, column_index]
            key = (retention, method)
            result_row = results[
                (np.isclose(results["retention_percent"], retention))
                & (results["method"] == method)
            ].iloc[0]
            if key in loaded:
                signal = loaded[key]
                mask = (
                    (signal["frequencies"] >= spectrum_min)
                    & (signal["frequencies"] <= spectrum_max)
                )
                axis.plot(
                    signal["frequencies"][mask], signal["amplitude_spectrum"][mask],
                    color=COLORS[method], lw=0.85,
                )
                estimate = float(result_row["estimated_frequency_hz"])
                axis.axvline(reference, color="0.35", ls=":", lw=0.9)
                axis.axvline(estimate, color="#C43C39", ls="--", lw=1.0)
                annotation = f"$\\hat{{f}}$={estimate:.3f} Hz"
            else:
                annotation = "Failed"
                axis.text(0.5, 0.5, str(result_row["error_message"]), ha="center", va="center", transform=axis.transAxes, fontsize=7, wrap=True)
            axis.text(0.98, 0.92, annotation, ha="right", va="top", transform=axis.transAxes, fontsize=8)
            axis.set_xlim(spectrum_min, spectrum_max)
            axis.set_ylim(0.0, spectrum_limit)
            axis.set_xlabel("Frequency (Hz)")
            axis.set_ylabel("Amplitude (px)")
            axis.set_title(f"{method}, retained {retention:g}%")
            axis.grid(alpha=0.22)
    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig_exp03_300hz_sparsity_spectrum.{suffix}",
            dpi=300 if suffix == "png" else None, bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    make_plots(args.results)


if __name__ == "__main__":
    main()
