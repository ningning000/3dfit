"""Plot Experiment 01 exclusively from archived CSV result data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp01")

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from method_plots import make_method_figures

matplotlib.rcParams["axes.unicode_minus"] = False

COLORS = {"GPE": "#2878B5", "ECT": "#F28522", "3DFIT": "#2A9D4B"}
MARKERS = {0.2: "o", 0.5: "s", 1.0: "^", 2.0: "D"}


def _ascii_log_tick(value: float, _position: float) -> str:
    """Avoid environment-dependent Unicode-minus glyphs on log axes."""
    if value <= 0:
        return ""
    exponent = int(round(np.log10(value)))
    return f"1e{exponent:+d}"


def _successful(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["success"].astype(bool)].copy()


def make_plots(results_dir: Path) -> None:
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(results_dir / "raw_results.csv")
    adapted = pd.read_csv(results_dir / "adapted_results.csv")
    raw_ok = _successful(raw)
    adapted_ok = _successful(adapted)
    method_counts = adapted_ok.groupby("true_frequency_hz")["method"].nunique()
    common_frequencies = method_counts[method_counts == 3].index
    adapted_comparable = adapted_ok[
        adapted_ok["true_frequency_hz"].isin(common_frequencies)
    ].copy()

    figure_rows = []
    fixed_two = raw_ok[
        (raw_ok["method"].isin(["GPE", "ECT"]))
        & np.isclose(raw_ok["window_ms"], 2.0)
    ].copy()
    fixed_two["panel"] = "fixed_2ms_estimate"
    figure_rows.append(fixed_two)
    for method in ("GPE", "ECT"):
        subset = raw_ok[raw_ok["method"] == method].copy()
        subset["panel"] = f"{method.lower()}_window_error"
        figure_rows.append(subset)
    adapted_copy = adapted_comparable.copy()
    adapted_copy["panel"] = "adapted_error"
    figure_rows.append(adapted_copy)
    pd.concat(figure_rows, ignore_index=True).to_csv(
        results_dir / "figure1_data.csv", index=False
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ax = axes[0, 0]
    reference = np.linspace(0.0, 1550.0, 500)
    ax.plot(reference, reference, color="black", ls="--", lw=1.0, label="Ideal")
    for method in ("GPE", "ECT"):
        subset = fixed_two[fixed_two["method"] == method].sort_values(
            "true_frequency_hz"
        )
        ax.plot(
            subset["true_frequency_hz"],
            subset["estimated_frequency_hz"],
            marker="o",
            lw=1.2,
            ms=4,
            color=COLORS[method],
            label=method,
        )
    if not fixed_two.empty:
        alias = fixed_two[fixed_two["method"] == "ECT"].sort_values(
            "true_frequency_hz"
        )
        ax.plot(
            alias["true_frequency_hz"],
            alias["predicted_alias_hz"],
            color="0.45",
            ls=":",
            lw=1.1,
            label="2 ms alias branch",
        )
    ax.set(xlabel="Reference frequency (Hz)", ylabel="Estimated frequency (Hz)")
    ax.set_title("(a) Fixed 2 ms window")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    for axis, method, label in (
        (axes[0, 1], "GPE", "(b) GPE"),
        (axes[1, 0], "ECT", "(c) ECT"),
    ):
        method_rows = raw_ok[raw_ok["method"] == method]
        for window in sorted(method_rows["window_ms"].dropna().unique()):
            subset = method_rows[np.isclose(method_rows["window_ms"], window)].sort_values(
                "true_frequency_hz"
            )
            axis.plot(
                subset["true_frequency_hz"],
                np.maximum(subset["absolute_error_hz"], 1e-6),
                marker=MARKERS.get(float(window), "o"),
                ms=4,
                lw=1.1,
                label=f"{window:g} ms",
            )
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(FuncFormatter(_ascii_log_tick))
        axis.set(xlabel="Reference frequency (Hz)", ylabel="Absolute error (Hz)")
        axis.set_title(label + " fixed-window error")
        axis.grid(alpha=0.25, which="both")
        axis.legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    for method in ("GPE", "ECT", "3DFIT"):
        subset = adapted_comparable[adapted_comparable["method"] == method].sort_values(
            "true_frequency_hz"
        )
        ax.plot(
            subset["true_frequency_hz"],
            np.maximum(subset["absolute_error_hz"], 1e-6),
            marker="o",
            ms=4,
            lw=1.2,
            color=COLORS[method],
            label=method,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_ascii_log_tick))
    ax.set(xlabel="Reference frequency (Hz)", ylabel="Absolute error (Hz)")
    ax.set_title("(d) Oracle-adapted window comparison")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)

    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig1_wideband_window.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    make_method_figures(results_dir)

    band_order = ["20-100", "200-500", "600-1000"]
    methods = ["GPE", "ECT", "3DFIT"]
    band_masks = {
        "20-100": lambda values: values <= 100.0,
        "200-500": lambda values: (values >= 200.0) & (values <= 500.0),
        "600-1000": lambda values: values >= 600.0,
    }
    figure2_rows = []
    for band in band_order:
        in_band = band_masks[band](adapted_comparable["true_frequency_hz"])
        for method in methods:
            subset = adapted_comparable[
                in_band & (adapted_comparable["method"] == method)
            ]
            errors = subset["estimated_frequency_hz"] - subset["true_frequency_hz"]
            figure2_rows.append(
                {
                    "method": method,
                    "frequency_band": band,
                    "measurements": len(subset),
                    "rmse_hz": float(np.sqrt(np.mean(errors**2))),
                    "frequency_set_policy": "intersection_available_for_all_three_methods",
                }
            )
    summary_plot = pd.DataFrame(figure2_rows)
    summary_plot.to_csv(results_dir / "figure2_data.csv", index=False)
    x = np.arange(len(band_order), dtype=float)
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    for index, method in enumerate(methods):
        values = []
        for band in band_order:
            row = summary_plot[
                (summary_plot["method"] == method)
                & (summary_plot["frequency_band"] == band)
            ]
            values.append(float(row["rmse_hz"].iloc[0]) if len(row) else np.nan)
        ax.bar(
            x + (index - 1) * width,
            values,
            width,
            color=COLORS[method],
            label=method,
        )
    ax.set_xticks(x, band_order)
    ax.set_ylabel("Frequency RMSE (Hz)")
    ax.set_xlabel("Frequency band (Hz)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_ascii_log_tick))
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend()
    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig2_band_rmse.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    make_plots(args.results)


if __name__ == "__main__":
    main()
