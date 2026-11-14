"""Recreate the four-panel Fig. 3 layout with 20--1000 Hz real data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp01-fig3")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update(
    {
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.15,
        "lines.markersize": 5.0,
    }
)

METHOD_STYLE = {
    "3DFIT": ("#2878B5", "o"),
    "GPE": ("#F28522", "s"),
    "ECT": ("#2A9D4B", "^"),
}
WINDOW_STYLE = {
    0.5: ("#2878B5", "o"),
    1.0: ("#F28522", "s"),
    2.0: ("#2A9D4B", "^"),
}


def _method_rows(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "3DFIT":
        return raw[raw["method"] == method].copy()
    return raw[(raw["method"] == method) & np.isclose(raw["window_ms"], 1.0)].copy()


def _window_error_series(
    raw: pd.DataFrame, method: str, window_ms: float, frequencies: np.ndarray
) -> pd.DataFrame:
    rows = raw[
        (raw["method"] == method) & np.isclose(raw["window_ms"], window_ms)
    ][["true_frequency_hz", "success", "absolute_error_hz"]].copy()
    return pd.DataFrame({"true_frequency_hz": frequencies}).merge(
        rows, on="true_frequency_hz", how="left"
    )


def _figure_fixed_half_ms_rows(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return successful rows for panel (d)'s fixed 0.5 ms comparison."""
    if method == "3DFIT":
        return raw[
            (raw["method"] == method) & raw["success"].fillna(False)
        ].sort_values("true_frequency_hz")
    return raw[
        (raw["method"] == method)
        & raw["success"].fillna(False)
        & np.isclose(raw["window_ms"], 0.5)
    ].sort_values("true_frequency_hz")


def make_figure(results_dir: Path, output_pdf: Path) -> None:
    results_dir = Path(results_dir)
    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(results_dir / "raw_results.csv")
    raw = raw[(raw["true_frequency_hz"] >= 20.0) & (raw["true_frequency_hz"] <= 1000.0)].copy()
    frequencies = np.array(sorted(raw["true_frequency_hz"].unique()), dtype=float)
    figure_rows: list[dict[str, object]] = []

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.985, bottom=0.105, wspace=0.28, hspace=0.38)

    # (a) Fixed-1-ms method comparison.
    axis = axes[0, 0]
    axis.plot(frequencies, frequencies, "--", color="black", label="Reference")
    for frequency in frequencies:
        figure_rows.append(
            {"panel": "a_fixed_1ms_estimates", "series": "Reference", "window_ms": np.nan,
             "frequency_hz": frequency, "value_hz": frequency}
        )
    for method in ("3DFIT", "GPE", "ECT"):
        rows = _method_rows(raw, method).sort_values("true_frequency_hz")
        color, marker = METHOD_STYLE[method]
        axis.plot(
            rows["true_frequency_hz"], rows["estimated_frequency_hz"],
            color=color, marker=marker, label=method,
        )
        for _, row in rows.iterrows():
            figure_rows.append(
                {"panel": "a_fixed_1ms_estimates", "series": method,
                 "window_ms": np.nan if method == "3DFIT" else 1.0,
                 "frequency_hz": row["true_frequency_hz"],
                 "value_hz": row["estimated_frequency_hz"]}
            )
    axis.set_ylabel("Frequency Estimate (Hz)")
    axis.set_xlabel("Frequency (Hz)")
    axis.set_xlim(0, 1040)
    axis.set_ylim(0, 1040)
    axis.grid(alpha=0.28)
    axis.legend(ncol=2, loc="upper left")

    # (b, c) Window-dependent absolute errors.
    for axis, method, panel in ((axes[0, 1], "GPE", "b_gpe_window_error"),
                                (axes[1, 0], "ECT", "c_ect_window_error")):
        maximum = 0.0
        for window_ms in (0.5, 1.0, 2.0):
            series = _window_error_series(raw, method, window_ms, frequencies)
            color, marker = WINDOW_STYLE[window_ms]
            values = series["absolute_error_hz"].where(series["success"].fillna(False))
            axis.plot(
                series["true_frequency_hz"], values,
                color=color, marker=marker, label=f"{window_ms:g} ms",
            )
            if values.notna().any():
                maximum = max(maximum, float(values.max()))
            for frequency, value, success in zip(
                series["true_frequency_hz"], values, series["success"]
            ):
                figure_rows.append(
                    {"panel": panel, "series": method, "window_ms": window_ms,
                     "frequency_hz": frequency,
                     "value_hz": value,
                     "success": bool(success) if pd.notna(success) else False}
                )
        axis.set_ylabel("Frequency Error (Hz)")
        axis.set_xlabel("Frequency (Hz)")
        axis.set_xlim(0, 1040)
        axis.set_ylim(-0.02 * maximum, 1.06 * maximum)
        axis.grid(alpha=0.28)
        axis.legend(
            ncol=2,
            loc="upper left",
            title=f"{method} method",
            title_fontsize=8.5,
            alignment="left",
        )

    # (d) Per-frequency absolute errors with one fixed 0.5 ms window for both
    # framed baselines. 3DFIT remains continuous and window-free.
    axis = axes[1, 1]
    maximum = 0.0
    for method in ("3DFIT", "GPE", "ECT"):
        rows = _figure_fixed_half_ms_rows(raw, method)
        color, marker = METHOD_STYLE[method]
        axis.plot(
            rows["true_frequency_hz"], rows["absolute_error_hz"],
            color=color, marker=marker, label=method,
        )
        maximum = max(maximum, float(rows["absolute_error_hz"].max()))
        for _, row in rows.iterrows():
            figure_rows.append(
                {"panel": "d_absolute_error_fixed_0p5ms", "series": method,
                 "window_ms": row["window_ms"],
                 "frequency_hz": row["true_frequency_hz"],
                 "value_hz": row["absolute_error_hz"]}
            )
    axis.set_ylabel("Absolute Frequency Error (Hz)")
    axis.set_xlabel("Frequency (Hz)")
    axis.set_xlim(0, 1040)
    axis.set_ylim(0.0, 1.28 * maximum)
    axis.grid(alpha=0.28)
    axis.legend(ncol=3, loc="upper center")
    axis.text(
        0.98,
        0.82,
        "GPE/ECT window: 0.5 ms",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="0.35",
    )

    for axis, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        axis.text(0.5, -0.27, label, transform=axis.transAxes, ha="center", va="top", fontsize=10)

    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(figure_rows).to_csv(
        results_dir / "Fig3_real_20_1000_data.csv", index=False
    )
    summary_rows: list[dict[str, object]] = []
    for method in ("GPE", "ECT", "3DFIT"):
        rows = _figure_fixed_half_ms_rows(raw, method)
        absolute_errors = rows["absolute_error_hz"].to_numpy(dtype=float)
        relative_errors = rows["relative_error_percent"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "method": method,
                "records": int(len(rows)),
                "window_ms": np.nan if method == "3DFIT" else 0.5,
                "frequency_mae_hz": float(np.mean(absolute_errors)),
                "frequency_mre_percent": float(np.mean(relative_errors)),
                "frequency_rmse_hz": float(np.sqrt(np.mean(np.square(absolute_errors)))),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "Table_loudspeaker_20_1000_summary.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_figure(args.results, args.output)


if __name__ == "__main__":
    main()
