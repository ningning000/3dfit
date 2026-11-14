"""Create separate, axis-matched time/spectrum figures for each method."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"GPE": "#2878B5", "ECT": "#F28522", "3DFIT": "#2A9D4B"}


def _successful(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame["success"]
    if values.dtype == bool:
        mask = values
    else:
        mask = values.astype(str).str.lower().isin(("true", "1"))
    return frame[mask].copy()


def _select_rows(raw: pd.DataFrame, adapted: pd.DataFrame) -> pd.DataFrame:
    """Select the frozen adapted window, with 0.2 ms as coverage fallback."""
    rows: list[dict[str, Any]] = []
    raw_ok = _successful(raw)
    adapted_ok = _successful(adapted)
    for frequency in sorted(raw_ok["true_frequency_hz"].unique()):
        for method in ("GPE", "ECT", "3DFIT"):
            preferred = adapted_ok[
                (adapted_ok["true_frequency_hz"] == frequency)
                & (adapted_ok["method"] == method)
            ]
            if len(preferred):
                selected = preferred.iloc[0].to_dict()
                policy = "oracle_adapted" if method != "3DFIT" else "continuous"
            else:
                candidates = raw_ok[
                    (raw_ok["true_frequency_hz"] == frequency)
                    & (raw_ok["method"] == method)
                ].sort_values("window_ms", na_position="first")
                if candidates.empty:
                    continue
                selected = candidates.iloc[0].to_dict()
                policy = "smallest_available_window_fallback"
            selected["figure_selection_policy"] = policy
            rows.append(selected)
    return pd.DataFrame(rows)


def _signal_path(results_dir: Path, row: pd.Series) -> Path:
    frequency = float(row["true_frequency_hz"])
    method = str(row["method"])
    base = results_dir / "signals" / f"{frequency:g}hz"
    if method == "3DFIT":
        return base / "3dfit.npz"
    return base / f"{method.lower()}_{float(row['window_ms']):g}ms.npz"


def make_method_figures(results_dir: Path) -> None:
    """Write three independent figures per record using identical limits."""
    results_dir = Path(results_dir)
    raw = pd.read_csv(results_dir / "raw_results.csv")
    adapted = pd.read_csv(results_dir / "adapted_results.csv")
    selection = _select_rows(raw, adapted)
    selection.to_csv(results_dir / "method_figure_selection.csv", index=False)

    figure_root = results_dir / "method_figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    axes_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for frequency in sorted(selection["true_frequency_hz"].unique()):
        group = selection[selection["true_frequency_hz"] == frequency]
        loaded: dict[str, tuple[pd.Series, dict[str, np.ndarray]]] = {}
        for _, row in group.iterrows():
            path = _signal_path(results_dir, row)
            with np.load(path) as archive:
                loaded[str(row["method"])] = (
                    row,
                    {name: np.asarray(archive[name]) for name in archive.files},
                )

        if set(loaded) != {"GPE", "ECT", "3DFIT"}:
            continue

        duration = max(float(np.max(data["times"])) for _, data in loaded.values())
        displacement_limit = max(
            float(np.max(np.abs(data["displacement"])))
            for _, data in loaded.values()
        )
        displacement_limit = max(1e-9, 1.05 * displacement_limit)
        spectrum_upper = min(1000.0, max(100.0, 1.25 * float(frequency)))
        spectrum_limit = 0.0
        for _, data in loaded.values():
            mask = (
                (data["frequencies"] >= 5.0)
                & (data["frequencies"] <= spectrum_upper)
            )
            if np.any(mask):
                spectrum_limit = max(
                    spectrum_limit,
                    float(np.max(data["amplitude_spectrum"][mask])),
                )
        spectrum_limit = max(1e-12, 1.05 * spectrum_limit)

        axis_record = {
            "true_frequency_hz": frequency,
            "time_xmin_s": 0.0,
            "time_xmax_s": duration,
            "displacement_ymin_px": -displacement_limit,
            "displacement_ymax_px": displacement_limit,
            "spectrum_xmin_hz": 5.0,
            "spectrum_xmax_hz": spectrum_upper,
            "spectrum_ymin_px": 0.0,
            "spectrum_ymax_px": spectrum_limit,
        }
        axes_rows.append(axis_record)
        output_dir = figure_root / f"{frequency:g}hz"
        output_dir.mkdir(parents=True, exist_ok=True)

        for method in ("GPE", "ECT", "3DFIT"):
            row, data = loaded[method]
            reported = float(row["estimated_frequency_hz"])
            window_label = (
                "continuous timestamps"
                if method == "3DFIT"
                else f"window = {float(row['window_ms']):g} ms"
            )
            fig, (time_axis, spectrum_axis) = plt.subplots(
                2, 1, figsize=(8.0, 6.0), constrained_layout=True
            )
            time_axis.plot(
                data["times"], data["displacement"],
                color=COLORS[method], lw=0.9,
            )
            time_axis.set_xlim(axis_record["time_xmin_s"], axis_record["time_xmax_s"])
            time_axis.set_ylim(
                axis_record["displacement_ymin_px"],
                axis_record["displacement_ymax_px"],
            )
            time_axis.set_xlabel("Time (s)")
            time_axis.set_ylabel("Displacement (px)")
            time_axis.set_title(
                f"{method}: time displacement, reference = {frequency:g} Hz ({window_label})"
            )
            time_axis.grid(alpha=0.25)

            spectrum_mask = (
                (data["frequencies"] >= axis_record["spectrum_xmin_hz"])
                & (data["frequencies"] <= axis_record["spectrum_xmax_hz"])
            )
            spectrum_axis.plot(
                data["frequencies"][spectrum_mask],
                data["amplitude_spectrum"][spectrum_mask],
                color=COLORS[method], lw=0.9,
            )
            spectrum_axis.axvline(
                reported, color="#C43C39", ls="--", lw=1.1,
                label=f"reported = {reported:.3f} Hz",
            )
            spectrum_axis.set_xlim(
                axis_record["spectrum_xmin_hz"], axis_record["spectrum_xmax_hz"]
            )
            spectrum_axis.set_ylim(
                axis_record["spectrum_ymin_px"], axis_record["spectrum_ymax_px"]
            )
            spectrum_axis.set_xlabel("Frequency (Hz)")
            spectrum_axis.set_ylabel("Amplitude (px)")
            spectrum_axis.set_title(f"{method}: amplitude spectrum")
            spectrum_axis.grid(alpha=0.25)
            spectrum_axis.legend(fontsize=9)

            for suffix in ("png", "pdf"):
                fig.savefig(
                    output_dir / f"{method.lower()}_time_spectrum.{suffix}",
                    dpi=220 if suffix == "png" else None,
                    bbox_inches="tight",
                )
            plt.close(fig)

            for x_value, y_value in zip(data["times"], data["displacement"]):
                curve_rows.append(
                    {
                        "true_frequency_hz": frequency,
                        "method": method,
                        "window_ms": row["window_ms"],
                        "curve": "time_displacement",
                        "x": float(x_value),
                        "y": float(y_value),
                    }
                )
            for x_value, y_value in zip(
                data["frequencies"][spectrum_mask],
                data["amplitude_spectrum"][spectrum_mask],
            ):
                curve_rows.append(
                    {
                        "true_frequency_hz": frequency,
                        "method": method,
                        "window_ms": row["window_ms"],
                        "curve": "amplitude_spectrum",
                        "x": float(x_value),
                        "y": float(y_value),
                    }
                )

    pd.DataFrame(axes_rows).to_csv(
        results_dir / "method_figure_axes.csv", index=False
    )
    pd.DataFrame(curve_rows).to_csv(
        results_dir / "method_figure_curve_data.csv.gz",
        index=False,
        compression="gzip",
    )
