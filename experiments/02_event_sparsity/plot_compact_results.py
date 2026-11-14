"""Create the compact 3-by-3 signal figure for the 200 Hz sparsity test."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-exp03-200hz-compact")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


matplotlib.rcParams.update(
    {
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "lines.linewidth": 1.0,
    }
)

COLORS = {"GPE": "#2878B5", "ECT": "#F28522", "3DFIT": "#2A9D4B"}
METHODS = ("GPE", "ECT", "3DFIT")
DISPLAY_RETENTIONS = (100.0, 10.0, 2.0)


def retention_tag(value: float) -> str:
    return f"p{value:g}".replace(".", "p")


def load_signal(results_dir: Path, retention: float, method: str):
    path = results_dir / "signals" / retention_tag(retention) / f"{method.lower()}.npz"
    if not path.exists():
        return None
    with np.load(path) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def evaluate_3dfit_fit(signal: dict, times: np.ndarray) -> np.ndarray:
    """Evaluate the frozen 3DFIT displacement model at arbitrary times."""
    frequency = float(signal["reported_frequency_hz"].item())
    phase = float(signal["positive_phase_rad"].item())
    positive = (
        -float(signal["positive_amplitude_px"].item())
        * np.exp(-float(signal["positive_decay_per_s"].item()) * times)
        * np.sin(2.0 * np.pi * frequency * times + phase)
    )
    negative = (
        -float(signal["negative_amplitude_px"].item())
        * np.exp(-float(signal["negative_decay_per_s"].item()) * times)
        * np.sin(2.0 * np.pi * frequency * times + phase)
    )
    return 0.5 * (positive + negative)


def display_curve(
    signal: dict,
    method: str,
    time_min: float,
    time_max: float,
    three_dfit_curve_dt_s: float,
):
    """Return the method-appropriate curve used only for visualization.

    3DFIT is evaluated directly from its fitted parameters on a dense grid.
    The binned methods retain their original samples, with the first sample
    copied to 20 ms only to close the half-open record visually.
    """
    if method == "3DFIT":
        required = {
            "positive_amplitude_px",
            "negative_amplitude_px",
            "positive_decay_per_s",
            "negative_decay_per_s",
            "positive_phase_rad",
        }
        missing = required.difference(signal)
        if missing:
            raise RuntimeError(f"3DFIT signal is missing fit parameters: {missing}")
        step_count = int(round((time_max - time_min) / three_dfit_curve_dt_s))
        times = np.linspace(time_min, time_max, step_count + 1)
        raw_dense = evaluate_3dfit_fit(signal, times)
        raw_samples = evaluate_3dfit_fit(
            signal, np.asarray(signal["times"], dtype=float)
        )
        displacement = raw_dense - float(np.mean(raw_samples))
        return times, displacement, "continuous_3dfit_fit_0p1ms"

    time_mask = (signal["times"] >= time_min) & (signal["times"] <= time_max)
    times = np.asarray(signal["times"][time_mask], dtype=float)
    displacement = np.asarray(
        signal["display_displacement"][time_mask], dtype=float
    )
    if (
        times.size
        and np.isclose(times[0], time_min)
        and times[-1] < time_max
    ):
        times = np.append(times, time_max)
        displacement = np.append(displacement, displacement[0])
    return times, displacement, "binned_1ms_samples_with_periodic_endpoint"


def remove_superseded_figures(figures_dir: Path) -> None:
    for stem in (
        "Fig_exp03_200hz_20ms_sparsity_time",
        "Fig_exp03_200hz_20ms_sparsity_spectrum",
        "Fig_exp03_100hz_50ms_sparsity_time",
        "Fig_exp03_100hz_50ms_sparsity_spectrum",
    ):
        for suffix in ("pdf", "png"):
            path = figures_dir / f"{stem}.{suffix}"
            if path.exists():
                path.unlink()


def update_manifest(results_dir: Path, source_path: Path, workspace_root: Path) -> None:
    manifest_path = results_dir / "run_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_sha256"][str(source_path.relative_to(workspace_root))] = (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def make_plots(results_dir: Path) -> None:
    results_dir = Path(results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    remove_superseded_figures(figures_dir)

    config = json.loads((results_dir / "resolved_config.json").read_text(encoding="utf-8"))
    results = pd.read_csv(results_dir / "per_run_results.csv")
    time_min, time_max = map(float, config["time_plot_range_s"])
    requested_frequency_min, requested_frequency_max = map(
        float, config["spectrum_plot_range_hz"]
    )
    three_dfit_curve_dt_s = float(config["three_dfit_curve_dt_ms"]) * 1e-3

    loaded = {}
    for retention in DISPLAY_RETENTIONS:
        for method in METHODS:
            signal = load_signal(results_dir, retention, method)
            if signal is None:
                raise RuntimeError(f"Missing successful signal: {retention:g}% {method}")
            displacement = np.asarray(signal["displacement"], dtype=float).copy()
            if method == "GPE":
                displacement -= float(np.mean(displacement))
            signal["display_displacement"] = displacement
            loaded[(retention, method)] = signal

    available_frequency_max = min(
        float(np.max(signal["frequencies"])) for signal in loaded.values()
    )
    frequency_min = requested_frequency_min
    frequency_max = min(requested_frequency_max, available_frequency_max)

    displacement_limit = 0.0
    magnitude_limit = 0.0
    curve_rows = []
    peak_rows = []
    for (retention, method), signal in loaded.items():
        result_match = results[
            np.isclose(results["retention_percent"], retention)
            & (results["method"] == method)
            & results["success"].astype(bool)
        ]
        if len(result_match) != 1:
            raise RuntimeError(
                f"Expected one successful result for {retention:g}% {method}, "
                f"found {len(result_match)}"
            )
        estimated_frequency = float(result_match.iloc[0]["estimated_frequency_hz"])
        display_times, display_displacement, time_curve_source = display_curve(
            signal, method, time_min, time_max, three_dfit_curve_dt_s
        )
        frequency_mask = (
            (signal["frequencies"] >= frequency_min)
            & (signal["frequencies"] <= frequency_max)
        )
        displacement_limit = max(
            displacement_limit,
            float(np.max(np.abs(display_displacement))),
        )
        magnitude_limit = max(
            magnitude_limit, float(np.max(signal["magnitude"][frequency_mask]))
        )

        frequency_indices = np.flatnonzero(frequency_mask)
        peak_index = frequency_indices[
            int(np.argmax(signal["magnitude"][frequency_mask]))
        ]
        peak_frequency = float(signal["frequencies"][peak_index])
        peak_magnitude = float(signal["magnitude"][peak_index])
        peak_rows.append(
            {
                "retention_percent": retention,
                "method": method,
                "fft_peak_frequency_hz": peak_frequency,
                "fft_peak_magnitude": peak_magnitude,
                "estimated_frequency_hz": estimated_frequency,
                "marker_definition": "maximum_raw_fft_bin_within_display_band",
                "annotation_definition": "method_estimated_frequency_hz",
            }
        )

        curve_rows.extend(
            {
                "retention_percent": retention,
                "method": method,
                "curve": "display_time_displacement_px",
                "time_curve_source": time_curve_source,
                "gpe_mean_removed_for_display": method == "GPE",
                "x": float(x_value),
                "y": float(y_value),
            }
            for x_value, y_value in zip(
                display_times,
                display_displacement,
            )
        )
        curve_rows.extend(
            {
                "retention_percent": retention,
                "method": method,
                "curve": "raw_fft_magnitude",
                "time_curve_source": "not_applicable",
                "gpe_mean_removed_for_display": method == "GPE",
                "x": float(x_value),
                "y": float(y_value),
            }
            for x_value, y_value in zip(
                signal["frequencies"][frequency_mask],
                signal["magnitude"][frequency_mask],
            )
        )

    displacement_limit = max(1e-9, 1.05 * displacement_limit)
    magnitude_limit = max(1e-12, 1.08 * magnitude_limit)
    peak_data = pd.DataFrame(peak_rows)
    pd.DataFrame(curve_rows).to_csv(
        results_dir / "compact_signal_figure_data.csv.gz",
        index=False,
        compression="gzip",
    )
    peak_data.to_csv(results_dir / "compact_signal_peaks.csv", index=False)
    pd.DataFrame(
        [
            {
                "time_xmin_s": time_min,
                "time_xmax_s": time_max,
                "displacement_ymin_px": -displacement_limit,
                "displacement_ymax_px": displacement_limit,
                "frequency_xmin_hz": 0.0,
                "frequency_xmax_hz": frequency_max,
                "magnitude_ymin": 0.0,
                "magnitude_ymax": magnitude_limit,
                "spectrum_quantity": "raw_abs_fft",
                "normalization": "none",
                "gpe_display_centering": "subtract_time_mean",
                "spectrum_marker": "maximum_raw_fft_bin",
                "frequency_annotation": "method_estimated_frequency_hz",
                "three_dfit_time_curve_step_ms": 1000.0 * three_dfit_curve_dt_s,
            }
        ]
    ).to_csv(results_dir / "compact_signal_axes.csv", index=False)

    fig = plt.figure(figsize=(11.6, 8.3))
    outer = fig.add_gridspec(
        3,
        3,
        left=0.072,
        right=0.99,
        bottom=0.068,
        top=0.968,
        wspace=0.25,
        hspace=0.26,
    )
    for row_index, retention in enumerate(DISPLAY_RETENTIONS):
        for column_index, method in enumerate(METHODS):
            inner = outer[row_index, column_index].subgridspec(
                2, 1, height_ratios=(1.0, 0.82), hspace=0.43
            )
            time_axis = fig.add_subplot(inner[0, 0])
            spectrum_axis = fig.add_subplot(inner[1, 0])
            signal = loaded[(retention, method)]
            display_times, display_displacement, _ = display_curve(
                signal, method, time_min, time_max, three_dfit_curve_dt_s
            )
            frequency_mask = (
                (signal["frequencies"] >= frequency_min)
                & (signal["frequencies"] <= frequency_max)
            )
            peak = peak_data[
                np.isclose(peak_data["retention_percent"], retention)
                & (peak_data["method"] == method)
            ].iloc[0]

            time_axis.plot(
                display_times * 1000.0,
                display_displacement,
                color=COLORS[method],
            )
            spectrum_axis.plot(
                signal["frequencies"][frequency_mask],
                signal["magnitude"][frequency_mask],
                color=COLORS[method],
            )
            spectrum_axis.scatter(
                [peak["fft_peak_frequency_hz"]],
                [peak["fft_peak_magnitude"]],
                s=22,
                color=COLORS[method],
                edgecolor="black",
                linewidth=0.45,
                zorder=3,
            )
            spectrum_axis.text(
                0.97,
                0.90,
                rf"$\hat{{f}}$ = {peak['estimated_frequency_hz']:.3f} Hz",
                ha="right",
                va="top",
                transform=spectrum_axis.transAxes,
                fontsize=7.5,
            )

            time_axis.set_xlim(time_min * 1000.0, time_max * 1000.0)
            time_axis.set_ylim(-displacement_limit, displacement_limit)
            time_axis.set_xticks([0.0, 5.0, 10.0, 15.0, 20.0])
            spectrum_axis.set_xlim(0.0, frequency_max)
            spectrum_axis.set_ylim(0.0, magnitude_limit)
            spectrum_axis.set_xticks([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
            time_axis.set_title(f"{method} | retained {retention:g}%", pad=2.5)
            time_axis.set_xlabel("Time (ms)", labelpad=1.5)
            spectrum_axis.set_xlabel("Frequency (Hz)", labelpad=1.0)
            time_axis.set_ylabel("Displacement (px)", labelpad=2.0)
            spectrum_axis.set_ylabel("Magnitude", labelpad=2.0)
            time_axis.grid(alpha=0.16, linewidth=0.55)
            spectrum_axis.grid(alpha=0.16, linewidth=0.55)
            for axis in (time_axis, spectrum_axis):
                axis.tick_params(width=0.7, length=3.0, pad=1.8)
                for spine in axis.spines.values():
                    spine.set_linewidth(0.75)

    for suffix in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"Fig_exp03_200hz_sparse_signals.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)

    workspace_root = Path(__file__).resolve().parents[2]
    update_manifest(results_dir, Path(__file__).resolve(), workspace_root)


if __name__ == "__main__":
    make_plots(Path(__file__).resolve().parents[2] / "results/02_event_sparsity")
