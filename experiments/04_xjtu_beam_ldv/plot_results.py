"""Paper figures for Experiment 04 from archived best-sample signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"GPE": "#2878B5", "ECT": "#F28522", "3DFIT": "#2A9D4B", "LDV": "#8E44AD"}
ORDER = ("GPE", "ECT", "3DFIT", "LDV")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
})


def _scalar(data, name: str) -> float:
    return float(np.asarray(data[name]).reshape(-1)[0])


def make_figures(results_dir: Path, config: Dict) -> List[Path]:
    best = json.loads((results_dir / "best_sample.json").read_text(encoding="utf-8"))
    sample_id = best["sample_id"]
    data = np.load(results_dir / "signals" / f"{sample_id}.npz")
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    methods = list(ORDER)

    time_rows = []
    spectrum_rows = []
    for method in methods:
        times = data[f"{method}_times"]
        displacement = data[f"{method}_displacement"]
        fitted = data[f"{method}_fitted"]
        unit = "mm" if method == "LDV" else "px"
        time_rows.extend({
            "sample_id": sample_id,
            "method": method,
            "time_s": float(t),
            "displacement": float(y),
            "fitted_displacement": float(yhat),
            "unit": unit,
        } for t, y, yhat in zip(times, displacement, fitted))
        frequencies = data[f"{method}_frequencies"]
        amplitudes = data[f"{method}_amplitude_spectrum"]
        spectrum_rows.extend({
            "sample_id": sample_id,
            "method": method,
            "frequency_hz": float(f),
            "amplitude": float(a),
            "unit": unit,
            "reported_frequency_hz": _scalar(data, f"{method}_reported_frequency_hz"),
        } for f, a in zip(frequencies, amplitudes))
    pd.DataFrame(time_rows).to_csv(results_dir / "best_sample_time_data.csv", index=False)
    pd.DataFrame(spectrum_rows).to_csv(results_dir / "best_sample_spectrum_data.csv", index=False)

    duration_s = float(config["analysis_duration_s"])
    event_limit = 1.08 * max(
        float(np.max(np.abs(data[f"{method}_displacement"])))
        for method in ("GPE", "ECT", "3DFIT")
    )
    ldv_limit = 1.08 * float(np.max(np.abs(data["LDV_displacement"])))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    for label, axis, method in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat, methods):
        times = data[f"{method}_times"]
        displacement = data[f"{method}_displacement"]
        frequency = _scalar(data, f"{method}_reported_frequency_hz")
        decay = _scalar(data, f"{method}_decay_per_s")
        axis.plot(times, displacement, color=COLORS[method], linewidth=0.85)
        axis.set_xlim(0.0, duration_s)
        axis.set_ylim((-ldv_limit, ldv_limit) if method == "LDV" else (-event_limit, event_limit))
        axis.set_xlabel("Time after post-impact start (s)")
        axis.set_ylabel("Displacement (mm)" if method == "LDV" else "Displacement (px)")
        axis.set_title(f"{method}: f={frequency:.3f} Hz, lambda={decay:.3f} s$^{{-1}}$")
        axis.text(0.01, 0.98, label, transform=axis.transAxes, va="top", fontweight="bold")
        axis.grid(alpha=0.25)
    fig.suptitle(f"Best 3DFIT-to-LDV record: {sample_id}", fontsize=12)
    time_pdf = figures_dir / "Fig_exp04_best_sample_time.pdf"
    time_png = figures_dir / "Fig_exp04_best_sample_time.png"
    fig.savefig(time_pdf, bbox_inches="tight")
    fig.savefig(time_png, dpi=240, bbox_inches="tight")
    plt.close(fig)

    ldv_frequency = _scalar(data, "LDV_reported_frequency_hz")
    configured_display = tuple(map(float, config["spectrum_display_band_hz"]))
    display_upper = min(
        float(config["frequency_search_band_hz"][1]),
        max(configured_display[1], 2.5 * ldv_frequency),
    )
    display_lower = max(0.0, configured_display[0])
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    for label, axis, method in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat, methods):
        frequencies = data[f"{method}_frequencies"]
        amplitudes = data[f"{method}_amplitude_spectrum"]
        visible = (frequencies >= display_lower) & (frequencies <= display_upper)
        reported = _scalar(data, f"{method}_reported_frequency_hz")
        marker_amplitude = float(np.interp(reported, frequencies, amplitudes))
        axis.plot(frequencies[visible], amplitudes[visible], color=COLORS[method], linewidth=1.0)
        axis.scatter([reported], [marker_amplitude], color="red", s=26, zorder=3)
        axis.set_xlim(display_lower, display_upper)
        axis.set_ylim(bottom=0.0)
        axis.set_xlabel("Frequency (Hz)")
        axis.set_ylabel("Amplitude (mm)" if method == "LDV" else "Amplitude (px)")
        axis.set_title(f"{method}: reported frequency={reported:.3f} Hz")
        axis.text(0.01, 0.98, label, transform=axis.transAxes, va="top", fontweight="bold")
        axis.grid(alpha=0.25)
    fig.suptitle(f"Best 3DFIT-to-LDV record: {sample_id}", fontsize=12)
    spectrum_pdf = figures_dir / "Fig_exp04_best_sample_spectrum.pdf"
    spectrum_png = figures_dir / "Fig_exp04_best_sample_spectrum.png"
    fig.savefig(spectrum_pdf, bbox_inches="tight")
    fig.savefig(spectrum_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return [time_pdf, spectrum_pdf]
