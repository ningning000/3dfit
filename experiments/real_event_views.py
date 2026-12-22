"""Create standalone raw time-position event plots and a 200 Hz example.

Each subfigure shows the raw event cloud from a narrow strip on a vibrating
edge.  No temporal binning, centroid calculation, smoothing, or sinusoidal
fitting is applied.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_PLUGIN_PATH", "/usr/local/lib/hdf5/plugin")
os.environ.setdefault("MPLBACKEND", "Agg")

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


OUTPUT_DIR: Path

LOUDSPEAKER_ROI = (220, 300, 320, 360)
LOUDSPEAKER_DURATION_S = 0.020
LOUDSPEAKER_IMAGE_DURATION_S = 0.005
# A narrow strip through the strongest positive-polarity vibrating edge inside
# the displayed loudspeaker ROI.  The center is fixed for reproducibility.
LOUDSPEAKER_EDGE_X = 282.0
LOUDSPEAKER_EDGE_HALF_WIDTH = 1.5

LOUDSPEAKER_200HZ_ROI = (860, 879, 340, 380)
LOUDSPEAKER_200HZ_EDGE_X = 869.0  # Center of the amplitude reference strip.

XJTU_ROI = (600, 680, 20, 100)
XJTU_DURATION_S = 1.500
XJTU_IMAGE_DURATION_S = 0.010
XJTU_POST_IMPACT_DELAY_S = 0.050

HEIGHT, WIDTH = 720, 1280
ON_COLOR = np.array([0.10, 0.42, 0.78])
OFF_COLOR = np.array([0.92, 0.34, 0.13])
CYAN = "#00b7e5"


def load_loudspeaker_events(path: Path, duration_s: float) -> tuple[np.ndarray, int]:
    chunks: list[np.ndarray] = []
    with h5py.File(path, "r") as handle:
        dataset = handle["CD/events"]
        reference_us = int(dataset[0]["t"])
        end_us = reference_us + int(round(duration_s * 1e6))
        for start in range(0, len(dataset), 1_000_000):
            chunk = dataset[start : start + 1_000_000]
            keep = chunk["t"] < end_us
            if not np.any(keep):
                break
            chunks.append(chunk[keep])
            if not np.all(keep):
                break
    if not chunks:
        raise RuntimeError("The 300 Hz record contains no events in the interval")
    return np.concatenate(chunks), reference_us


def load_xjtu_events() -> tuple[np.ndarray, float]:
    sys.path.insert(0, str(XJTU_ROOT / "Code"))
    from utils.io.psee_loader import PSEELoader

    video = PSEELoader(str(XJTU_PATH))
    events = video.load_n_events(video.event_count())
    events.sort(order="t")
    time_s = events["t"].astype(np.float64) * 1e-6

    bin_s = 0.005
    edges = np.arange(0.0, float(time_s[-1]) + bin_s, bin_s)
    counts, _ = np.histogram(time_s, bins=edges)
    centers = edges[:-1] + 0.5 * bin_s
    baseline = counts[centers < min(2.0, 0.4 * float(time_s[-1]))]
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    candidates = np.flatnonzero(counts > median + 20.0 * max(mad, 1.0))
    if len(candidates) == 0:
        raise RuntimeError("No impact was detected in Off_set1_trail3")
    impact_s = float(edges[candidates[0]])
    return events, impact_s + XJTU_POST_IMPACT_DELAY_S


def event_rgb(events: np.ndarray) -> np.ndarray:
    on = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    off = np.zeros_like(on)
    positive = events["p"] == 1
    np.add.at(on, (events["y"][positive], events["x"][positive]), 1)
    np.add.at(off, (events["y"][~positive], events["x"][~positive]), 1)

    def normalize(density: np.ndarray) -> np.ndarray:
        transformed = np.log1p(density.astype(np.float64))
        nonzero = transformed[transformed > 0.0]
        scale = float(np.percentile(nonzero, 99.5)) if len(nonzero) else 1.0
        return np.clip(transformed / max(scale, 1e-12), 0.0, 1.0)

    on_n, off_n = normalize(on), normalize(off)
    weight = on_n + off_n
    mixed = on_n[..., None] * ON_COLOR + off_n[..., None] * OFF_COLOR
    mixed /= np.maximum(weight[..., None], 1e-12)
    alpha = np.clip(0.92 * weight, 0.0, 0.96)
    return alpha[..., None] * mixed


def local_event_cloud(
    events: np.ndarray,
    reference_s: float,
    duration_s: float,
    roi: tuple[int, int, int, int],
    strip_axis: str,
    strip_center: float,
    strip_half_width: float,
    motion_coordinate: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_s = events["t"].astype(np.float64) * 1e-6
    xmin, xmax, ymin, ymax = roi
    mask = (
        (time_s >= reference_s)
        & (time_s < reference_s + duration_s)
        & (events["x"] >= xmin)
        & (events["x"] < xmax)
        & (events["y"] >= ymin)
        & (events["y"] < ymax)
    )
    strip = events[strip_axis].astype(np.float64)
    mask &= np.abs(strip - strip_center) < strip_half_width
    selected = events[mask]
    selected_t = time_s[mask] - reference_s
    coordinate = selected[motion_coordinate].astype(np.float64)
    if len(selected) == 0:
        raise RuntimeError("The selected local strip contains no events")
    relative_position = coordinate - float(np.median(coordinate))
    return selected_t, relative_position, selected["p"].astype(np.int8)


def make_panel(
    rgb: np.ndarray,
    roi: tuple[int, int, int, int],
    times: np.ndarray,
    positions: np.ndarray,
    polarities: np.ndarray,
    output_stem: str,
    polarity_mode: str = "both",
) -> None:
    fig = plt.figure(figsize=(5.0, 3.0), facecolor="black")
    grid = fig.add_gridspec(
        1, 2, width_ratios=(1.42, 1.0), left=0.01, right=0.98,
        bottom=0.18, top=0.96, wspace=0.19,
    )
    event_ax = fig.add_subplot(grid[0, 0])
    curve_ax = fig.add_subplot(grid[0, 1])
    event_ax.set_facecolor("black")
    curve_ax.set_facecolor("black")

    event_ax.imshow(rgb, origin="upper", interpolation="nearest")
    event_ax.set_xlim(0, WIDTH)
    event_ax.set_ylim(HEIGHT, 0)
    event_ax.set_axis_off()
    xmin, xmax, ymin, ymax = roi
    event_ax.add_patch(
        Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            fill=False, edgecolor=CYAN, linewidth=2.0,
        )
    )
    event_ax.text(
        xmax + 18, ymax + 28, "ROI", color=CYAN,
        fontsize=11, fontweight="bold", ha="left", va="center",
    )

    # Directly display every selected asynchronous event.  Rasterization keeps
    # the PDF compact without altering the plotted event coordinates.
    positive = polarities == 1
    if polarity_mode == "positive":
        plot_times = times[positive]
        plot_positions = positions[positive]
        curve_ax.scatter(
            plot_times, plot_positions, s=0.45,
            color=ON_COLOR, alpha=0.30, linewidths=0, rasterized=True,
        )
    elif polarity_mode == "both":
        plot_times = times
        plot_positions = positions
        curve_ax.scatter(
            times[~positive], positions[~positive], s=0.35,
            color=OFF_COLOR, alpha=0.24, linewidths=0, rasterized=True,
        )
        curve_ax.scatter(
            times[positive], positions[positive], s=0.35,
            color=ON_COLOR, alpha=0.24, linewidths=0, rasterized=True,
        )
    else:
        raise ValueError(f"Unsupported polarity mode: {polarity_mode}")
    curve_ax.set_xlim(float(times[0]), float(times[-1]))
    span = max(float(np.percentile(np.abs(plot_positions), 99.8)), 1.0)
    curve_ax.set_ylim(-1.08 * span, 1.08 * span)
    curve_ax.set_xlabel("Time (s)", color="white", fontsize=8, labelpad=2)
    curve_ax.set_ylabel("Relative position (pixel)", color="white", fontsize=8, labelpad=2)
    curve_ax.tick_params(colors="white", labelsize=7, width=0.7, length=2.5)
    for spine in curve_ax.spines.values():
        spine.set_color("0.7")
        spine.set_linewidth(0.7)
    curve_ax.grid(color="white", alpha=0.12, linewidth=0.5)

    for suffix in ("png", "pdf"):
        destination = OUTPUT_DIR / f"{output_stem}.{suffix}"
        fig.savefig(
            destination, dpi=400 if suffix == "png" else None,
            facecolor="black", bbox_inches="tight", pad_inches=0.01,
        )
    plt.close(fig)


def make_local_plot(
    times: np.ndarray,
    positions: np.ndarray,
    polarities: np.ndarray,
    output_stem: str,
    duration_s: float,
    y_limits: tuple[float, float],
    polarity_mode: str,
    x_ticks: np.ndarray,
    y_ticks: np.ndarray,
    positive_color: str = "#e53935",
    positive_alpha: float = 0.30,
    marker_size: float = 0.38,
    *,
    white_background: bool = False,
    x_tick_labels: tuple[str, ...] | None = None,
    x_tick_pad: float | None = None,
) -> None:
    """Plot one standalone raw time-position event cloud."""
    positive = polarities == 1
    background = "white" if white_background else "black"
    foreground = "black" if white_background else "white"
    label_size, tick_size = (17, 15) if white_background else (10, 9)
    fig, ax = plt.subplots(figsize=(5.0, 3.0), facecolor=background)
    ax.set_facecolor(background)
    if polarity_mode == "positive":
        ax.scatter(
            times[positive], positions[positive], s=marker_size, color=positive_color,
            alpha=positive_alpha, linewidths=0, rasterized=True,
        )
    elif polarity_mode == "both":
        ax.scatter(
            times[~positive], positions[~positive], s=0.38,
            color=OFF_COLOR, alpha=0.30, linewidths=0, rasterized=True,
        )
        ax.scatter(
            times[positive], positions[positive], s=0.38,
            color=ON_COLOR, alpha=0.30, linewidths=0, rasterized=True,
        )
    else:
        raise ValueError(f"Unsupported polarity mode: {polarity_mode}")
    ax.set_xlim(0.0, duration_s)
    ax.set_ylim(*y_limits)
    ax.set_xticks(x_ticks, labels=x_tick_labels)
    ax.set_yticks(y_ticks)
    ax.set_xlabel("Time (s)", color=foreground, fontsize=label_size, labelpad=3)
    ax.set_ylabel("Displacement (px)", color=foreground, fontsize=label_size, labelpad=3)
    ax.tick_params(colors=foreground, labelsize=tick_size, width=0.8, length=3.0)
    if x_tick_pad is not None:
        ax.tick_params(axis="x", pad=x_tick_pad)
    for spine in ax.spines.values():
        spine.set_color("black" if white_background else "0.75")
        spine.set_linewidth(0.8)
    ax.grid(color=foreground, alpha=0.14, linewidth=0.55)
    if white_background:
        bottom = 0.25 if x_tick_pad is not None else 0.23
        fig.subplots_adjust(left=0.20, right=0.94, bottom=bottom, top=0.95)
    else:
        fig.subplots_adjust(left=0.17, right=0.985, bottom=0.20, top=0.97)

    for suffix in ("png", "pdf"):
        destination = OUTPUT_DIR / f"{output_stem}.{suffix}"
        fig.savefig(
            destination, dpi=400 if suffix == "png" else None,
            facecolor=background, bbox_inches=None, transparent=False,
        )
    plt.close(fig)


def render(data: Path, output: Path) -> None:
    global XJTU_ROOT, XJTU_PATH, OUTPUT_DIR
    OUTPUT_DIR = output
    XJTU_ROOT = data / "XJTU-DV-Beam"
    XJTU_PATH = XJTU_ROOT / "DV/Off_set1_trail3.dat"
    LOUDSPEAKER_PATH = data / "11-7/11-7-300hz.hdf5"
    LOUDSPEAKER_200HZ_PATH = data / "11-7/11-7-200hz.hdf5"
    loudspeaker, reference_us = load_loudspeaker_events(
        LOUDSPEAKER_PATH, LOUDSPEAKER_DURATION_S
    )
    loudspeaker_times, loudspeaker_positions, loudspeaker_polarities = local_event_cloud(
        loudspeaker,
        reference_us * 1e-6,
        LOUDSPEAKER_DURATION_S,
        LOUDSPEAKER_ROI,
        strip_axis="x",
        strip_center=LOUDSPEAKER_EDGE_X,
        strip_half_width=LOUDSPEAKER_EDGE_HALF_WIDTH,
        motion_coordinate="y",
    )
    make_local_plot(
        loudspeaker_times, loudspeaker_positions, loudspeaker_polarities, "fig2c_loudspeaker",
        duration_s=LOUDSPEAKER_DURATION_S,
        y_limits=(-15.0, 15.0),
        polarity_mode="positive",
        positive_color="#ed2424",
        positive_alpha=1.0,
        marker_size=0.52,
        x_ticks=np.linspace(0.0, LOUDSPEAKER_DURATION_S, 3),
        x_tick_labels=("0.00", "0.01", "0.02"),
        x_tick_pad=13.0,
        y_ticks=np.arange(-15.0, 15.1, 5.0),
        white_background=True,
    )

    xjtu, xjtu_start_s = load_xjtu_events()
    xjtu_times, xjtu_positions, xjtu_polarities = local_event_cloud(
        xjtu,
        xjtu_start_s,
        XJTU_DURATION_S,
        XJTU_ROI,
        strip_axis="y",
        strip_center=32.0,
        strip_half_width=3.0,
        motion_coordinate="x",
    )
    make_local_plot(
        xjtu_times, xjtu_positions, xjtu_polarities, "fig2c_beam",
        duration_s=XJTU_DURATION_S,
        y_limits=(-40.0, 40.0),
        polarity_mode="positive",
        positive_color="#ed2424",
        positive_alpha=1.0,
        marker_size=0.52,
        x_ticks=np.linspace(0.0, XJTU_DURATION_S, 6),
        y_ticks=np.arange(-40.0, 40.1, 20.0),
        white_background=True,
    )

    loudspeaker_200hz, reference_200hz_us = load_loudspeaker_events(
        LOUDSPEAKER_200HZ_PATH, LOUDSPEAKER_DURATION_S
    )
    times_200hz, positions_200hz, polarities_200hz = local_event_cloud(
        loudspeaker_200hz,
        reference_200hz_us * 1e-6,
        LOUDSPEAKER_DURATION_S,
        LOUDSPEAKER_200HZ_ROI,
        strip_axis="x",
        strip_center=LOUDSPEAKER_200HZ_EDGE_X,
        strip_half_width=LOUDSPEAKER_EDGE_HALF_WIDTH,
        motion_coordinate="y",
    )
    make_local_plot(
        times_200hz, positions_200hz, polarities_200hz, "loudspeaker_200hz_0_0p02s",
        duration_s=LOUDSPEAKER_DURATION_S,
        y_limits=(-15.0, 15.0),
        polarity_mode="positive",
        positive_color="#ed2424",
        positive_alpha=1.0,
        marker_size=0.52,
        x_ticks=np.linspace(0.0, LOUDSPEAKER_DURATION_S, 5),
        y_ticks=np.arange(-15.0, 15.1, 5.0),
        white_background=True,
    )

    print(f"Loudspeaker local event cloud: {len(loudspeaker_times):,} raw events")
    print(f"XJTU local event cloud: {len(xjtu_times):,} raw events")
    print(f"200 Hz loudspeaker: {np.count_nonzero(polarities_200hz == 1):,} plotted positive events")
    print(f"Saved Fig. 2(c) traces and the 200 Hz plot to {OUTPUT_DIR}")
