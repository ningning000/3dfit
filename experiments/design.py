"""Create the simulation illustration and inspect events from the quantitative generator."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from simulation.rod_generator import RodSimulationConfig, generate_rod_events


def draw_edge_schematic(axis, y_ticks, color):
    # 将三维坐标投影到同宽的二维画布。横向为 X，深度为 Z，竖直为 Y。
    origin = np.array([0.0, 0.255])
    projection = np.array([[0.64, -0.171], [0.36, 0.263], [0.0, 0.457]])
    axis.set(xlim=(0, 1), ylim=(0, 1))

    def project(coordinates):
        return (np.asarray(coordinates) @ projection + origin).T

    faces = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
        ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
    )
    for face, shade in zip(faces, ('#f8f9fa', '#eef1f3', '#f4f6f7')):
        axis.fill(*project(face), facecolor=shade, edgecolor='#a1a8ae', lw=1)

    for fraction in (0.25, 0.5, 0.75):
        grid_paths = (
            ((fraction, 0, 0), (fraction, 1, 0), (fraction, 1, 1)),
            ((0, fraction, 1), (0, fraction, 0), (1, fraction, 0)),
            ((0, 0, fraction), (0, 1, fraction), (1, 1, fraction)),
        )
        for vertices in grid_paths:
            axis.plot(*project(vertices), color='#d0d5da', lw=0.8)

    fractions = (0.0, 0.5, 1.0)
    for label, level in zip(y_ticks, fractions):
        _, y = project((0, 0, level))
        axis.plot((-0.014, 0), (y, y), color='#555b62', lw=0.85, clip_on=False)
        axis.text(-0.029, y, str(label), ha='right', va='center', fontsize=16)

    # 在画布坐标中计算轴线角度与外侧法向，使刻度和轴名随斜轴排列。
    axis_size_pt = axis.get_position().size * axis.figure.get_size_inches() * 72

    def label_floor_axis(start, end, name, tick_labels, label_fraction):
        direction = end - start
        direction_pt = direction * axis_size_pt
        outward = np.array([direction_pt[1], -direction_pt[0]]) / np.linalg.norm(direction_pt)
        angle = np.degrees(np.arctan2(direction_pt[1], direction_pt[0]))
        for label, fraction in zip(tick_labels, fractions):
            point = start + fraction * direction
            tick_end = point + 3.5 * outward / axis_size_pt
            axis.plot(*np.stack((point, tick_end)).T, color='#555b62',
                      lw=0.85, clip_on=False)
            if label:
                axis.annotate(label, xy=point, xytext=12 * outward,
                              textcoords='offset points', ha='center', va='center',
                              annotation_clip=False, fontsize=14)
        axis.annotate(name, xy=start + label_fraction * direction,
                      xytext=28 * outward, textcoords='offset points',
                      ha='center', va='center', rotation=angle,
                      annotation_clip=False, fontsize=17)

    corner = project((1, 0, 0))
    label_floor_axis(project((0, 0, 0)), corner, 'X(px)', ('190', '200', '210'), 0.50)
    label_floor_axis(corner, project((1, 1, 0)), 'Z(px)', ('', '200', '210'), 0.54)

    # 箭头沿 Y 轴从静止位置指向边缘的上下运动方向。
    center = project((0.5, 0.53, 0.5))
    for label, level, arrow_color in (('Up', 0.96, '#801785'), ('Down', 0.04, '#007d80')):
        tip = project((0.5, 0.53, level))
        axis.annotate('', xy=tip, xytext=center, zorder=3,
                      arrowprops={'arrowstyle': '-|>', 'color': arrow_color,
                                  'linewidth': 2.9, 'mutation_scale': 20,
                                  'shrinkA': 0, 'shrinkB': 0})
        axis.text(tip[0] + 0.040, tip[1], label, color=arrow_color,
                  ha='left', va='center', fontsize=17)

    axis.plot(*project(((0.09, 0.53, 0.5), (0.91, 0.53, 0.5))),
              color=color, lw=5, solid_capstyle='round', zorder=4)
    axis.text(-0.208, 0.53, 'Y(px)', ha='center', va='center', rotation=90, fontsize=17)
    axis.set_axis_off()


def fig2a_center_events(sigma=0.25, equilibrium_y=200.):
    """Fig. 2(a) 示意数据，仅计算杆上缘中心列。与正式实验的生成参数相互独立。"""
    from scipy.special import ndtr

    # 整根杆只抽取一次峰值灰度。默认参数供原 σ=0.25 px 实验复核。
    peak = np.random.default_rng(1129).normal(200., 10. / 3)
    times = np.linspace(0., 0.03, 6001)  # 相邻灰度帧间隔 5 μs
    edge = equilibrium_y + 5. * np.sin(2 * np.pi * 100. * times)
    rows = np.arange(176, 224)

    # 背景灰度为 0。对高斯模糊后的亮杆在每个像素宽度上积分。
    def primitive(d):
        u = d / sigma
        return d * ndtr(u) + sigma * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)

    def pixel_response(d):
        return primitive(d + 0.5) - primitive(d - 0.5)

    distance = rows[None, :] - edge[:, None]
    profile = pixel_response(distance) - pixel_response(distance - 48.)
    log_brightness = np.log1p(peak * np.clip(profile, 0., 1.))
    prev, curr = log_brightness[:-1], log_brightness[1:]

    # 对三个非零对数亮度等级，保留两种极性，插值得到触发时间。
    blocks = []
    for fraction in (0.25, 0.50, 0.75):
        level = fraction * np.log1p(peak)
        up = (prev <= level) & (level <= curr)
        down = (curr <= level) & (level <= prev)
        i, j = np.nonzero((up | down) & (prev != curr))
        ratio = (level - prev[i, j]) / (curr[i, j] - prev[i, j] + 1e-12)
        t_us = np.rint(1e6 * (times[i] + ratio * (times[i + 1] - times[i]))).astype(int)
        blocks.append(np.column_stack((t_us, rows[j], np.where(up[i, j], 1, -1))))
    events = np.concatenate(blocks)
    events = events[(events[:, 0] >= 0) & (events[:, 0] < 30000)]
    return events[events[:, 0].argsort(kind='stable')]


def plot_simulation_design(output_dir=None):
    from matplotlib.ticker import FormatStrFormatter

    t_us, y, _ = fig2a_center_events(sigma=1.0, equilibrium_y=201.).T
    color = '#2465a8'
    y_ticks = (195, 200, 205)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'savefig.bbox': None,
                         'pdf.fonttype': 42}):
        fig = plt.figure(figsize=(342 / 72, 370 / 72))
        left, width = 0.205, 0.735
        scene = fig.add_axes([left, 0.425, width, 0.565])
        draw_edge_schematic(scene, y_ticks, color)

        axis = fig.add_axes([left, 0.145, width, 0.232])
        axis.scatter(t_us * 1e-6, y, s=6, color=color, edgecolors='none',
                     linewidths=0, zorder=3)
        axis.set(xlim=(-0.00026, 0.03026), ylim=(193., 207.),
                 xticks=(0, 0.01, 0.02, 0.03), yticks=y_ticks)
        axis.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        axis.set_xlabel('Time(s)', fontsize=20, labelpad=4)
        axis.set_ylabel('Y(px)', fontsize=20, labelpad=4)
        axis.tick_params(labelsize=18)
        axis.grid(color='#dce0e4', linewidth=0.8, linestyle='-')
        axis.set_axisbelow(True)

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            for extension in ('pdf', 'png'):
                fig.savefig(output_dir / f'fig2_simulation_design.{extension}',
                            dpi=600, facecolor='white')
        plt.close(fig)


def plot_rod_simulation(sample):
    config = sample['config']
    events = sample['events']
    fig = plt.figure(figsize=(11.4, 6.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 6, height_ratios=(1, 1.12))
    for index, (frame, time_s) in enumerate(zip(sample['preview_frames'], sample['preview_times_s'])):
        ax = fig.add_subplot(grid[0, 2 * index:2 * index + 2])
        ax.imshow(frame, cmap='gray', vmin=config.background_intensity, vmax=config.rod_intensity,
                  interpolation='nearest')
        ax.set(title=f'Intensity frame at {time_s * 1000:.2f} ms', xlabel='X (px)')
        if index == 0:
            ax.set_ylabel('Y (px)')

    counts = np.zeros((config.height, config.width), dtype=np.int64)
    np.add.at(counts, (events['y'], events['x']), 1)
    spatial = fig.add_subplot(grid[1, :2])
    image = spatial.imshow(np.log1p(counts), cmap='magma', interpolation='nearest')
    spatial.set(title='Accumulated events', xlabel='X (px)', ylabel='Y (px)')
    fig.colorbar(image, ax=spatial, label='log(1 + count)', fraction=0.05)

    timeline = fig.add_subplot(grid[1, 2:])
    center_x = config.width // 2
    for polarity, color, label in ((1, '#d62f43', 'Positive'), (-1, '#2067b2', 'Negative')):
        selected = events[(events['x'] == center_x) & (events['p'] == polarity)]
        timeline.scatter(selected['t'] * 1e-6, selected['y'], s=7, linewidths=0,
                         color=color, alpha=0.85, label=label)
    center_y = config.center_y_px + sample['truth_displacement_px']
    half_thickness = config.rod_thickness_px / 2
    for edge_y, label in ((center_y - half_thickness, 'True rod edges'), (center_y + half_thickness, None)):
        timeline.plot(sample['truth_time_s'], edge_y, '--', color='0.3', lw=0.8, label=label)
    margin = half_thickness + config.amplitude_px + 4 * config.edge_blur_px
    timeline.set(title=f'Events at X = {center_x} px', xlabel='Time (s)', ylabel='Y (px)',
                 xlim=(0, config.duration_s), ylim=(config.center_y_px + margin, config.center_y_px - margin))
    timeline.grid(alpha=0.22)
    timeline.legend(loc='upper center', ncol=3, fontsize=8)
    fig.suptitle(f'Vibrating rod · {config.frequency_hz:g} Hz · {config.amplitude_px:g} px peak')
    return fig


def run(output, data=None):
    plot_simulation_design(output)
    sample = generate_rod_events(RodSimulationConfig(rod_thickness_px=48, threshold_fraction=.15))
    fig = plot_rod_simulation(sample)
    fig.savefig(output/'rod_preview.png', dpi=200)
    plt.close(fig)
    if data is not None:
        from real_event_views import render
        render(data, output)
