# 新仿真：刚性杆上下振动，灰度帧的固定亮度等级触发事件
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class RodSimulationConfig:
    frequency_hz: float = 100.0
    amplitude_px: float = 5.0
    duration_s: float = 0.10
    phase_rad: float = 0.0
    decay_per_s: float = 0.0
    width: int = 128
    height: int = 96
    center_y_px: float = 48.0
    rod_length_px: float = 104.0
    rod_thickness_px: float = 16.0
    background_intensity: float = 20.0
    rod_intensity: float = 200.0
    edge_blur_px: float = 0.8
    threshold_fraction: float = 0.25  # 相邻亮度等级间隔占全段最大对数亮度的比例
    maximum_step_s: float = 5e-6
    maximum_motion_per_step_px: float = 0.05
    timestamp_resolution_us: int = 1


def rod_displacement_truth(times_s, config):
    times_s = np.asarray(times_s, dtype=float)
    return (config.amplitude_px * np.exp(-config.decay_per_s * times_s)
            * np.sin(2 * np.pi * config.frequency_hz * times_s + config.phase_rad))


def rod_axis_profile(offsets, length_px, blur_px):
    """有限宽度的亮带，两侧使用平滑的明暗过渡。"""
    half_length = length_px / 2
    return expit((offsets + half_length) / blur_px) - expit((offsets - half_length) / blur_px)


def generate_rod_events(config, *, batch_steps=128):
    """渲染刚性杆的灰度帧，按照全局亮度等级检测逐像素跨越。"""
    positive = (config.frequency_hz, config.amplitude_px, config.duration_s,
                config.rod_length_px, config.rod_thickness_px, config.edge_blur_px,
                config.maximum_step_s, config.maximum_motion_per_step_px)
    if not all(np.isfinite(value) and value > 0 for value in positive):
        raise ValueError('频率、振幅、时长、杆尺寸、边缘过渡尺度和步长必须是有限正数')
    if not np.isfinite(config.phase_rad) or not np.isfinite(config.decay_per_s) or config.decay_per_s < 0:
        raise ValueError('初相位必须有限，衰减系数必须是有限非负数')
    if not 0 <= config.background_intensity < config.rod_intensity < np.inf:
        raise ValueError('灰度必须满足 0 ≤ 背景亮度 < 杆亮度')
    if not 0 < config.threshold_fraction < 1 or config.timestamp_resolution_us < 1 or batch_steps < 1:
        raise ValueError('亮度等级比例必须位于 (0, 1)，时间分辨率和批大小必须为正')
    if (config.rod_length_px >= config.width - 1
            or config.rod_thickness_px / 2 + config.amplitude_px >= min(
                config.center_y_px, config.height - 1 - config.center_y_px)):
        raise ValueError('请增大画布或缩小杆尺寸和振幅，使整根杆始终在画面内')

    speed_bound = config.amplitude_px * (2 * np.pi * config.frequency_hz + config.decay_per_s)
    max_step = min(config.maximum_step_s, config.maximum_motion_per_step_px / speed_bound)
    steps = int(np.ceil(config.duration_s / max_step))
    frame_times_s = np.linspace(0.0, config.duration_s, steps + 1)
    frame_dt_s = config.duration_s / steps
    columns = np.arange(config.width) - (config.width - 1) / 2
    rows = np.arange(config.height, dtype=float)
    x_profile = rod_axis_profile(columns, config.rod_length_px, config.edge_blur_px)
    centers = config.center_y_px + rod_displacement_truth(frame_times_s, config)
    y_profiles = rod_axis_profile(rows[None, :] - centers[:, None],
                                  config.rod_thickness_px, config.edge_blur_px)
    brightness_span = config.rod_intensity - config.background_intensity

    def render(row_profiles):
        # 同一个位移作用于杆的整个截面，亮度为纵向与横向轮廓的乘积。
        return config.background_intensity + (row_profiles[..., None] * x_profile) * brightness_span

    # 轮廓可分离，两个方向的最大值相乘等于所有灰度帧中的最大遮罩值。
    peak = float(render(np.array([y_profiles.max()])).max())
    log_peak = np.log1p(peak)
    levels = np.arange(0.0, 1.0, config.threshold_fraction) * log_peak
    levels = levels[levels > np.log1p(config.background_intensity)]
    event_dtype = np.dtype([('x', '<i4'), ('y', '<i4'), ('t', '<i8'), ('p', 'i1')])
    blocks = []
    for start in range(0, steps, batch_steps):
        stop = min(start + batch_steps, steps)
        # 每批多渲染一帧，覆盖批边界两侧的相邻帧对。
        log_frames = np.log1p(render(y_profiles[start:stop + 1]))
        previous, current = log_frames[:-1], log_frames[1:]
        for level in levels:
            # 接纳抵达阈值的帧对，避免相邻两对在端点上重复计数。
            up = (previous < level) & (level <= current)
            down = (current <= level) & (level < previous)
            pair, y, x = np.nonzero(up | down)
            if not len(pair):
                continue
            a, b = previous[pair, y, x], current[pair, y, x]
            left = frame_times_s[start + pair]
            right = frame_times_s[start + pair + 1]
            crossing_s = left + (level - a) / (b - a) * (right - left)
            resolution = config.timestamp_resolution_us
            t_us = np.rint(crossing_s * (1e6 / resolution)).astype(np.int64) * resolution
            keep = (t_us >= 0) & (t_us < config.duration_s * 1e6)
            block = np.empty(np.count_nonzero(keep), dtype=event_dtype)
            block['x'], block['y'], block['t'] = x[keep], y[keep], t_us[keep]
            block['p'] = np.where(up[pair[keep], y[keep], x[keep]], 1, -1)
            blocks.append(block)

    events = np.concatenate(blocks) if blocks else np.empty(0, dtype=event_dtype)
    events = events[np.argsort(events['t'], kind='stable')]
    truth_time_s = np.linspace(0.0, config.duration_s, 4001)
    preview_times = np.array([0.0, 0.25, 0.75]) * min(1 / config.frequency_hz, config.duration_s)
    preview_indices = np.rint(preview_times / frame_dt_s).astype(int)
    return dict(config=config, events=events, roi=(0, config.width, 0, config.height),
                reference_us=0, duration_s=config.duration_s, log_peak=log_peak,
                log_levels=levels, actual_generation_step_s=frame_dt_s,
                frame_count=len(frame_times_s), preview_frames=render(y_profiles[preview_indices]),
                preview_times_s=frame_times_s[preview_indices], truth_time_s=truth_time_s,
                truth_displacement_px=rod_displacement_truth(truth_time_s, config),
                input_sha256=hashlib.sha256(events.tobytes()).hexdigest())
