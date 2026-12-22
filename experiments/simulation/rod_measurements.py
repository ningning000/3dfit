"""Rod-specific readouts for the six estimators."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import run_accuracy as rod_core

def rod_check_events(trace, record, method):
    if trace['input_sha256'] != record['input_sha256']:
        raise AssertionError(f'{method}: inconsistent event input')


def rod_track_readout(trace, record, method):
    # GPE、ECT 和常规 ETVM 从各自的轨迹读取振幅。
    rod_check_events(trace, record, method)
    frozen = rod_core.frozen
    frequency = float(trace['frequency_hz'])
    result = dict(frequency_hz=frequency, amplitude_px=np.nan,
                  valid_window_ratio=trace.get('valid_window_ratio'))
    times, displacement, _ = frozen.F.antialias_resample(
        trace['times'], trace['displacement'], frozen.METHOD.evaluation_dt_s)
    knots = trace.get('valid_window_times', trace.get('knot_time', times))
    query = frozen.QUERY
    if query[0] < max(times[0], knots[0]) - 1e-12 or query[-1] > min(times[-1], knots[-1]) + 1e-12:
        result['amplitude_failure'] = '0.01–0.09 s FFT interval lies outside trajectory support'
        return result
    amplitude = frozen.fft_amplitude(np.interp(query, times, displacement), frequency)
    return dict(result, amplitude_px=amplitude['amplitude_px'])

def rod_gpe(events, record, _trackers):
    # 事件帧经 Gabor 滤波，以首个有效帧为相位参考，展开相位并恢复位移。
    frozen = rod_core.frozen
    config = replace(frozen.METHOD, frame_dt_s=record['frame_dt_s'])
    trace = frozen.F.run_gpe_first_refined(
        events, record['duration_s'], rod_core.ROI, config, 0,
    )
    return rod_track_readout(trace, record, 'GPE')

def rod_ect(events, record, _trackers):
    # 计算各窗口的事件质心并恢复位移轨迹。
    frozen = rod_core.frozen
    config = replace(frozen.METHOD, frame_dt_s=record['frame_dt_s'])
    trace = frozen.F.run_ect_frames_refined(
        events, record['duration_s'], rod_core.ROI, config, 0,
    )
    return rod_track_readout(trace, record, 'ECT')

def rod_etvm(events, record, _trackers):
    # 覆盖区间内分块聚类，聚类中心构成轨迹采样点。
    frozen = rod_core.frozen
    trace = frozen.F.run_etvm_block_rect(
        events, record['duration_s'], rod_core.ROI, frozen.METHOD, 0,
        block_config=frozen.BLOCK,
    )
    if record.get('experiment') == 'frequency':
        # 仅实验 1 的扫频图：在原始 ETVM 位移轨迹上使用与 GPE、ECT 相同的连续谱峰精化。
        spectrum = frozen.F.spectral_readout_continuous(
            trace['times'], trace['displacement'], frozen.METHOD.frequency_band_hz,
        )
        trace.update(frequency_hz=spectrum['frequency_hz'], spectrum=spectrum,
                     readout=spectrum['refinement'])
    return rod_track_readout(trace, record, 'ETVM')


def rod_etvm_density(events, duration, roi, topology, *, amplitude_reader=None):
    # 密度实验统一使用最小簇大小 2，轨迹边界采用已有的实测事件节点规则。
    model = topology.FROZEN.F
    prepare_events = model.prepare_events

    def keep_both(event_array, duration_s, roi, reference_us=0, polarity=1):
        return prepare_events(event_array, duration_s, roi, reference_us, polarity=None)

    with patch.object(model, 'prepare_events', keep_both):
        nodes, coverage = topology.capture_cluster_nodes(
            events, duration, roi, 0, topology.FIXED_CLUSTER_SIZE,
        )
    event_nodes = topology.single_event_nodes(events, 0)
    if len(nodes):
        times = event_nodes[:, 0]
        event_nodes = event_nodes[(times < nodes[:, 0].min()) | (times > nodes[:, 0].max())]
    trajectory_nodes = np.concatenate((nodes, event_nodes))
    result = topology.read_nodes(trajectory_nodes)
    frequency = result['frequency']
    amplitude = (result['amplitude']['amplitude_px'] if amplitude_reader is None
                 else amplitude_reader(trajectory_nodes, frequency))
    return dict(frequency_hz=frequency, amplitude_px=amplitude,
                etvm_cluster_nodes=len(nodes), etvm_supplemental_nodes=len(event_nodes),
                etvm_coverage=coverage)

def rod_vibes(events, record, trackers):
    # 跟踪候选边缘，检查轨迹一致性，再用原有的剖面回退与频率、振幅读出。
    result, _, _ = rod_core.estimate_vibes(
        events, record, trackers, check_quality=True, edge_consensus=True, profile_recovery=True,
    )
    return result


def rod_vibes_density(events, record, roi, profile, track_profile, estimate_trajectory):
    # 所有密度共享一个居中的 71 px 剖面和固定的 0.5 ms 事件包。
    xmin, xmax, ymin, ymax = roi
    width = profile['width_px']
    packet_s = profile['packet_s']
    minimum = profile['min_events']
    left = xmin + (xmax - xmin - width) // 2
    local = events[(events['x'] >= left) & (events['x'] < left + width)]
    if len(local) < 8:
        raise ValueError('Too few events in the fixed VibES profile ROI')
    times = (local['t'].astype(float) - record['reference_us']) * 1e-6
    patch_roi = (left, left + width, ymin, ymax)
    track = track_profile(times, local['y'].astype(int), patch_roi, packet_s, minimum)
    result = estimate_trajectory(track, record['duration_s'], check_quality=True)
    if packet_s * result['frequency_hz'] > 1/3:
        raise ValueError('VibES frequency exceeds the fixed profile sampling limit')
    return dict(result, tracking_path='fixed_sparse_event_profile', profile_width_px=width,
                profile_packet_s=packet_s, profile_min_events=minimum, profile_event_count=len(local))

def rod_ec_line_shm(events, record, _trackers):
    # 从事件时间表面恢复边缘位置，用矩阵束法读出振动频率。
    times = events['t'].astype(float) * 1e-6
    return rod_core.ec_line_shm(events, times, record, output_dir=None)

def rod_3dfit(events, record, _trackers):
    # 对原始事件坐标与时间戳拟合曲面，使用模型的原生频率和 A0。
    frozen = rod_core.frozen
    trace = frozen.F.run_3dfit_consensus(
        events, record['duration_s'], rod_core.ROI, frozen.METHOD, 0,
        search=frozen.SEARCH, period_config=frozen.PERIOD,
    )
    rod_check_events(trace, record, '3DFIT')
    return dict(frequency_hz=float(trace['frequency_hz']),
                amplitude_px=float(trace['native_amplitude_A0_px']))
