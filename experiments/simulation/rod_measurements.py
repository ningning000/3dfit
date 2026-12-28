"""Rod-specific readouts for the six estimators."""
from dataclasses import replace
from etvm import etvm_trajectory
import numpy as np
import run_accuracy as rod_core

def rod_check_events(trace, record, method):
    if trace['input_sha256'] != record['input_sha256']:
        raise AssertionError(f'{method}: inconsistent event input')


def amplitude_samples(trace):
    """Resample the central 0.01–0.09 s interval for the original FFT amplitude estimate."""
    frozen = rod_core.frozen
    times, displacement, _ = frozen.F.antialias_resample(
        trace['times'], trace['displacement'], frozen.METHOD.evaluation_dt_s)
    knots = trace.get('valid_window_times', trace.get('knot_time', times))
    query = frozen.QUERY
    if query[0] < max(times[0], knots[0]) - 1e-12 or query[-1] > min(times[-1], knots[-1]) + 1e-12:
        return None
    return np.interp(query, times, displacement)


def rod_track_readout(trace, record, method):
    # GPE、ECT 和常规 ETVM 从各自的轨迹读取振幅。
    rod_check_events(trace, record, method)
    frozen = rod_core.frozen
    frequency = float(trace['frequency_hz'])
    result = dict(frequency_hz=frequency, amplitude_px=np.nan,
                  valid_window_ratio=trace.get('valid_window_ratio'))
    query = frozen.QUERY
    curve = amplitude_samples(trace)
    if curve is None:
        result['amplitude_failure'] = '0.01–0.09 s FFT interval lies outside trajectory support'
        return result
    amplitude = (frozen.F.rectangular_amplitude(query, curve, frozen.METHOD.frequency_band_hz)
                 if method == 'ETVM' else frozen.fft_amplitude(curve, frequency))
    return dict(result, amplitude_px=amplitude['amplitude_px'])


def displacement_trace(method, events, record):
    """Reconstruct once so each spectral and fitted pair uses identical samples."""
    frozen = rod_core.frozen
    if method == 'ETVM':
        config = frozen.METHOD if record['experiment'] in ('frequency', 'amplitude') else None
        return etvm_trajectory(events, record['duration_s'], rod_core.ROI, 0, config=config)
    config = replace(frozen.METHOD, frame_dt_s=record['frame_dt_s'],
                     gpe_min_events=record.get('gpe_min_events', frozen.METHOD.gpe_min_events),
                     ect_min_events=record.get('ect_min_events', frozen.METHOD.ect_min_events))
    function = {'GPE': frozen.F.run_gpe_first, 'ECT': frozen.F.run_ect_frames_refined}[method]
    return function(events, record['duration_s'], rod_core.ROI, config, 0)


def rod_gpe(events, record, _trackers):
    return rod_track_readout(displacement_trace('GPE', events, record), record, 'GPE')


def rod_ect(events, record, _trackers):
    return rod_track_readout(displacement_trace('ECT', events, record), record, 'ECT')


def rod_etvm(events, record, _trackers):
    trace = displacement_trace('ETVM', events, record)
    result = rod_track_readout(trace, record, 'ETVM')
    result.update(etvm_cluster_nodes=trace['etvm_retained_clusters'],
                  etvm_supplemental_nodes=trace['etvm_boundary_nodes'],
                  etvm_coverage=trace['cluster_event_coverage'])
    return result


def rod_vibes(events, record, trackers):
    # 跟踪候选边缘，检查轨迹一致性，再用原有的剖面回退与频率、振幅读出。
    result, _, _ = rod_core.estimate_vibes(
        events, record, trackers, check_quality=True, edge_consensus=True, profile_recovery=True,
    )
    return result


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
