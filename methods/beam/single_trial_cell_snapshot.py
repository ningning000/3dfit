# XJTU-DV-Beam：同一锤击后时间段、同一ROI下的GPE/ECT/ETVM/3DFIT与LDV对比
from pathlib import Path
from dataclasses import asdict
from itertools import product
import hashlib
import importlib.util
import json
import pickle
import sys
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.signal import detrend, find_peaks


# XJTU_DATA_ROOT, XJTU_CODE_ROOT and XJTU_OUTPUT_ROOT are supplied by the worker.
for folder in ('signals', 'fallback', 'cache', 'figures'):
    (XJTU_OUTPUT_ROOT / folder).mkdir(parents=True, exist_ok=True)
XJTU_ROI = (600, 680, 20, 100)
XJTU_DT_S = 0.0005
XJTU_DURATION_S = 1.500
XJTU_POST_IMPACT_DELAY_S = 0.050
XJTU_SEARCH_BAND_HZ = (5.0, 1500.0)  # 预设，不读取LDV频率来设搜索带
XJTU_DECAY_BOUNDS = (0.0, 20.0)     # 保留梁自由衰减的参数范围
XJTU_METHODS = ('GPE', 'ECT', 'ETVM', '3DFIT')
XJTU_PIXEL_PER_MM = 0.5069626858438401
XJTU_SCALE_SENSITIVITY = (0.4915324927781037, 0.5245071670902522)
XJTU_COLORS = {'GPE': '#2166ac', 'ECT': '#ef8a0c', 'ETVM': '#238b45',
               '3DFIT': '#c51b2d', 'LDV': '#8E44AD'}
sys.path.insert(0, str(XJTU_DATA_ROOT / 'Code'))
from utils.io.psee_loader import PSEELoader

def xjtu_load_frozen(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

_xjtu_backend = plt.get_backend()
XJTU_CORE = xjtu_load_frozen('xjtu_current_core', XJTU_CODE_ROOT / 'methods_snapshot.py')
finufft = XJTU_CORE.finufft
XJTU_TOPO = xjtu_load_frozen('xjtu_current_topology', XJTU_CODE_ROOT / 'topology_snapshot.py')
XJTU_ETVM = xjtu_load_frozen('xjtu_current_etvm', XJTU_CODE_ROOT / 'etvm_adapter.py')
plt.switch_backend(_xjtu_backend)
cv2.setNumThreads(1)

def xjtu_quadratic_peak(frequencies, magnitude, index):
    frequency = float(frequencies[index])
    if 0 < index < len(magnitude) - 1:
        left, center, right = np.log(np.maximum(
            magnitude[index - 1:index + 2], 1e-15))
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-15:
            offset = float(np.clip(
                0.5 * (left - right) / denominator, -0.5, 0.5))
            frequency += offset * float(frequencies[1] - frequencies[0])
    return frequency

def xjtu_fft_metrics(times, displacement, search_band_hz):
    times = np.asarray(times, dtype=np.float64)
    signal = detrend(np.asarray(displacement, dtype=np.float64), type='linear')
    dt = float(np.median(np.diff(times)))
    window = np.hanning(len(signal))
    transform = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(len(signal), dt)
    magnitude = np.abs(transform)
    amplitude_spectrum = 2.0 * magnitude / max(float(np.sum(window)), 1e-15)
    amplitude_spectrum[0] = magnitude[0] / max(float(np.sum(window)), 1e-15)
    if len(signal) % 2 == 0:
        amplitude_spectrum[-1] *= 0.5
    valid = ((frequencies >= float(search_band_hz[0]))
             & (frequencies <= float(search_band_hz[1])))
    candidates = np.flatnonzero(valid)
    if len(candidates) == 0:
        raise RuntimeError(f'频谱搜索范围{search_band_hz}中没有频点')
    peak_index = int(candidates[np.argmax(magnitude[candidates])])
    return {
        'frequencies': frequencies,
        'magnitude': magnitude,
        'amplitude_spectrum': amplitude_spectrum,
        'peak_index': peak_index,
        'frequency_hz': xjtu_quadratic_peak(
            frequencies, magnitude, peak_index),
        'amplitude': float(amplitude_spectrum[peak_index]),
    }

def xjtu_dense_fft_spectrum(times, displacement, padding_factor=32):
    """Return a zero-padded FFT for visualization only.

    The fitted/reported frequency is not recomputed from this denser grid.
    """
    times = np.asarray(times, dtype=np.float64)
    signal = detrend(np.asarray(displacement, dtype=np.float64), type='linear')
    dt = float(np.median(np.diff(times)))
    window = np.hanning(len(signal))
    transform_length = int(padding_factor * len(signal))
    transform = np.fft.rfft(signal * window, n=transform_length)
    frequencies = np.fft.rfftfreq(transform_length, dt)
    return {
        'frequencies': frequencies,
        'magnitude': np.abs(transform),
    }

def xjtu_fit_damped_sinusoid(times, signal, search_band_hz,
                               initial_frequency_hz):
    """用统一的变投影模型估计 f 和指数衰减率 lambda。

    y(t)=exp(-lambda*t)*(a*sin(2*pi*f*t)+b*cos(2*pi*f*t))+c0+c1*t。
    对给定(f, lambda)，a、b和基线项由线性最小二乘求解；该模型
    可同时用于px位移和LDV位移，因为lambda不依赖信号单位。
    """
    times = np.asarray(times, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(signal)
    times, signal = times[finite], signal[finite]
    if len(times) < 20:
        raise RuntimeError('阻尼拟合的有效样本不足')
    elapsed = times - times[0]
    signal_scale = float(np.std(signal))
    if signal_scale <= 1e-15:
        raise RuntimeError('阻尼拟合信号方差过小')
    normalized = signal / signal_scale
    fmin, fmax = map(float, search_band_hz)

    def solve_linear(frequency_hz, decay_per_s):
        envelope = np.exp(-decay_per_s * elapsed)
        angle = 2.0 * np.pi * frequency_hz * elapsed
        design = np.column_stack((
            envelope * np.sin(angle), envelope * np.cos(angle),
            np.ones_like(elapsed), elapsed))
        coefficients, _, _, _ = np.linalg.lstsq(
            design, normalized, rcond=None)
        fitted = design @ coefficients
        residual = normalized - fitted
        return float(np.mean(residual**2)), coefficients, fitted

    def objective(parameters):
        return solve_linear(float(parameters[0]), float(parameters[1]))[0]

    frequency_seeds = np.unique(np.r_[
        np.clip(float(initial_frequency_hz), fmin, fmax),
        np.linspace(fmin, fmax, 5)])
    decay_seeds = (0.0, 0.250, 0.750, 1.500, 3.000, 6.000, 12.000)
    best = None
    for frequency_seed in frequency_seeds:
        for decay_seed in decay_seeds:
            optimization = minimize(
                objective, np.array([frequency_seed, decay_seed]),
                method='L-BFGS-B', bounds=((fmin, fmax), (0.0, 20.0)),
                options={'maxiter': 300, 'ftol': 1e-12})
            if np.all(np.isfinite(optimization.x)):
                score = objective(optimization.x)
                if best is None or score < best[0]:
                    best = (score, optimization.x.copy())
    if best is None:
        raise RuntimeError('阻尼拟合失败')
    frequency_hz, decay_per_s = map(float, best[1])
    mse, coefficients, fitted_normalized = solve_linear(
        frequency_hz, decay_per_s)
    fitted = fitted_normalized * signal_scale
    residual = signal - fitted
    total = float(np.sum((signal - np.mean(signal))**2))
    r_squared = 1.0 - float(np.sum(residual**2)) / max(total, 1e-15)
    damped_angular_frequency = 2.0 * np.pi * frequency_hz
    damping_ratio = decay_per_s / np.sqrt(
        damped_angular_frequency**2 + decay_per_s**2)
    return {
        'frequency_hz': frequency_hz,
        'decay_per_s': decay_per_s,
        'damping_ratio': float(damping_ratio),
        'amplitude_at_segment_start': float(
            np.hypot(coefficients[0], coefficients[1]) * signal_scale),
        'r_squared': float(r_squared),
        'rmse': float(np.sqrt(np.mean(residual**2))),
        'times': times.copy(),
        'fitted_signal': fitted,
    }

def xjtu_detect_ldv_impact(times, velocity):
    baseline_mask = times < min(0.5, float(times[-1]) / 4.0)
    baseline_velocity = float(np.median(velocity[baseline_mask]))
    centered = velocity - baseline_velocity
    absolute_velocity = np.abs(centered)
    baseline = absolute_velocity[baseline_mask]
    baseline_median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - baseline_median)))
    # 直接在原始速度上检测，避免Hilbert包络在锤击前的非因果前振铃。
    threshold = float(baseline_median + 12.0 * max(mad, 1e-12))
    candidates = np.flatnonzero(absolute_velocity > threshold)
    if len(candidates) == 0:
        raise RuntimeError('LDV信号中未检测到锤击')
    return (float(times[candidates[0]]), baseline_velocity,
            absolute_velocity, threshold)

def xjtu_detect_event_impact(events):
    times = events['t'].astype(np.float64) * 1e-6
    bin_width_s = 0.005
    edges = np.arange(0.0, float(times[-1]) + bin_width_s, bin_width_s)
    counts, _ = np.histogram(times, bins=edges)
    centers = edges[:-1] + 0.5 * bin_width_s
    baseline = counts[centers < min(2.0, 0.4 * float(times[-1]))]
    mad = float(np.median(np.abs(baseline - np.median(baseline))))
    threshold = float(np.median(baseline) + 20.0 * max(mad, 1.0))
    candidates = np.flatnonzero(counts > threshold)
    if len(candidates) == 0:
        raise RuntimeError('事件流中未检测到锤击')
    return float(edges[candidates[0]]), centers, counts, threshold

def xjtu_select_roi_window(events, start_s, duration_s):
    xmin, xmax, ymin, ymax = XJTU_ROI
    start_us = round(start_s * 1e6)
    end_us = start_us + round(duration_s * 1e6)
    mask = (
        (events['t'] >= start_us) & (events['t'] < end_us)
        & (events['x'] >= xmin) & (events['x'] < xmax)
        & (events['y'] >= ymin) & (events['y'] < ymax))
    selected = events[mask].copy()
    if len(selected) < 1000:
        raise RuntimeError(f'公共ROI {XJTU_ROI}内锤击后事件不足')
    return selected

def xjtu_initial_direction(displacement, tolerance=1e-10):
    centered = np.asarray(displacement, dtype=np.float64)
    centered = centered - np.mean(centered)
    differences = np.diff(centered[:min(len(centered), 50)])
    for value in differences:
        if abs(value) > tolerance:
            return 1 if value > 0 else -1
    return 0

def xjtu_make_plot_copies(results):
    reference = np.asarray(results['3DFIT']['displacement'], dtype=np.float64)
    reference = reference - np.mean(reference)
    reference_direction = xjtu_initial_direction(reference)
    for method, result in results.items():
        original_times = np.asarray(result['times'], dtype=np.float64)
        copied_times = original_times.copy()
        copied = np.asarray(result['displacement'], dtype=np.float64).copy()
        copied = copied - np.mean(copied)
        reflected = False
        direction = xjtu_initial_direction(copied)
        if (method != '3DFIT' and reference_direction != 0
                and direction != 0 and direction != reference_direction):
            copied = -copied
            reflected = True
            direction = xjtu_initial_direction(copied)
        result['plot_times'] = copied_times
        result['plot_displacement'] = copied
        result['plot_direction_reflected'] = reflected
        result['plot_initial_direction'] = direction
        assert np.array_equal(copied_times, original_times)
        assert np.isclose(np.mean(copied), 0.0, atol=1e-10)
        # 只减均值/按需翻转，不执行 displacement -= displacement[0]。
        assert np.allclose(np.abs(np.diff(copied)),
                           np.abs(np.diff(np.asarray(result['displacement']))))
    directions = {
        result['plot_initial_direction'] for result in results.values()
        if result['plot_initial_direction'] != 0}
    if len(directions) > 1:
        raise RuntimeError('四种方法绘图曲线的初始运动方向未统一')

def xjtu_fit_3dfit_polarity(events, polarity, segment_start_s, search_band_hz):
    selected = events[events['p'] == int(polarity)]
    if len(selected) < 1000:
        raise RuntimeError(f'3DFIT极性{polarity}事件不足')
    stride = max(1, int(np.ceil(len(selected) / 80_000)))
    fit_events = selected[::stride]
    x = fit_events['x'].astype(np.float64)
    y = fit_events['y'].astype(np.float64)
    elapsed = fit_events['t'].astype(np.float64) * 1e-6 - segment_start_s
    centered_x, centered_y = x - np.mean(x), y - np.mean(y)
    covariance = np.cov(np.stack((centered_x, centered_y)))
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if normal[0] < 0:
        normal = -normal
    coordinate = normal[0] * centered_x + normal[1] * centered_y
    coordinate -= np.mean(coordinate)
    coordinate_scale = float(np.std(coordinate))
    weights = np.ascontiguousarray(
        (coordinate / max(coordinate_scale, 1e-12)).astype(np.complex128))
    fmin, fmax = map(float, search_band_hz)
    step_hz = 0.020
    frequency_grid = np.arange(fmin, fmax + 0.5 * step_hz, step_hz)
    if finufft is not None:
        transform = finufft.nufft1d3(
            np.ascontiguousarray(elapsed), weights,
            np.ascontiguousarray(2.0 * np.pi * frequency_grid),
            isign=-1, eps=1e-7)
        backend = 'finufft_type3'
    else:
        transform = np.array([
            np.sum(weights * np.exp(-2j * np.pi * frequency * elapsed))
            for frequency in frequency_grid])
        backend = 'direct_nonuniform_dft'
    power = np.abs(transform)
    peaks, _ = find_peaks(
        power, distance=max(1, int(round(0.5 / step_hz))))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(power))])
    ordered = peaks[np.argsort(power[peaks])[::-1]][:5]
    best = None
    for spectrum_index in ordered:
        initial_frequency = float(frequency_grid[spectrum_index])
        coefficient = transform[spectrum_index]
        initial_amplitude = max(
            2.0 * abs(coefficient) / len(elapsed) * coordinate_scale, 1e-6)
        initial_phase = float(
            (np.angle(coefficient) - 0.5 * np.pi + np.pi)
            % (2.0 * np.pi) - np.pi)
        initial = np.array([
            float(normal[0]), float(normal[1]), initial_amplitude,
            initial_frequency, initial_phase, 1.0, 0.0])

        def objective(model):
            A, B, C, frequency, phase, decay, constant = model
            vibration = C * np.exp(-decay * elapsed) * np.sin(
                2.0 * np.pi * frequency * elapsed + phase)
            residual = A * centered_x + B * centered_y + vibration + constant
            return float(np.mean(residual**2)
                         + 1e6 * (np.hypot(A, B) - 1.0)**2)

        half_width = min(1.0, 0.25 * (fmax - fmin))
        bounds = [
            (-1.0, 1.0), (-1.0, 1.0), (0.0, None),
            (max(fmin, initial_frequency - half_width),
             min(fmax, initial_frequency + half_width)),
            (-np.pi, np.pi), (0.0, 20.0), (None, None)]
        optimization = minimize(
            objective, initial, method='L-BFGS-B', bounds=bounds,
            options={'maxiter': 800, 'maxls': 50})
        if np.all(np.isfinite(optimization.x)):
            score = objective(optimization.x)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, optimization.x.copy(), initial_frequency)
    if best is None:
        raise RuntimeError(f'3DFIT极性{polarity}拟合失败')
    A, B, C, frequency, phase, decay, constant = best[1]
    return {
        'frequency_hz': float(frequency),
        'amplitude_px': float(abs(C) / np.hypot(A, B)),
        'phase_rad': float(phase),
        'decay_per_s': float(decay),
        'normal': (float(A), float(B)),
        'event_count': int(len(selected)),
        'initial_frequency_hz': float(best[2]),
        'backend': backend,
    }

def xjtu_pack_events(events):
    packed = np.empty(len(events), dtype=[(k, events.dtype.fields[k][0]) for k in events.dtype.names])
    for key in events.dtype.names:
        packed[key] = events[key]
    return packed

def xjtu_current_runner(event_count, search_band_hz=None):
    return XJTU_CORE.ThreeMethodExperiment(XJTU_CORE.FrozenMethodConfig(
        roi=XJTU_ROI, duration_s=XJTU_DURATION_S, dt_s=XJTU_DT_S,
        frequency_search_band_hz=tuple(search_band_hz or XJTU_SEARCH_BAND_HZ),
        gpe_theta_rad=0.0, ect_coordinate='x', normal_preferred_axis='x',
        decay_bounds_per_s=XJTU_DECAY_BOUNDS, initial_decay_per_s=1.0,
        max_fit_events_per_polarity=max(200_000, int(event_count))))

def xjtu_compatible_result(result):
    result['fft']['frequency_hz'] = float(result['fft']['reported_frequency_hz'])
    result['fft']['amplitude'] = float(result['fft']['amplitude_spectrum'][result['fft']['peak_index']])
    return result

def xjtu_run_gpe(events, segment_start_s, search_band_hz):
    runner = xjtu_current_runner(len(events), search_band_hz)
    result = runner.run_gpe(events, int(round(segment_start_s * 1e6)), 0.0)
    return xjtu_compatible_result(result)

def xjtu_run_ect(events, segment_start_s, search_band_hz):
    runner = xjtu_current_runner(len(events), search_band_hz)
    result = runner.run_ect(events, int(round(segment_start_s * 1e6)), 0.0)
    return xjtu_compatible_result(result)

def xjtu_run_etvm(events, segment_start_s, search_band_hz):
    positive = xjtu_pack_events(events[events['p'] == 1])
    # 只交换坐标轴：梁沿x运动，现有ETVM沿名为y的坐标构建轨迹。
    # 不做PCA，不改变事件数、时间戳和极性，也不做背景活动滤波。
    swapped = positive.copy()
    swapped['x'], swapped['y'] = positive['y'].copy(), positive['x'].copy()
    roi = (XJTU_ROI[2], XJTU_ROI[3], XJTU_ROI[0], XJTU_ROI[1])
    reference = int(round(segment_start_s * 1e6))
    XJTU_ETVM.OUT = XJTU_OUTPUT_ROOT
    XJTU_ETVM.OBSERVATION_DURATION_S = XJTU_DURATION_S
    frozen = json.loads((XJTU_CODE_ROOT / 'etvm_parameters.json').read_text())
    default = XJTU_TOPO.Parameters(**frozen['parameters'])
    best = XJTU_ETVM.etvm(swapped, reference, roi, default)
    default_quality = float(best['quality_score'])
    effective = default
    fallback = bool(default_quality < frozen['fallback_quality_threshold'])
    checks = []
    if fallback:
        for index, (width, scale, size) in enumerate(product((1., 2., 3.), (10000., 20000., 40000.), (5, 10))):
            parameters = XJTU_TOPO.Parameters(width, .5, scale, size, 3)
            try:
                trial = XJTU_ETVM.etvm(swapped, reference, roi, parameters)
                checks.append(dict(candidate=index, **asdict(parameters), **trial, success=True))
                if trial['eligible'] and trial['quality_score'] > best['quality_score']:
                    best, effective = trial, parameters
            except Exception as error:
                checks.append(dict(candidate=index, **asdict(parameters), success=False, failure_reason=str(error)))
            pd.DataFrame(checks).to_csv(XJTU_OUTPUT_ROOT / 'fallback/Off_set1_trail3_parameter_checks.csv', index=False)
            print(f'ETVM质量回退 {index+1}/18', flush=True)
    metadata = XJTU_ETVM.etvm(swapped, reference, roi, effective, 'Off_set1_trail3')
    with np.load(XJTU_OUTPUT_ROOT / 'signals/Off_set1_trail3_ETVM.npz') as z:
        times, displacement = z['time_s'], z['displacement_px']
        frequencies, magnitude = z['frequencies_hz'], z['magnitude']
    valid = np.flatnonzero((frequencies >= search_band_hz[0]) & (frequencies <= search_band_hz[1]))
    peak = int(valid[np.argmax(magnitude[valid])])
    amplitude = 2 * magnitude / max(np.hanning(len(displacement)).sum(), 1e-15)
    metadata.update(default_quality_score=default_quality, fallback_triggered=fallback,
        effective_parameters=asdict(effective), coordinate_handling='fixed_x_y_swap_without_PCA')
    return dict(method='ETVM', times=times, displacement=displacement,
        reported_frequency_hz=metadata['frequency_hz'], event_count=len(positive),
        valid_window_ratio=metadata['time_coverage'], etvm_metadata=metadata,
        fft=dict(frequencies=frequencies, magnitude=magnitude, amplitude_spectrum=amplitude,
            peak_index=peak, frequency_hz=metadata['frequency_hz'], amplitude=float(amplitude[peak])))

def xjtu_status(method, state):
    (XJTU_OUTPUT_ROOT / 'status.json').write_text(json.dumps(dict(method=method, state=state), indent=2))
    print(f'{method}: {state}', flush=True)
