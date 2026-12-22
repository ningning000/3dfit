"""Beam preprocessing, LDV calibration and trajectory measurements.

The outer experiment driver performs the final weighted surface fit and
adds the two feature/line estimators on the same analysis interval.
"""
from pathlib import Path
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from dataclasses import asdict
import gc
import hashlib
import inspect
import json
import marshal
import pickle
import re
import time
import traceback
import warnings
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid


def run_xjtu_batch30_inline():
    method_names = ('GPE', 'ECT', 'ETVM', '3DFIT')
    required_functions = (
        'xjtu_detect_ldv_impact', 'xjtu_detect_event_impact',
        'xjtu_select_roi_window', 'xjtu_pack_events', 'xjtu_fft_metrics',
        'xjtu_fit_damped_sinusoid', 'xjtu_initial_direction',
        'xjtu_make_plot_copies', 'xjtu_current_runner', 'xjtu_compatible_result',
        'xjtu_fit_3dfit_polarity', 'xjtu_run_gpe', 'xjtu_run_ect',
        'xjtu_run_etvm', 'xjtu_run_3dfit')
    required_objects = ('PSEELoader', 'XJTU_DATA_ROOT', 'XJTU_CODE_ROOT',
        'XJTU_ROI', 'XJTU_DURATION_S', 'XJTU_DT_S', 'XJTU_POST_IMPACT_DELAY_S',
        'XJTU_SEARCH_BAND_HZ', 'XJTU_DECAY_BOUNDS', 'XJTU_PIXEL_PER_MM',
        'XJTU_ETVM', 'XJTU_TOPO', 'XJTU_CORE')
    missing = [name for name in required_functions + required_objects
               if name not in globals()]
    if missing:
        raise RuntimeError('Missing beam worker definitions: '
                           + ', '.join(missing))
    shared = {name: globals()[name] for name in required_functions + required_objects}
    output = BATCH_OUTPUT_ROOT
    output.mkdir(parents=True, exist_ok=True)
    data_root = Path(shared['XJTU_DATA_ROOT'])
    roi = tuple(map(int, shared['XJTU_ROI']))
    duration = float(shared['XJTU_DURATION_S'])
    delay = float(shared['XJTU_POST_IMPACT_DELAY_S'])
    dt = float(shared['XJTU_DT_S'])
    search_band = tuple(map(float, shared['XJTU_SEARCH_BAND_HZ']))
    pixel_per_mm = float(shared['XJTU_PIXEL_PER_MM'])
    if not np.isclose(duration, 1.5):
        raise RuntimeError('本实验要求1.5 s分析区间，请先恢复单组实验的XJTU_DURATION_S。')
    if not np.isfinite(pixel_per_mm) or pixel_per_mm <= 0:
        raise RuntimeError('LDV像素标定系数必须为正的有限值。')
    functions = dict(zip(method_names, (shared['xjtu_run_gpe'], shared['xjtu_run_ect'],
                                        shared['xjtu_run_etvm'], shared['xjtu_run_3dfit'])))
    metrics = {
        'frequency': ('frequency_hz', 'Hz', '频率'),
        'amplitude': ('A0_px', 'px', '起点峰值振幅A0'),
        'decay': ('decay_per_s', 's^-1', '衰减系数')}

    def sha_file(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)

    def save_json(path, value):
        path = Path(path)
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        default=json_default))
        temporary.replace(path)

    def save_table(table, stem, index=False):
        # pandas格式转换产生的提示也写入日志，不在每个区间后刷屏。
        with (output / 'table_export.log').open('a') as log, redirect_stderr(log):
            table.to_csv(output / (stem + '.csv'), index=index)
            table.to_csv(output / (stem + '_3dp.csv'), index=index, float_format='%.3f')

    def case_name(path):
        # 原数据有On_set1_trai4.dat，与LDV的trail4配对，不重命名原文件。
        return re.sub(r'_trai(?=\d+$)', '_trail', Path(path).stem, flags=re.I)

    def paired_files(folder, pattern):
        result = {}
        for path in sorted(folder.glob(pattern)):
            name = case_name(path)
            if name in result:
                raise RuntimeError('同一编号存在重复文件：' + name)
            result[name] = path
        return result

    dv_files = paired_files(data_root / 'DV', '*.dat')
    ldv_files = paired_files(data_root / 'LDV', '*.txt')
    if not dv_files or set(dv_files) != set(ldv_files):
        raise RuntimeError('需要完整的30组DV/LDV一一配对记录；请检查数据目录。')
    cases = [dict(case_id=name, dat_file=str(dv_files[name]),
                  ldv_file=str(ldv_files[name])) for name in sorted(dv_files)]

    def function_fingerprint(function):
        try:
            value = inspect.getsource(function).encode()
        except (OSError, TypeError):
            value = marshal.dumps(function.__code__)
        return hashlib.sha256(value).hexdigest()

    source_hashes = {name: function_fingerprint(shared[name])
                     for name in required_functions}
    source_hashes['batch_flow'] = function_fingerprint(run_xjtu_batch30_inline)
    for name in ('methods_snapshot.py', 'topology_snapshot.py',
                 'etvm_adapter.py', 'etvm_parameters.json'):
        source_hashes[name] = sha_file(Path(shared['XJTU_CODE_ROOT']) / name)
    configuration = dict(roi=roi, duration_s=duration, delay_s=delay, dt_s=dt,
        search_hz=search_band, decay_bounds=shared['XJTU_DECAY_BOUNDS'],
        pixel_per_mm=pixel_per_mm,
        method_config=asdict(shared['xjtu_current_runner'](200000).config),
        three_dfit_negative=dict(polarity=0, polarity_policy='fixed for all 30 records',
            estimator='original independent NUFFT + physical surface fit',
            max_fit_events_per_polarity=80000, amplitude='native negative model A0'))
    implementation = hashlib.sha256(json.dumps(dict(sources=source_hashes,
        configuration=configuration), sort_keys=True, default=json_default).encode()).hexdigest()
    save_json(output / 'protocol.json', dict(configuration=configuration,
        implementation_fingerprint=implementation, source_hashes=source_hashes,
        cases=cases, records=len(cases), methods=method_names,
        flow='reuse currently defined Off_set1_trail3 functions',
        frequency='native method frequency; no presentation FFT replacement or LDV-guided search',
        amplitude='peak envelope A0 at analysis origin t=0; native 3DFIT parameter, common-time damped-sine fit for GPE/ECT/ETVM',
        decay='native 3DFIT decay; common-time damped-sine decay for GPE/ECT/ETVM',
        LDV_reference='independent impact detection, velocity integration, existing pixel-per-mm calibration',
        polarity='GPE/ECT/ETVM positive; 3DFIT fixed negative-only independent fit; no per-record selection',
        statistics='per-record absolute errors; MAE/RMSE/MRE; N reported separately for each parameter',
        console='final tables only; per-case output redirected to execution.log',
        figures=False, resume=BATCH_RESUME,
        rounding='full precision in calculations; three decimals in display and *_3dp.csv'))

    @contextmanager
    def case_environment(folder):
        # 原函数不变，只临时将其输出重定向到当前记录的文件夹。
        # 结束或中断后恢复，避免覆盖Off_set1_trail3的结果与全局设置。
        namespace = shared['xjtu_run_etvm'].__globals__
        old_output = namespace.get('XJTU_OUTPUT_ROOT')
        adapter = shared['XJTU_ETVM']
        old_out = adapter.OUT
        old_duration = adapter.OBSERVATION_DURATION_S
        namespace['XJTU_OUTPUT_ROOT'] = folder
        try:
            yield
        finally:
            namespace['XJTU_OUTPUT_ROOT'] = old_output
            adapter.OUT = old_out
            adapter.OBSERVATION_DURATION_S = old_duration

    def empty_row(case, method):
        row = dict(**case, method=method, success=False, failure_reason='',
                   roi=json.dumps(roi), duration_s=duration, pixel_per_mm=pixel_per_mm)
        for metric, (field, _, _) in metrics.items():
            row.update({
                'estimated_' + field: np.nan, 'ldv_' + field: np.nan,
                metric + '_valid': False, metric + '_abs_error': np.nan,
                metric + '_relative_error_percent': np.nan})
        return row

    def finish_row(row):
        for metric, (field, _, _) in metrics.items():
            estimate = float(row['estimated_' + field])
            reference = float(row['ldv_' + field])
            valid = bool(np.isfinite(estimate) and np.isfinite(reference))
            row[metric + '_valid'] = valid
            row[metric + '_abs_error'] = abs(estimate - reference) if valid else np.nan
            row[metric + '_relative_error_percent'] = (
                100. * abs(estimate - reference) / abs(reference)
                if valid and abs(reference) > 1e-15 else np.nan)
        row['success'] = all(row[metric + '_valid'] for metric in metrics)
        return row

    def evaluate_case(case, folder, fingerprint):
        rows = [empty_row(case, method) for method in method_names]
        try:
            ldv = np.loadtxt(case['ldv_file'], skiprows=5)
            ldv_impact, velocity_baseline, *_ = shared['xjtu_detect_ldv_impact'](
                ldv[:, 0], ldv[:, 1])
            video = shared['PSEELoader'](case['dat_file'])
            all_events = video.load_n_events(video.event_count())
            all_events.sort(order='t')
            event_impact, *_ = shared['xjtu_detect_event_impact'](all_events)
            start_event, start_ldv = event_impact + delay, ldv_impact + delay
            raw = shared['xjtu_pack_events'](shared['xjtu_select_roi_window'](
                all_events, start_event, duration))
            positive = shared['xjtu_pack_events'](raw[raw['p'] == 1])
            negative = shared['xjtu_pack_events'](raw[raw['p'] == 0])
            del all_events, video
            reference_us = int(round(start_event * 1e6))
            positive_hash = hashlib.sha256(positive.tobytes()).hexdigest()
            negative_hash = hashlib.sha256(negative.tobytes()).hexdigest()
            np.savez_compressed(folder / 'roi_events.npz', events=raw,
                                reference_us=reference_us, roi=roi)
            selected = (ldv[:, 0] >= start_ldv) & (ldv[:, 0] < start_ldv + duration)
            times = ldv[selected, 0] - start_ldv
            if len(times) < 20:
                raise RuntimeError('当前分析区间的LDV样本不足')
            displacement_m = cumulative_trapezoid(
                ldv[selected, 1] - velocity_baseline, ldv[selected, 0], initial=0.)
            displacement_m -= displacement_m.mean()
            sampling_hz = 1. / np.median(np.diff(times))
            ldv_frequency = float(shared['xjtu_fft_metrics'](times, displacement_m,
                (5., min(1500., .5 * sampling_hz)))['frequency_hz'])
            fit_band = (1., min(100., .5 * sampling_hz))
            ldv_fit = shared['xjtu_fit_damped_sinusoid'](
                times, displacement_m, fit_band, ldv_frequency)
            ldv_decay = float(ldv_fit['decay_per_s'])
            # 原后拟合器的幅值对应第一个采样时刻；换算到共同分析起点t=0。
            ldv_A0 = (float(ldv_fit['amplitude_at_segment_start'])
                      * np.exp(ldv_decay * float(times[0])) * 1000. * pixel_per_mm)
            ldv_curve_px = displacement_m * 1000. * pixel_per_mm
            np.savez_compressed(folder / 'ldv_reference.npz', time_s=times,
                displacement_m=displacement_m, displacement_px=ldv_curve_px,
                fitted_signal_m=ldv_fit['fitted_signal'], pixel_per_mm=pixel_per_mm)
            save_json(folder / 'ldv_reference.json', dict(frequency_hz=ldv_frequency,
                A0_px=ldv_A0, decay_per_s=ldv_decay,
                fit_r_squared=float(ldv_fit['r_squared']), first_sample_s=float(times[0])))
            results, method_failures = {}, {}
            for method, function in functions.items():
                method_events = negative if method == '3DFIT' else positive
                input_hash = negative_hash if method == '3DFIT' else positive_hash
                cache = folder / 'native_cache' / (method + '_' + fingerprint + '.pkl')
                try:
                    if BATCH_RESUME and cache.is_file():
                        with cache.open('rb') as handle:
                            result = pickle.load(handle)
                        if result.get('input_sha256') != input_hash:
                            raise RuntimeError('缓存事件指纹不一致')
                    else:
                        result = function(method_events, start_event, search_band)
                        result['input_sha256'] = input_hash
                        with cache.open('wb') as handle:
                            pickle.dump(result, handle, protocol=4)
                    if not np.isfinite(result['reported_frequency_hz']):
                        raise RuntimeError('原生频率不是有限值')
                    results[method] = result
                except Exception:
                    method_failures[method] = traceback.format_exc()
            # 这一步只减均值/按需翻转方向，与单组流程一致，不调用任何绘图函数。
            if '3DFIT' in results:
                shared['xjtu_make_plot_copies'](results)
            else:
                for result in results.values():
                    result['plot_times'] = np.asarray(result['times'])
                    result['plot_displacement'] = (np.asarray(result['displacement'])
                        - np.mean(result['displacement']))
            for row in rows:
                method = row['method']
                row.update(ldv_frequency_hz=ldv_frequency, ldv_A0_px=ldv_A0,
                    ldv_decay_per_s=ldv_decay, ldv_fit_r_squared=float(ldv_fit['r_squared']),
                    event_impact_s=float(event_impact), ldv_impact_s=float(ldv_impact),
                    event_segment_start_s=float(start_event), ldv_segment_start_s=float(start_ldv),
                    ldv_samples=len(times), total_ROI_events=len(raw), positive_events=len(positive),
                    negative_events=len(negative),
                    input_polarities='negative' if method == '3DFIT' else 'positive',
                    input_sha256=negative_hash if method == '3DFIT' else positive_hash)
                if method not in results:
                    row['failure_reason'] = method_failures.get(method, '方法未输出结果')
                    continue
                result = results[method]
                row.update(estimated_frequency_hz=float(result['reported_frequency_hz']),
                    method_event_count=int(result['event_count']),
                    valid_window_ratio=float(result['valid_window_ratio']),
                    dominant_polarity=result.get('dominant_polarity', 'positive'))
                if method == '3DFIT':
                    row.update(negative_independent_frequency_hz=result['negative_fit']['frequency_hz'],
                        negative_independent_amplitude_px=result['negative_fit']['amplitude_px'],
                        negative_independent_decay_per_s=result['negative_fit']['decay_per_s'],
                        independent_optimization_reused=result['independent_optimization_reused'],
                        polarity_fusion=result['frequency_fusion'])
                # 3DFIT直接读取原生A0和lambda，不用重建曲线的后拟合结果替换。
                if method == '3DFIT':
                    row.update(estimated_A0_px=float(result['fitted_amplitude_px']),
                        estimated_decay_per_s=float(result['native_decay_per_s']),
                        amplitude_source='negative_3dfit_native_A0', decay_source='negative_3dfit_native_lambda')
                try:
                    curve = np.interp(times, result['plot_times'], result['plot_displacement'])
                    curve -= curve.mean()
                    fitted = shared['xjtu_fit_damped_sinusoid'](
                        times, curve, fit_band, row['estimated_frequency_hz'])
                    post_decay = float(fitted['decay_per_s'])
                    post_A0 = (float(fitted['amplitude_at_segment_start'])
                               * np.exp(post_decay * float(times[0])))
                    row.update(postfit_A0_px=post_A0, postfit_decay_per_s=post_decay,
                        method_fit_r_squared=float(fitted['r_squared']),
                        waveform_abs_correlation_with_LDV=float(abs(np.corrcoef(curve, ldv_curve_px)[0, 1])))
                    if method != '3DFIT':
                        row.update(estimated_A0_px=post_A0, estimated_decay_per_s=post_decay,
                            amplitude_source='common_time_damped_sine_A0',
                            decay_source='common_time_damped_sine_lambda')
                    np.savez_compressed(folder / 'signals' / (method + '_common_LDV_times.npz'),
                        time_s=times, displacement_px=curve, postfit_signal_px=fitted['fitted_signal'])
                except Exception:
                    # 后拟合失败不能抹掉已经得到的频率或原生3DFIT参数。
                    row['failure_reason'] = traceback.format_exc()
                if method == 'ETVM':
                    row['ETVM_metadata'] = json.dumps(result['etvm_metadata'], default=json_default)
        except Exception:
            reason = traceback.format_exc()
            for row in rows:
                row['failure_reason'] = reason
        rows = [finish_row(row) for row in rows]
        save_json(folder / 'completed.json', dict(fingerprint=fingerprint, rows=rows))
        return rows

    return dict(evaluate_case=evaluate_case, case_environment=case_environment, configuration=configuration)
