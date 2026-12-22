"""Batch-only fixed negative-polarity 3DFIT; independent original NUFFT/model fit.

Install into the frozen single-record namespace. No LDV inputs or polarity choice.
Cached fits are admitted by the worker only after estimator/configuration, raw
input hash and recording hashes have been verified against the legacy run.
"""
import ast
from pathlib import Path


def xjtu_run_3dfit(events, segment_start_s, search_band_hz):
    if len(events) == 0 or np.any(events['p'] != 0):
        raise ValueError('Batch negative-only 3DFIT requires exclusively p=0 events')
    expected_hash = hashlib.sha256(events.tobytes()).hexdigest()
    cached = globals().get('XJTU_3DFIT_NEGATIVE_FIT')
    reuse = (cached is not None and
             globals().get('XJTU_3DFIT_NEGATIVE_INPUT_SHA256') == expected_hash)
    fit = dict(cached) if reuse else xjtu_fit_3dfit_polarity(
        events, 0, segment_start_s, search_band_hz)
    frequency = float(fit['frequency_hz'])
    amplitude = float(fit['amplitude_px'])
    decay = float(fit['decay_per_s'])
    phase = float(fit['phase_rad'])
    times = (np.arange(int(round(XJTU_DURATION_S / XJTU_DT_S))) + .5) * XJTU_DT_S
    displacement = -amplitude * np.exp(-decay * times) * np.sin(2*np.pi*frequency*times+phase)
    frame_ids = np.floor((events['t'].astype(float)*1e-6-segment_start_s)/XJTU_DT_S).astype(int)
    valid_ids = frame_ids[(frame_ids >= 0) & (frame_ids < len(times))]
    return dict(method='3DFIT', version='3dfit-independent-fixed-negative-v1',
        times=times, displacement=displacement,
        fft=xjtu_fft_metrics(times, displacement, search_band_hz),
        reported_frequency_hz=frequency, frequency_hz=frequency,
        fitted_amplitude_px=amplitude, native_decay_per_s=decay, phase_rad=phase,
        negative_fit=fit, dominant_polarity='negative', event_count=len(events),
        valid_window_ratio=float(len(np.unique(valid_ids))/len(times)),
        frequency_fusion='none; fixed negative-polarity independent event fit',
        input_sha256=expected_hash, independent_optimization_reused=bool(reuse),
        independent_optimization_reused_from=(globals().get('XJTU_3DFIT_NEGATIVE_SOURCE') if reuse else None))


def install_negative_3dfit(namespace):
    path = Path(__file__)
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'xjtu_run_3dfit')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 str(path), 'exec'), namespace)
