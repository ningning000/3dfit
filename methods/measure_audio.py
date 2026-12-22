from dataclasses import replace
import numpy as np
import audio as base
from weighted_surface import fit_weighted, digest
from run_loudspeaker import METHODS
from run_test import ec_line_shm
from rerun_vibes import estimate as measure_vibes
from vibes_loudspeaker import VibESReadout
def measure_case(events, case, roi, binaries, config, *, signals=None, frame_dt_s=None, readout=VibESReadout()):
    duration, reference = case['duration_s'], case['reference_us']
    times = (events['t'].astype(float)-reference)*1e-6
    frame_config = base.METHOD if frame_dt_s is None else replace(base.METHOD, frame_dt_s=frame_dt_s)

    def reconstructed(method, result, *, log_peak=False):
        if 'input_sha256' in result and result['input_sha256'] != case['input_sha256']:
            raise ValueError('The estimator used different events')
        if signals is not None:
            signals[method] = (result['times'], result['displacement'])
        spectrum = result['spectrum']
        frequency = spectrum['original_log_parabolic_frequency_hz'] if log_peak else result['frequency_hz']
        return dict(frequency_hz=frequency, **base.native_spectrum_amplitude(spectrum))

    def fit_3dfit():
        original = base.MODEL.run_3dfit_consensus(
            events, duration, roi, base.METHOD, reference, search=base.FROZEN.SEARCH,
            period_config=base.FROZEN.PERIOD,
        )
        if original['input_sha256'] != case['input_sha256']:
            raise ValueError('The 3DFIT initialization used different events')
        chosen = original['selected_initial_frequency_hz']
        candidates = [item for item in original['candidates'] if item['initial_frequency_hz'] == chosen]
        seed = dict(original, parameters=original['parameters'].tolist(), candidates=candidates)
        original_case = dict(case, frequency_hz=original['frequency_hz'],
                             amplitude_px=original['native_amplitude_A0_px'])
        result = fit_weighted(events, original_case, seed, config, return_phase=signals is not None)
        if signals is not None:
            grid = original['times']
            phase = 2.*np.pi*result['frequency_hz']*grid + result['phase_rad']
            displacement = -result['amplitude_px']*np.exp(-result['fitted_decay_per_s']*grid)*np.sin(phase)
            signals['3DFIT'] = (grid, displacement)
        return dict(result, seed_frequency_hz=original['frequency_hz'],
                    seed_amplitude_px=original['native_amplitude_A0_px'])

    def capture_track(method, result, track):
        if signals is not None and track is not None:
            signals[method] = (track['time_s'].to_numpy(), track['y_px'].to_numpy())
        return result

    def fit_vibes():
        result, track, _ = measure_vibes(
            events, case, binaries, check_quality=True, edge_consensus=True, profile_recovery=True, readout=readout,
        )
        return capture_track('VibES', result, track)

    def fit_line():
        result = ec_line_shm(events, times, case, output_dir=None, return_track=signals is not None)
        return result if signals is None else capture_track('EC-Line-SHM', *result)

    estimates = {
        'GPE': lambda: reconstructed('GPE', base.gpe_zero_spatial_border(
            events, duration, roi, reference, config=frame_config), log_peak=True),
        'ECT': lambda: reconstructed('ECT', base.MODEL.run_ect_frames_refined(
            events, duration, roi, frame_config, reference)),
        'ETVM': lambda: reconstructed('ETVM', base.etvm_trajectory(
            events, duration, roi, reference, node_screening=False)),
        'VibES': fit_vibes,
        'EC-Line-SHM': fit_line,
        '3DFIT': fit_3dfit,
    }
    rows = []
    for method in METHODS:
        try:
            result = estimates[method]()
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            result = dict(frequency_hz=np.nan, amplitude_px=np.nan, frequency_failure=str(error),
                          amplitude_failure=str(error))
        rows.append(dict(case, method=method, **result))
    return rows
