import json
import hashlib
import numpy as np
from scipy.optimize import minimize
from beam.refined_negative_3dfit import time_bin_weights, TIME_WEIGHT_LIMITS
BIN_COUNT = 10
def digest(data):
    return hashlib.sha256(data).hexdigest()

def fit_weighted(events, case, seed, config, *, return_phase=False):
    """Keep the same frequency candidate and variable projection as the audio solver."""
    duration_s = case['duration_s']
    time_s = (events['t'].astype(float) - case['reference_us']) * 1e-6
    x = events['x'].astype(float) - events['x'].mean()
    y = events['y'].astype(float) - events['y'].mean()
    span = max(float(np.ptp(time_s)), 1e-6)
    scaled_time = time_s / span
    angle_time = 2.0 * np.pi * scaled_time
    weights, _, counts = time_bin_weights(time_s, duration_s / BIN_COUNT, BIN_COUNT)
    sqrt_weights = np.sqrt(weights)
    penalty = config['normal_penalty']
    a, b, sine, cosine, frequency, decay, offset = seed['parameters']
    np.testing.assert_allclose([frequency, np.hypot(sine, cosine) / np.hypot(a, b)],
                               [case['frequency_hz'], case['amplitude_px']], rtol=0, atol=1e-10)
    initial_residual = (a*x + b*y + offset
                        + np.exp(-decay*time_s)*(sine*np.sin(2*np.pi*frequency*time_s)
                                                 + cosine*np.cos(2*np.pi*frequency*time_s)))
    seed_loss = np.mean(initial_residual**2) + penalty*(np.hypot(a, b)-1.0)**2
    np.testing.assert_allclose(seed_loss, seed['objective'], rtol=1e-10, atol=1e-10)

    selected = [candidate for candidate in seed['candidates']
                if candidate['parameters_sincos'] == seed['parameters']]
    if len(selected) != 1:
        raise ValueError('The archived case must have exactly one selected frequency candidate')
    f0 = selected[0]['initial_frequency_hz']
    fmin, fmax = config['frequency_band_hz']
    half = max(1.0 / span, 0.05*f0)
    bounds = [(-1.0, 1.0), (-1.0, 1.0), (max(fmin, f0-half)*span, min(fmax, f0+half)*span),
              tuple(value*span for value in config['decay_bounds_per_s'])]
    ones = np.ones_like(time_s)

    def evaluate(params, *, return_coefficients=False):
        normal_x, normal_y, cycles, scaled_decay = params
        envelope = np.exp(-scaled_decay * scaled_time)
        sin = np.sin(cycles * angle_time)
        cos = np.cos(cycles * angle_time)
        design = np.column_stack((envelope*sin, envelope*cos, ones))
        spatial = normal_x*x + normal_y*y
        beta = np.linalg.lstsq(design*sqrt_weights[:, None], -spatial*sqrt_weights, rcond=None)[0]
        if return_coefficients:
            return beta
        vibration = envelope*(beta[0]*sin + beta[1]*cos)
        residual = spatial + vibration + beta[2]
        weighted_residual = weights*residual
        norm = max(float(np.hypot(normal_x, normal_y)), 1e-12)
        constraint = 2.0*penalty*(norm - 1.0)/norm
        loss = np.mean(weighted_residual*residual) + penalty*(norm-1.0)**2
        gradient = np.array([
            2.0*np.mean(weighted_residual*x) + constraint*normal_x,
            2.0*np.mean(weighted_residual*y) + constraint*normal_y,
            2.0*np.mean(weighted_residual*envelope*angle_time*(beta[0]*cos-beta[1]*sin)),
            -2.0*np.mean(weighted_residual*scaled_time*vibration),
        ])
        return float(loss), gradient

    fit = minimize(
        evaluate, np.array([a, b, frequency*span, decay*span]), jac=True,
        method='L-BFGS-B', bounds=bounds, options=dict(
            maxiter=config['optimizer_maxiter'], maxls=config['optimizer_maxls'],
            ftol=1e-13, gtol=1e-9,
        ),
    )
    if not fit.success or not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise RuntimeError(str(fit.message))
    a, b, cycles, scaled_decay = map(float, fit.x)
    sine, cosine, _ = evaluate(fit.x, return_coefficients=True)
    amplitude = float(np.hypot(sine, cosine) / np.hypot(a, b))
    result = dict(
        frequency_hz=cycles/span, amplitude_px=amplitude, native_normal_x=a, native_normal_y=b,
        fitted_decay_per_s=scaled_decay/span, objective=float(fit.fun), optimizer_success=True,
        diagnostic_y_amplitude_px=float(np.hypot(sine, cosine)/abs(b)) if abs(b) > 1e-12 else np.nan,
        time_weight_bin_s=duration_s/BIN_COUNT, time_weight_event_counts=json.dumps(counts.tolist()),
        time_weight_min=float(weights.min()), time_weight_max=float(weights.max()),
        optimizer_iterations=int(fit.nit), frequency_failure='', amplitude_failure='',
    )
    if return_phase:
        result['phase_rad'] = float(np.arctan2(cosine, sine))
    return result
