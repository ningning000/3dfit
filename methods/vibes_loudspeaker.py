"""Offline VibES motion-estimation adaptation for a predominantly vertical edge."""

from dataclasses import dataclass

import finufft
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from run_test import FREQUENCY_BAND_HZ, haste_track


PATCH_SIZES_PX = (15, 31, 47, 71)
MIN_TRACK_SPAN = 0.75
MIN_OBSERVED_CYCLES = 1.5
PEAK_REFINEMENT_CYCLES = .125
MIN_PHASE_SUPPORT = 0.50
MIN_HARMONIC_R_SQUARED = 0.50
EDGE_PHASE_BINS = 8
EDGE_MAX_BIN_S = 0.0005
EDGE_MIN_EVENTS = 5


def seeds(events, roi, patch):
    """Spread seeds over supported edge patches, without reference motion parameters."""
    xmin, xmax, _, _ = roi
    half = patch // 2
    x = events['x'].astype(int)
    histogram = np.bincount(x - xmin, minlength=xmax-xmin)
    if len(histogram) <= patch:
        centers = [(xmin+xmax-1)/2]
    else:
        support = np.convolve(histogram, np.ones(patch, dtype=int), mode='valid')
        for _ in range(3):
            best = int(np.argmax(support))
            if support[best] == 0:
                break
            yield from initial_y_candidates(events, x, xmin + best + half, half)
            support[max(0, best-half):best+half+1] = 0
        return
    for center in centers:
        yield from initial_y_candidates(events, x, center, half)


def initial_y_candidates(events, x, center, half):
    # Use the first local events for initialization, so later large excursions do not
    # pull the starting position away from the initial edge location.
    local_y = events['y'][np.abs(x-center) <= half][:2*half+1]
    if len(local_y):
        yield center, float(np.median(local_y))


@dataclass(frozen=True)
class VibESReadout:
    min_observed_cycles: float = MIN_OBSERVED_CYCLES
    peak_refinement_cycles: float = PEAK_REFINEMENT_CYCLES


def estimate_trajectory(track, duration, *, check_quality, readout=VibESReadout()):
    time = track.time_s.to_numpy()
    y = track.y_px.to_numpy()
    if len(time) < 8 or not np.isfinite(y).all() or np.ptp(y) == 0:
        raise ValueError('HASTE returned too few usable vertical positions')
    span = np.ptp(time)
    if span < MIN_TRACK_SPAN * duration:
        raise ValueError('HASTE did not track the majority of the observation interval')
    step = np.diff(time)
    weights = np.r_[step[0], step[:-1]+step[1:], step[-1]] / 2
    # Keep bursts of tracker updates from dominating a periodicity estimate. Cap
    # the weight across a gap because neither endpoint describes the whole gap.
    weights = np.minimum(weights, 5 * np.median(step))
    weights /= weights.sum()
    root_weights = np.sqrt(weights)
    theta = (time-time.mean())/span
    design = np.column_stack((np.ones_like(time), theta))
    baseline = design @ np.linalg.lstsq(design*root_weights[:, None], y*root_weights, rcond=None)[0]
    energy = weights @ (y-baseline)**2
    if energy <= np.finfo(float).eps:
        raise ValueError('HASTE position is explained by an offset and drift')

    low, high = FREQUENCY_BAND_HZ
    frequencies = np.linspace(low, high, 1+int((high-low)*2))
    spectrum = finufft.nufft1d3(time, (weights*(y-baseline)).astype(complex),
                               2*np.pi*frequencies, isign=-1, eps=1e-9, nthreads=1)
    magnitude = np.abs(spectrum)
    peaks = find_peaks(magnitude)[0]
    peaks = peaks[frequencies[peaks]*span >= readout.min_observed_cycles]
    if not len(peaks):
        raise ValueError('No resolved NUFFT peak in the search band')

    def solve(freq):
        angle = 2*np.pi*freq*(time-time.mean())
        terms = np.column_stack((design, np.sin(angle), np.cos(angle)))
        coeff = np.linalg.lstsq(terms*root_weights[:, None], y*root_weights, rcond=None)[0]
        variance = weights @ (y-terms@coeff)**2
        return variance, coeff

    if check_quality:
        peak_support = np.array([np.minimum(step, .5/frequencies[k]).sum() for k in peaks])
        peaks = peaks[peak_support >= MIN_PHASE_SUPPORT * span]
        if not len(peaks):
            raise ValueError('NUFFT peaks have insufficient temporal sampling within cycles')

    evaluations = []
    for peak in peaks[np.argsort(magnitude[peaks])[-4:]]:
        radius = readout.peak_refinement_cycles / span
        left = max(low, frequencies[peak]-radius, readout.min_observed_cycles/span)
        right = min(high, frequencies[peak]+radius)
        best = minimize_scalar(lambda frequency: solve(frequency)[0], bounds=(left, right), method='bounded')
        evaluations.append((best.fun, best.x, frequencies[peak]))
    residual, frequency, nufft_peak = min(evaluations)
    _, coeff = solve(frequency)
    # Use measured temporal support and harmonic agreement to choose a candidate.
    # Weight gaps by the fraction of a cycle they would leave unsupported.
    supported_span = np.minimum(step, .5/frequency).sum()
    r_squared = 1-residual/energy
    if check_quality and (r_squared < MIN_HARMONIC_R_SQUARED or supported_span < MIN_PHASE_SUPPORT * span):
        raise ValueError('Harmonic fit has insufficient agreement with the sampled HASTE trajectory')
    quality = r_squared * min(1., supported_span/duration)
    return dict(frequency_hz=frequency, amplitude_px=np.hypot(*coeff[-2:]),
                fit_residual_rmse_px=np.sqrt(residual), fit_quality=quality,
                nufft_peak_hz=nufft_peak, native_samples=len(time),
                track_start_s=time[0], track_end_s=time[-1], track_coverage=span/duration,
                supported_coverage=supported_span/duration, vertical_track_peak_to_peak_px=np.ptp(y),
                track_r_squared=r_squared)


def interpolate_track(track, time, frequency):
    """Interpolate only inside observed support and across gaps up to half a cycle."""
    knots = track.time_s.to_numpy()
    right = np.searchsorted(knots, time)
    i = np.clip(right, 1, len(knots)-1)
    supported = ((time >= knots[0]) & (time <= knots[-1])
                 & ((knots[i]-knots[i-1] <= .5/frequency) | (time == knots[i])))
    return np.where(supported, np.interp(time, knots, track.y_px), np.nan)


def check_edge_match(events, times, result, track):
    """Compare the HASTE track against local event positions without using reference values."""
    frequency = result['frequency_hz']
    step = min(EDGE_MAX_BIN_S, 1/(EDGE_PHASE_BINS*frequency))
    half = min(12, result['haste_patch_px']//2)
    local = np.abs(events['x'].astype(float)-result['seed_x_px']) <= half
    t, y = times[local], events['y'][local]
    indices = np.flatnonzero(np.diff(np.floor(t/step), prepend=-1))
    counts = np.diff(indices, append=len(t))
    bins = [(np.median(t[i:i+n]), np.median(y[i:i+n]))
            for i, n in zip(indices, counts) if n >= EDGE_MIN_EVENTS]
    if len(bins) < EDGE_PHASE_BINS:
        return dict(edge_score=0., edge_supported_phases=0, edge_observation_bins=len(bins))

    time, edge = np.asarray(bins).T
    phases = (EDGE_PHASE_BINS*np.remainder(time*frequency, 1)).astype(int)
    predicted = interpolate_track(track, time, frequency)
    observed = np.unique(phases)
    valid = np.isfinite(predicted)
    covered = np.unique(phases[valid])
    if len(covered) < 2:
        return dict(edge_score=0., edge_supported_phases=len(covered), edge_observation_bins=len(bins))

    residual = predicted[valid]-edge[valid]
    # A HASTE patch center can be offset from the edge by a fixed number of pixels.
    residual -= np.median(residual)
    edge_motion = max(1., (np.quantile(edge, .9)-np.quantile(edge, .1))/2)
    phase_error = [np.median(np.abs(residual[phases[valid]==p])) for p in covered]
    # Balance phases equally and treat an unsupported observed phase as missing evidence.
    relative_error = np.sqrt(np.mean(np.square(phase_error)))/edge_motion
    support = valid.mean()*len(covered)/len(observed)
    return dict(edge_score=support/(1+relative_error**2), edge_supported_phases=len(covered),
                edge_observation_bins=len(bins), edge_residual_px=relative_error*edge_motion,
                edge_motion_scale_px=edge_motion)


def score_candidate_tracks(events, times, duration, candidates):
    for result, track in candidates:
        result.update(check_edge_match(events, times, result, track))

    time = np.linspace(0., duration, max(64, int(np.ceil(duration/EDGE_MAX_BIN_S))))
    traces = [interpolate_track(track, time, result['frequency_hz']) for result, track in candidates]
    for i, ((result, _), trace) in enumerate(zip(candidates, traces)):
        agreements, weights = [], []
        for j, ((peer, _), other) in enumerate(zip(candidates, traces)):
            if i == j or abs(peer['seed_y_px']-result['seed_y_px']) > min(
                    peer['haste_patch_px'], result['haste_patch_px'])/2:
                continue
            shared = np.isfinite(trace) & np.isfinite(other)
            # Compare simultaneous relative displacement once static offsets are removed.
            if shared.mean() < .5 or peer['edge_score'] <= 0:
                continue
            delta = trace[shared]-other[shared]
            delta -= np.median(delta)
            scale = max(1., result.get('edge_motion_scale_px', 1.), peer.get('edge_motion_scale_px', 1.))
            agreements.append(1/(1+(np.sqrt(np.mean(delta**2))/scale)**2))
            weights.append(peer['edge_score'])
        agreement = np.average(agreements, weights=weights) if agreements else 1.
        result.update(peer_agreement=agreement, peer_tracks=len(agreements),
                      selection_score=result['edge_score'] * agreement * result['fit_quality'])


def measure_vibes(events, times, duration, roi, binaries, *, check_quality, edge_consensus=False,
                  readout=VibESReadout(), native_precision=False):
    attempts = []
    candidates = []
    for patch, binary in binaries.items() if len(events) else ():
        for seed in seeds(events, roi, patch):
            track = haste_track(events, times, binary, seed, native_precision=native_precision)
            setup = dict(haste_patch_px=patch, seed_x_px=seed[0], seed_y_px=seed[1])
            try:
                estimate = estimate_trajectory(track, duration, check_quality=check_quality, readout=readout)
                result = dict(setup, **estimate)
            except ValueError as error:
                attempts.append(dict(setup, failure=str(error), native_samples=len(track),
                                     track_start_s=track.time_s.min(), track_end_s=track.time_s.max()))
                continue
            attempts.append(result)
            candidates.append((result, track))
    if candidates:
        score = 'fit_quality'
        if edge_consensus:
            score_candidate_tracks(events, times, duration, candidates)
            score = 'selection_score'
        best, best_track = max(candidates, key=lambda item: (item[0][score], item[0]['fit_quality']))
        best['selected'] = True
    else:
        failure = 'No HASTE track with sufficient temporal support and a resolved NUFFT peak'
        best = dict(frequency_hz=np.nan, amplitude_px=np.nan,
                    frequency_failure=failure, amplitude_failure=failure)
        best_track = None
    return best, best_track, attempts
