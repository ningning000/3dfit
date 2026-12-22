"""Recover positions from local event profiles when asynchronous HASTE tracking is weak."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from vibes_loudspeaker import VibESReadout, estimate_trajectory, score_candidate_tracks, seeds


PROFILE_WIDTHS = (31, 71)
PACKET_S = (1e-4, 2e-4, 4e-4)
MIN_PACKET_EVENTS = 4
MIN_EDGE_SCORE = .8


def profile_track(x, y, time, ymin, ymax, packet_s):
    """Match a thin edge template to each supported packet's vertical event profile."""
    packet = np.floor(time/packet_s).astype(int)
    count = np.bincount(packet)
    column_width = int(np.ptp(x))+1
    by_column = np.bincount(packet*column_width+(x-x.min()),
                            minlength=len(count)*column_width).reshape(-1, column_width)
    valid = (count >= MIN_PACKET_EVENTS) & ((by_column > 0).sum(axis=1) >= 2)
    height = ymax-ymin
    profiles = np.bincount(packet*height+(y-ymin), minlength=len(count)*height).reshape(-1, height)
    response = gaussian_filter1d(profiles[valid].astype(float), sigma=.6, axis=1, mode='constant')
    centers = response.argmax(axis=1)
    # Interpolate the correlation maximum for subpixel vertical positions.
    rows = np.arange(len(centers))
    middle = response[rows, centers]
    left = response[rows, np.maximum(centers-1, 0)]
    right = response[rows, np.minimum(centers+1, height-1)]
    curvature = left-2*middle+right
    refine = (centers > 0) & (centers < height-1) & (curvature < 0)
    offset = np.zeros(len(centers))
    offset[refine] = .5*(left[refine]-right[refine])/curvature[refine]
    packet_time = np.bincount(packet, weights=time, minlength=len(count))
    return pd.DataFrame(dict(time_s=packet_time[valid]/count[valid], y_px=ymin+centers+offset))


def recover_vibes(events, times, duration, roi, *, readout=VibESReadout()):
    x, y = events['x'].astype(int), events['y'].astype(int)
    _, _, ymin, ymax = roi
    attempts, candidates = [], []
    for width in PROFILE_WIDTHS:
        for seed_x, seed_y in seeds(events, roi, width):
            inside = np.abs(x-seed_x) <= width//2
            if not inside.any():
                continue
            # Occasional distant events can create a competing peak in a short packet.
            # Set a common rule from the local spatial distribution, with a one-pixel margin.
            low, high = np.quantile(y[inside], [.01, .99])
            inside &= (y >= low-1) & (y <= high+1)
            for packet_s in PACKET_S:
                track = profile_track(x[inside], y[inside], times[inside], ymin, ymax, packet_s)
                info = dict(tracking_path='event_profile', haste_patch_px=width,
                            seed_x_px=seed_x, seed_y_px=seed_y, profile_packet_s=packet_s)
                attempts.append(info)
                try:
                    estimate = estimate_trajectory(track, duration, check_quality=True, readout=readout)
                    if packet_s*estimate['frequency_hz'] > .2:
                        raise ValueError('The packet spacing is too coarse for this frequency')
                except ValueError as error:
                    info.update(failure=str(error), native_samples=len(track))
                    continue
                info.update(estimate)
                candidates.append((info, track))
    if not candidates:
        return None, None, attempts
    score_candidate_tracks(events, times, duration, candidates)
    supported = [(info, track) for info, track in candidates if info['edge_score'] >= MIN_EDGE_SCORE]
    if not supported:
        return None, None, attempts
    best, track = max(supported, key=lambda item: (item[0]['selection_score'], item[0]['fit_quality']))
    return best, track, attempts


def recover_weak_track(events, times, duration, roi, haste_result, haste_track, attempts, *,
                       readout=VibESReadout()):
    """Retain a well-supported HASTE track or choose a stronger recovery track."""
    for attempt in attempts:
        attempt['tracking_path'] = 'haste'
    haste_result['tracking_path'] = 'haste'
    if haste_result.get('edge_score', 0.) >= MIN_EDGE_SCORE:
        return haste_result, haste_track, attempts
    recovery, track, recovery_attempts = recover_vibes(events, times, duration, roi, readout=readout)
    attempts.extend(recovery_attempts)
    if recovery is None or recovery['selection_score'] <= haste_result.get('selection_score', 0.):
        return haste_result, haste_track, attempts
    haste_result['selected'] = False
    recovery['selected'] = True
    return recovery, track, attempts
