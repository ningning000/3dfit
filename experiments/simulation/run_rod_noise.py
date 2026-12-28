"""Generate independent background events and apply the common neighborhood filter."""
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

import run_rod_density as density

rod = density.rod
BASELINE_EVENTS = 9600
THRESHOLD_FRACTION = .15
MIN_EVENTS = 3
NOISE_Y = (17, 33)
FILTER_RADIUS_PX = (2, 1)
TIME_RADIUS_US = 50


@lru_cache(maxsize=len(density.CENTERS))
def clean_events(center, output, frequency_hz=density.FREQUENCY_HZ):
    return density.clean_events(center, output, THRESHOLD_FRACTION, frequency_hz=frequency_hz)


def neighborhood_mask(events, min_other_events, radius_px, radius_us):
    # Integer scaling preserves inclusive Chebyshev boundaries on all three axes.
    radii = np.asarray((*radius_px, radius_us), dtype=np.int64)
    query_radius = int(np.lcm.reduce(radii))
    coordinates = np.column_stack((events['x'], events['y'], events['t'])) * (query_radius // radii)
    tree = cKDTree(coordinates)
    support = tree.query_ball_point(coordinates, query_radius, p=np.inf, return_length=True)
    return support >= 1 + min_other_events


def make_inputs(level, center, seed, output, noise_y, min_other_events, *,
                signal_events=BASELINE_EVENTS,
                frequency_hz=density.FREQUENCY_HZ, filter_radius_px=FILTER_RADIUS_PX,
                filter_radius_us=TIME_RADIUS_US):
    original = clean_events(center, output, frequency_hz)
    center_index = density.CENTERS.index(center)
    signal_rng = np.random.default_rng(np.random.SeedSequence([density.ROOT_SEED, 2, center_index, 0, seed]))
    signal = original[np.sort(signal_rng.permutation(len(original))[:signal_events])]
    if len(signal) != signal_events:
        raise ValueError('Fewer clean events than the fixed signal baseline')

    # One random stream per field keeps each lower noise level a prefix of every higher level.
    count = round(len(signal) * level / 100)
    noise = np.empty(count, dtype=signal.dtype)
    xmin, xmax = rod.ROI[:2]
    ymin, ymax = noise_y
    duration_us = round(density.DURATION_S * 1e6)
    for index, (field, low, high) in enumerate((
        ('x', xmin, xmax), ('y', ymin, ymax), ('t', 0, duration_us), ('p', 0, 2),
    )):
        rng = np.random.default_rng(np.random.SeedSequence([density.ROOT_SEED, 3, center_index, seed, index]))
        values = rng.integers(low, high, size=count)
        noise[field] = 2 * values - 1 if field == 'p' else values
    mixed = np.concatenate((signal, noise))
    order = np.argsort(mixed['t'], kind='stable')
    mixed = mixed[order]
    if min_other_events:
        keep = neighborhood_mask(mixed, min_other_events, filter_radius_px, filter_radius_us)
        observed = mixed[keep]
        retained_signal = int(np.count_nonzero(order[keep] < len(signal)))
    else:
        observed, retained_signal = mixed, len(signal)
    retained_noise = len(observed) - retained_signal
    if not retained_signal or not 0 <= retained_noise <= count:
        raise ValueError('Invalid counts after the common event filter')
    counts = dict(signal_events=len(signal), injected_noise_events=count,
                  retained_signal_events=retained_signal, retained_noise_events=retained_noise,
                  effective_noise_ratio_percent=100 * retained_noise / retained_signal,
                  signal_input_sha256=density.input_digest(signal.tobytes()))
    return observed, counts


def prepare_case(task, inputs, experiment):
    level, center, seed = task
    case_id = f'{experiment}_{level:g}_y{center:.2f}_seed{seed}'
    events, counts = inputs
    record = dict(
        experiment=experiment, case_id=case_id, level=level, center_y_px=center, seed=seed, input_events=len(events),
        input_sha256=density.input_digest(events.tobytes()), positive_events=int((events['p'] == 1).sum()),
        negative_events=int((events['p'] == -1).sum()), polarity='both', reference_us=0,
        roi=json.dumps(rod.ROI), duration_s=density.DURATION_S, frame_dt_s=density.FRAME_DT_S,
        gpe_min_events=MIN_EVENTS, ect_min_events=MIN_EVENTS,
        vibes_mode='haste+profile',
        reference_frequency_hz=density.FREQUENCY_HZ, reference_amplitude_px=density.AMPLITUDE_PX,
        **counts,
    )
    return events, record


def calculate(task, inputs, trackers, experiment):
    events, record = prepare_case(task, inputs, experiment)
    return density.measure_case(events, record, trackers)
