"""Find the injection count by measured post-filter noise ratio, before estimation."""
import json

import run_rod_noise as n

density = n.density
settings = dict(signal_events=n.BASELINE_EVENTS, noise_y=n.NOISE_Y, min_other_events=1,
                filter_radius_px=n.FILTER_RADIUS_PX, filter_radius_us=n.TIME_RADIUS_US)

# Initial background event counts and local search step sizes. These only
# accelerate calibration. No vibration estimates enter the count search.
INITIAL = {
    0: (0, 0), 2.5: (1650, 555), 5: (2880, 475), 7.5: (3950, 400),
    10: (4920, 365), 12.5: (5760, 330), 15: (6580, 310), 17.5: (7330, 290),
    20: (8040, 275), 22.5: (8730, 260), 25: (9370, 246),
}


def select_inputs(task, output):
    level, center, seed = task
    low, high = 0, 20000
    count, scale = INITIAL[level]
    best = float('inf')
    while low <= high:
        inputs = n.make_inputs(count * 100 / settings['signal_events'], center, seed, output, **settings)
        delta = inputs[1]['effective_noise_ratio_percent'] - level
        if abs(delta) < best:
            best, chosen = abs(delta), inputs
        if best < .02:
            break
        if delta < 0:
            low = count + 1
        else:
            high = count - 1
        count = max(low, min(high, round(count - delta * scale)))
    if best >= .15:
        raise ValueError(f'Noise ratio target missed by {best} percentage points for {task}')
    return chosen


def density_inputs(task, output):
    """Thin the 9,600-event baseline first, then apply the same filter as Fig. 5."""
    level, center, seed = task
    count = round(n.BASELINE_EVENTS * level / 100)
    return n.make_inputs(0, center, seed, output, **dict(settings, signal_events=count))


def match(task, output, experiment, trackers):
    level, center, seed = task
    fn = output/'cases'/f'{experiment}_{level:g}_y{center:.2f}_seed{seed}.json'
    if fn.exists():
        return json.loads(fn.read_text())
    inputs = select_inputs(task, output) if experiment == 'noise' else density_inputs(task, output)
    rows = n.calculate(task, inputs, trackers, experiment)
    n.rod.frozen.write_json(fn, rows)
    return rows
