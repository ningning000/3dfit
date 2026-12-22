"""Find the injection count by measured post-filter noise ratio, before estimation."""
import json
from unittest.mock import patch

import numpy as np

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


def hann_readout(times, displacement, band):
    return n.rod.frozen.F.spectral_readout(times, displacement, band, hann=True, padding=True)


def match(task, output):
    level, center, seed = task
    fn = output/'cases'/f'noise_{level:g}_y{center:.2f}_seed{seed}.json'
    if fn.exists():
        return json.loads(fn.read_text())
    inputs = select_inputs(task, output)
    rows = n.calculate(task, inputs)
    # Only the frequency readout of ECT uses a Hann window in the noise study.
    events = inputs[0]
    row=next(x for x in rows if x['method']=='ECT')
    assert row['input_sha256']==density.input_digest(events.tobytes())
    with patch.object(n.rod.frozen.F,'spectral_readout_continuous', hann_readout):
        row['rect_frequency_hz']=row['frequency_hz']
        try:
            result=density.estimate('ECT',events,row)
            row['frequency_hz']=result['frequency_hz']
            row['frequency_failure']=result.get('frequency_failure')
        except n.rod.EXPECTED_ERRORS as e:
            row['frequency_hz']=np.nan
            row['frequency_failure']=str(e)
    n.rod.frozen.write_json(fn, rows)
    return rows
