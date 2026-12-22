import hashlib, json
from vibes_loudspeaker import (
    PATCH_SIZES_PX, MIN_TRACK_SPAN, MIN_OBSERVED_CYCLES, MIN_PHASE_SUPPORT,
    MIN_HARMONIC_R_SQUARED, EDGE_PHASE_BINS, EDGE_MAX_BIN_S, EDGE_MIN_EVENTS, VibESReadout, measure_vibes,
)
from vibes_profile_recovery import (
    MIN_EDGE_SCORE, MIN_PACKET_EVENTS, PACKET_S, PROFILE_WIDTHS, recover_weak_track,
)


def estimate(events, record, binaries, *, check_quality, edge_consensus, profile_recovery=False,
             readout=VibESReadout()):
    if hashlib.sha256(events.tobytes()).hexdigest() != record['input_sha256']:
        raise ValueError('Events differ from the archived case')
    time = (events['t']-record['reference_us']).astype(float)*1e-6
    duration, roi = record['duration_s'], json.loads(record['roi'])
    result = measure_vibes(events, time, duration, roi, binaries, check_quality=check_quality,
                           edge_consensus=edge_consensus, readout=readout)
    if profile_recovery:
        return recover_weak_track(events, time, duration, roi, *result, readout=readout)
    return result
