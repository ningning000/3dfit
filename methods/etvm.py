import sys
from dataclasses import replace
import numpy as np
import experiment as FROZEN
BLOCK_ETVM = FROZEN.F.run_etvm_block_rect
FIXED_CLUSTER_SIZE = 2
SPARSE_ERRORS = (
    'ETVM-Block合并后轨迹节点不足10个',
    'ETVM-Block不同时间节点不足10个',
    'ETVM-Block轨迹采样不足32个',
    '去趋势后信号没有可分析的变化',
    '搜索范围内没有可观测FFT频点',
)


def capture_cluster_nodes(events, duration, roi, reference, cluster_size):
    """Read the pinned cluster nodes even when the frozen readout rejects them."""
    capture = {}

    def observe(frame, event, _):
        if event == 'return' and frame.f_code is BLOCK_ETVM.__code__ and 'nodes' in frame.f_locals:
            capture['nodes'] = np.asarray(frame.f_locals['nodes'], dtype=float).reshape(-1, 3)
            capture['coverage'] = float(frame.f_locals['covered'].mean())

    config = replace(FROZEN.METHOD, etvm_min_cluster_size=cluster_size,
                     etvm_min_samples=min(FROZEN.METHOD.etvm_min_samples, cluster_size - 1))
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        BLOCK_ETVM(events, duration, roi, config, reference, block_config=FROZEN.BLOCK)
    except ValueError as exc:
        if str(exc) not in SPARSE_ERRORS:
            raise
    finally:
        sys.setprofile(previous)
    return capture['nodes'], capture['coverage']

def single_event_nodes(events, reference):
    t = (events['t'].astype(float) - reference) * 1e-6
    return np.column_stack((t, events['y'], np.ones(len(t))))

def read_nodes(nodes):
    times, inverse = np.unique(nodes[:, 0], return_inverse=True)
    if len(times) < 2:
        raise ValueError('Fewer than two distinct node times')
    y = np.bincount(inverse, weights=nodes[:, 1]) / np.bincount(inverse)
    fs = FROZEN.METHOD.etvm_resampling_hz
    first = int(np.ceil(times[0] * fs))
    last = int(np.floor(times[-1] * fs))
    grid = np.arange(first, last + 1) / fs
    if len(grid) < 3:
        raise ValueError('Too few regular samples for a spectrum')
    position = np.interp(grid, times, y)
    displacement = position - position.mean()
    sampled_time, sampled_y, _ = FROZEN.F.antialias_resample(grid, displacement, FROZEN.METHOD.evaluation_dt_s)
    if sampled_time[0] > FROZEN.QUERY[0] + 1e-12 or sampled_time[-1] < FROZEN.QUERY[-1] - 1e-12:
        raise ValueError('Nodes do not support the fixed FFT amplitude interval')
    spectrum = FROZEN.F.spectral_readout(grid, displacement, FROZEN.METHOD.frequency_band_hz)
    curve = np.interp(FROZEN.QUERY, sampled_time, sampled_y)
    amplitude = FROZEN.fft_amplitude(curve, spectrum['frequency_hz'])
    return dict(frequency=spectrum['frequency_hz'], amplitude=amplitude, knot_time=times,
                time_s=grid, displacement=displacement, fft_displacement=curve)
