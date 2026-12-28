"""Table 1. Compare spectral and fitted estimates on each full 0.10 s trajectory."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

import effective_noise as noise
import rod_measurements as rod

density = noise.density
LEVELS = (0, 10, 25)
TRACKS = ('GPE', 'ECT', 'ETVM')
METHODS = [name + suffix for name in TRACKS for suffix in ('', ' + Fit')] + ['3DFIT']


def solve(t, y):
    """Fit a sinusoid and offset on a uniform grid with frequency free to vary."""
    if y is None or len(t) < 4 or len(t) != len(y):
        raise ValueError('Insufficient paired trajectory samples')
    n = len(t)
    dt = (t[-1] - t[0]) / (n - 1)
    if not (dt > 0 and np.allclose(np.diff(t), dt, rtol=1e-9, atol=1e-13)
            and np.isfinite(y).all()):
        raise ValueError('Expected a finite, uniformly sampled trajectory')
    lo, hi = 5., min(1500., .5 / dt * (1 - 1e-8))
    # Centering time makes sine orthogonal to cosine and the constant.
    tau = 2 * np.pi * (t - (t[0] + t[-1]) / 2)
    v = y - y.mean()

    def score(f):
        s = np.sin(f * tau)
        c = np.cos(f * tau)
        c -= c.mean()
        return -((s @ v)**2 / (s @ s) + (c @ v)**2 / (c @ c))

    # Evaluate the same least-squares criterion on an initial grid via Fourier
    # sums. Refine its local minima continuously, including both band edges.
    m = 8 * n
    k = np.arange(int(np.ceil(lo*m*dt)), int(np.floor(hi*m*dt)) + 1)
    k = k[(k/(m*dt) > lo + 1e-7) & (k/(m*dt) < hi - 1e-7)]
    ph = np.pi * k / m
    tr = np.fft.rfft(v, n=m)[k] * np.exp(1j * (n-1) * ph)
    sums = np.sin(n*ph) / np.sin(ph)
    sums2 = np.sin(2*n*ph) / np.sin(2*ph)
    ss = (n-sums2)/2
    cc = (n+sums2)/2 - sums*sums/n
    grid = np.r_[lo, k/(m*dt), hi]
    loss = np.r_[score(lo), -(tr.real**2/cc + tr.imag**2/ss), score(hi)]
    peaks = np.unique(np.r_[0, find_peaks(-loss)[0], len(grid)-1])
    best = (loss.min(), grid[loss.argmin()])
    for i in np.unique(np.r_[0, peaks[np.argsort(loss[peaks])[:12]], len(grid)-1]):
        bounds = (grid[max(0, i-1)], grid[min(i+1, len(grid)-1)])
        opt = minimize_scalar(score, bounds=bounds, method='bounded', options={'xatol': 1e-11})
        if not opt.success:
            raise RuntimeError(opt.message)
        best = min(best, (opt.fun, opt.x))
    f = best[1]
    z = 2 * np.pi * f * t
    basis = np.column_stack([np.sin(z), np.cos(z), np.ones(n)])
    a, b, _ = np.linalg.lstsq(basis, y, rcond=None)[0]
    return f, np.hypot(a, b)


def trial(task, work):
    inputs = noise.select_inputs(task, work)
    events, rec = noise.n.prepare_case(task, inputs, 'noise')
    events.flags.writeable = False
    rows = []

    def add(method, freq, amp):
        if not np.isfinite([freq, amp]).all():
            raise ValueError(f"{task} missing result for {method}")
        rows.append(dict(rec, method=method, frequency_hz=freq, amplitude_px=amp))

    for method in TRACKS:
        trace = rod.displacement_trace(method, events, rec)
        rod.rod_check_events(trace, rec, method)
        t, y = trace['times'], trace['displacement']
        # Reuse the unpadded, rectangular FFT used to estimate frequency.
        spectrum = trace['spectrum']
        if spectrum['samples'] != len(t) or spectrum['nfft'] != len(t):
            raise ValueError(f'{method}: expected a full-trajectory FFT')
        peak = spectrum['peak_index']
        add(method, trace['frequency_hz'], 2 * spectrum['magnitude'][peak] / len(y))
        freq, amp = solve(t, y)
        add(method + ' + Fit', freq, amp)
    surface = rod.rod_3dfit(events, rec, None)
    add('3DFIT', surface['frequency_hz'], surface['amplitude_px'])
    return rows


def run(out, workers):
    jobs = [(level, c, s) for s in density.SEEDS for c in density.CENTERS for level in LEVELS]
    rows = []
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for center in density.CENTERS:
            density.clean_events(center, work, noise.n.THRESHOLD_FRACTION)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, batch in enumerate(pool.map(partial(trial, work=work), jobs), 1):
                rows.extend(batch)
                if i % 60 == 0:
                    print(i, '/', len(jobs), flush=True)
    frame = pd.DataFrame(rows)
    columns = {}
    for metric in ('frequency_hz', 'amplitude_px'):
        ref = frame['reference_' + metric]
        field = metric.split('_')[0] + '_error_pct'
        frame[field] = 100 * (frame[metric] - ref).abs() / ref
        for level in LEVELS:
            block = frame[frame.level == level].groupby('method')[field]
            if not block.count().reindex(METHODS).eq(600).all():
                raise ValueError(f'Incomplete estimates at {level}% noise')
            columns[f'{field}_noise_{level}'] = block.mean()
    frame.to_csv(out/'trials.csv', index=False)
    table = pd.DataFrame(columns).loc[METHODS]
    table.to_csv(out/'Table1.csv')
    print(table.to_string(float_format='%.3f'))
