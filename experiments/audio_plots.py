import audio as base
from run_loudspeaker import METHODS, STYLE
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend
METRICS = ('frequency','amplitude')
DISPLAY_SAMPLES = 1000
def summarize(rows):
    return rows.groupby(['duration_s', 'method'], as_index=False).agg(
        frequency_error=('frequency_relative_percent', 'mean'),
        amplitude_error=('amplitude_relative_percent', 'mean'),
        valid_frequency=('frequency_hz', 'count'), valid_amplitude=('amplitude_px', 'count'),
        assigned=('stem', 'size'),
    )

def plot_combined(summary, figures):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.subplots_adjust(left=.081, right=.986, bottom=.245, top=.96, wspace=.245)
    for label, ax, metric in zip(('(a)', '(b)'), axes, METRICS):
        for method in METHODS:
            rows = summary[summary.method.eq(method)]
            color, marker, line, face = STYLE[method]
            ax.plot(rows.duration_s, rows[metric + '_error'], color=color, marker=marker,
                    linestyle=line, markerfacecolor=face, markersize=4.5, linewidth=1.5,
                    label=method)
        ax.set(xlim=(.00875, .05125), xticks=[.01, .02, .03, .04, .05],
               xlabel='Time (s)', ylabel=f'{metric.title()} Error (%)')
        step = 1 if metric == 'frequency' else 2
        peak = summary[metric + '_error'].max()
        top = (int(peak / step) + 1) * step
        if metric == 'amplitude':
            top = max(16, top)
        ax.set_yticks(range(0, top + 1, step))
        # Leave space below the zero tick for small frequency errors.
        ax.set_ylim(-0.025 * top if metric == 'frequency' else 0, top)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.grid(color='#d0d0d0', alpha=.65, linewidth=.65)
        ax.text(.5, -.255, label, transform=ax.transAxes, ha='center', va='top', fontsize=11)
        ax.legend(loc='upper right', ncol=2, fontsize=9, framealpha=.95,
                  columnspacing=1.15, handlelength=1.9)
    for fmt in ('pdf', 'png'):
        fig.savefig(figures/f'Fig_200hz_duration_frequency_and_amplitude_error.{fmt}', dpi=600)
    plt.close(fig)
def common_signals(signals):
    if set(signals) != set(METHODS):
        raise ValueError(f'Missing trajectories for {set(METHODS) - set(signals)}')
    for method, (times, positions) in signals.items():
        if (len(times) < 2 or times.shape != positions.shape or not np.isfinite(times).all()
                or not np.isfinite(positions).all() or np.any(np.diff(times) <= 0)):
            raise ValueError(f'Invalid native trajectory for {method}')
    start = max(times[0] for times, _ in signals.values())
    stop = min(times[-1] for times, _ in signals.values())
    if start >= stop:
        raise ValueError('The six trajectories have no common time support')
    target_dt = (stop - start)/(DISPLAY_SAMPLES - 1)
    sampled = {method: base.MODEL.antialias_resample(times, positions, target_dt)[:2]
               for method, (times, positions) in signals.items()}
    start = max(times[0] for times, _ in sampled.values())
    stop = min(times[-1] for times, _ in sampled.values())
    if start >= stop:
        raise ValueError('Resampling left no common time support')
    time = np.linspace(start, stop, DISPLAY_SAMPLES)
    traces = {method: detrend(np.interp(time, times, positions))
              for method, (times, positions) in sampled.items()}
    return time, traces

def plot_displacements(time, traces, figures):
    fig, axes = plt.subplots(2, 3, figsize=(10.1, 4.2), layout='constrained')
    extent = max(10, 5 * int(np.ceil(max(np.abs(traces[m]).max() for m in METHODS) / 5)))
    for ax, method in zip(axes.flat, METHODS):
        ax.plot(time, traces[method], color=STYLE[method][0], lw=1.15, label=method)
        ax.set(xlim=(0, .05), ylim=(-extent-0.5, extent+1.5),
               xticks=np.linspace(0, .05, 6), yticks=np.arange(-extent, extent+1, 5),
               xlabel='Time (s)', ylabel='Displacement (px)')
        ax.legend(loc='upper right', fontsize=8.5, framealpha=.96)
        ax.tick_params(labelsize=9)
        ax.grid(color='#d0d0d0', alpha=.55, linewidth=.6)
    for fmt in ('pdf', 'png'):
        fig.savefig(figures/f'Fig_200hz_0_0p05s_time_displacement.{fmt}', dpi=600)
    plt.close(fig)
