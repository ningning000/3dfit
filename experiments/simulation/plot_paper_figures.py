"""Render Figs. 3–5 from the saved estimates, using the layout of Fig. 6."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent

DENSITY_BASELINE_EVENTS = 2400
DENSITY_LEVELS = [20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
FIG5_LEVELS = [i * 2.5 for i in range(11)]
NOISE_Y_TICKS = (np.linspace(0, .7, 8), np.arange(0, 51, 10))
# Same order, colors and symbols as the loudspeaker duration plots.
STYLES = {
    'GPE': ('#2166ac', 'o', '--', 'white'),
    'ECT': ('#ed8700', 'D', ':', '#ed8700'),
    'ETVM': ('#218739', 's', '-.', 'white'),
    'VibES': ('#7552a3', 'v', '--', 'white'),
    'EC-Line-SHM': ('#087f8c', 'P', ':', '#087f8c'),
    '3DFIT': ('#c9152e', '^', '-', '#c9152e'),
}


def summary(folder, metric, levels, *, filename='summary.csv'):
    rows = pd.read_csv(HERE / folder / filename, float_precision='round_trip')
    return rows.pivot(index='level', columns='method', values=metric + '_mre_percent').loc[levels]


FIG3_HZ = [20, 30, 40, 50, 70, 100, 150, *range(200, 1001, 100)]
FIG3_PX = list(range(2, 21))


def accuracy_data(freq_folder, amp_folder, repeat_folder):
    trials = pd.read_csv(freq_folder / 'frequency_trials.csv', float_precision='round_trip')
    key = 'reference_frequency_hz'
    assert sorted(trials[key].unique()) == FIG3_HZ
    assert trials.duration_s.eq(.2).all() and trials.reference_amplitude_px.eq(5).all()
    assert len(trials) == len(FIG3_HZ) * 8 * len(STYLES)
    assert trials.groupby([key, 'phase_index']).input_sha256.nunique().eq(1).all()
    assert trials.groupby([key, 'method']).phase_index.nunique().eq(8).all()
    assert np.isfinite(trials.err_pct).all()
    np.testing.assert_allclose(trials.err_pct, 100 * (trials.frequency_hz - trials[key]).abs() / trials[key])
    frequency = trials.pivot_table(index=key, columns='method', values='err_pct')[list(STYLES)]
    amplitude = summary(amp_folder.resolve(), 'amplitude', FIG3_PX)
    repeated = pd.read_csv(repeat_folder / 'summary.csv', index_col='amplitude_true_px',
                           float_precision='round_trip')
    amplitude['GPE'] = repeated.loc[FIG3_PX, 'mean_error_percent']
    return frequency, amplitude


def noise_data(folder):
    # Average the measured post-filter ratios over the trials of each panel.
    raw = pd.read_csv(folder / 'raw_results.csv', low_memory=False, float_precision='round_trip')
    cases = raw.drop_duplicates('case_id')
    ratios = 100 * cases.retained_noise_events / cases.retained_signal_events
    np.testing.assert_allclose(ratios, cases.effective_noise_ratio_percent)
    if (ratios - cases.level).abs().max() >= .15:
        raise ValueError('Unexpected post-filter noise level')
    for metric, filename, count in [('frequency', 'summary.csv', 600),
                                     ('amplitude', 'amplitude_summary.csv', 40)]:
        selected = cases if metric == 'frequency' else cases[cases.seed.between(200, 209)]
        groups = selected.groupby('level')
        if not groups.size().reindex(FIG5_LEVELS).eq(count).all():
            raise ValueError('Unexpected trial count')
        data = summary(folder.resolve(), metric, FIG5_LEVELS, filename=filename)
        data.index = groups.effective_noise_ratio_percent.mean().loc[FIG5_LEVELS]
        yield data


def panel(ax, number, index, data, *, panel_label=True, density_log=False, noise_y_ticks=NOISE_Y_TICKS):
    metric = ('Frequency', 'Amplitude')[index]
    x = data.index.to_numpy()
    for method, (color, marker, line, face) in STYLES.items():
        values = data[method].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'Missing values in Fig. {number}, {method}, {metric}')
        # Retain the nested circle and diamond where the two frequency curves overlap.
        size = 4.5
        if number == 3 and index == 0:
            size = {'GPE': 6., 'ECT': 2.8}.get(method, size)
        elif number == 4:
            size = 3.8
            if index == 0:
                size = {'GPE': 6., 'ECT': 2.65}.get(method, size)
        ax.plot(x, values, label=method, color=color, marker=marker, linestyle=line,
                markerfacecolor=face, markersize=size, linewidth=1.25 if number == 4 else 1.5)
    if number == 3 and index == 0:
        ticks = [20, 50, 100, 200, 500, 1000]
        ax.set_xscale('log')
        ax.set(xlim=(17.5, 1150), ylim=(-.03, .6), xticks=ticks,
               xlabel='Frequency(Hz)', ylabel='Relative frequency error (%)')
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(.1))
    elif number == 3:
        ax.set(xlim=(1.45, 20.55), ylim=(-1.2, 30), xticks=range(2, 21, 2),
               yticks=range(0, 31, 5), xlabel='Amplitude (px)', ylabel='Relative amplitude error (%)')
        # Connect all 19 estimates. Reduce only the number of visible symbols.
        for curve in ax.lines:
            curve.set_markevery([i for i, a in enumerate(x) if a == 3 or a % 2 == 0])
    elif number == 4:
        if density_log:
            ax.set_xscale('log', base=10)
            ax.set(xlim=(x.min()/1.1, x.max()*1.1), xticks=[3, 5, 10, 20, 50, 100])
            ax.annotate('Log scale', xy=(1, 0), xycoords='axes fraction',
                        xytext=(0, -29), textcoords='offset points',
                        ha='right', va='center', fontsize=8.5)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            set_density_linear_axes(ax, x)
        ax.set(xlabel='Event density (%)', ylabel=f'Relative {metric.lower()} error (%)')
    else:
        ax.set(xscale='linear', xlim=(-.8, 25.8), xticks=range(0, 26, 5),
               xlabel='Noise ratio (%)', ylabel=f'Relative {metric.lower()} error (%)')
        ax.set_xticks(FIG5_LEVELS[1::2], minor=True)
        ticks = noise_y_ticks[index]
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0], ticks[-1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f'{y:g}'))

    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.grid(color='#d0d0d0', alpha=.65, linewidth=.65)
    if panel_label:
        ax.text(.5, -.255, ('(a)', '(b)')[index], transform=ax.transAxes, ha='center', va='top',
                fontsize=11)
    ax.legend(loc='upper right' if number in (3, 4) else 'upper left', ncol=2, fontsize=9,
              framealpha=.95, columnspacing=1.15, handlelength=1.9)


def set_density_linear_axes(ax, levels):
    """Show all density errors on linear axes, with minor ticks at sampled levels."""
    first_tick = int(np.min(levels) // 20) * 20
    ax.set(xscale='linear', yscale='linear', xlim=(max(0, first_tick - 3), 103),
           xticks=np.arange(first_tick, 101, 20))
    _, upper = ax.get_ylim()
    ax.set_ylim(-.02 * upper, upper)
    ax.set_xticks(levels, minor=True)
    ax.tick_params(axis='x', which='minor', length=3.5)


def render_density_panels(folder):
    """Use the paper's linear density axis for saved and recomputed notebook results."""
    figures = folder / 'figures'
    figures.mkdir(exist_ok=True)
    from matplotlib.font_manager import get_font_names
    font = 'WenQuanYi Zen Hei' if 'WenQuanYi Zen Hei' in get_font_names() else 'DejaVu Sans'
    with mpl.rc_context({'font.family': font, 'savefig.bbox': None}):
        for i, metric in enumerate(('frequency', 'amplitude')):
            fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
            panel(ax, 4, i, summary(folder.resolve(), metric, DENSITY_LEVELS), panel_label=False)
            for extension in ('png', 'pdf', 'svg'):
                fig.savefig(figures / f'Fig_density_{metric}_error.{extension}', dpi=300,
                            facecolor='white')
            plt.close(fig)


def render(output, figure=None, *, noise_folder=None, accuracy_folders=None, density_folder=None):
    # Use the same physical dimensions and margins as plot_combined in
    # run_200hz_common_roi_validation.py. Do not crop to the text bounds.
    from matplotlib.font_manager import get_font_names
    font = 'WenQuanYi Zen Hei' if 'WenQuanYi Zen Hei' in get_font_names() else 'DejaVu Sans'
    with mpl.rc_context({'font.family': font, 'savefig.bbox': None,
                         'figure.autolayout': False, 'figure.constrained_layout.use': False}):
        items = []
        if noise_folder is not None:
            items = [(5, 'noise_', *noise_data(noise_folder))]
        if density_folder is not None:
            items = [(4, 'density_', *(summary(density_folder.resolve(), k, DENSITY_LEVELS)
                                        for k in ('frequency','amplitude')))]
        if accuracy_folders is not None:
            items = [(3, '', *accuracy_data(*accuracy_folders))]
        for number, prefix, frequency, amplitude in items:
            if figure is not None and number != figure:
                continue
            directory = output
            directory.mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
            fig.subplots_adjust(left=.081, right=.986, bottom=.245, top=.96, wspace=.245)
            for i, data in enumerate((frequency, amplitude)):
                panel(axes[i], number, i, data)
            name = f'Fig{number}_rod_{prefix}frequency_and_amplitude_error'
            for extension in ('pdf', 'png'):
                fig.savefig(directory / f'{name}.{extension}', dpi=600, facecolor='white')
            # Keep the existing per-panel filenames available for standalone use.
            for i, metric in enumerate(('frequency', 'amplitude')):
                axes[1 - i].set_visible(False)
                stem = f'Fig{number}{"ab"[i]}_rod_{prefix}{metric}_error'
                for extension in ('pdf', 'png'):
                    fig.savefig(directory / f'{stem}.{extension}', dpi=600, facecolor='white',
                                bbox_inches=Bbox.from_bounds(5 * i, 0, 5, 3.6))
                axes[1 - i].set_visible(True)
            plt.close(fig)
