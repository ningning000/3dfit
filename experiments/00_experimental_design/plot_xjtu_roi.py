# Fig. 2(b)：XJTU梁真实事件数据与分析ROI可视化（Off_set1_trail3）
# 独立代码块：读取锤击后的原始事件，显示完整梁的事件分布，并放大后续实验共用ROI。
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

fig2b_root = Path(__file__).resolve().parents[2]
fig2b_data_root = fig2b_root / 'data/xjtu_beam'
fig2b_dat_path = fig2b_data_root / 'DV/Off_set1_trail3.dat'
fig2b_output_dir = fig2b_root / 'results/00_experimental_design/figures'
fig2b_output_dir.mkdir(parents=True, exist_ok=True)
fig2b_roi = (600, 680, 20, 100)  # xmin, xmax, ymin, ymax
fig2b_delay_s = 0.050
fig2b_duration_s = 0.200

sys.path.insert(0, str(fig2b_data_root / 'Code'))
from utils.io.psee_loader import PSEELoader

fig2b_video = PSEELoader(str(fig2b_dat_path))
fig2b_events = fig2b_video.load_n_events(fig2b_video.event_count())
fig2b_events.sort(order='t')
fig2b_time_s = fig2b_events['t'].astype(np.float64) * 1e-6

# 使用与XJTU定量实验相同的事件率准则检测锤击时刻。
fig2b_bin_s = 0.005
fig2b_edges = np.arange(0.0, float(fig2b_time_s[-1]) + fig2b_bin_s, fig2b_bin_s)
fig2b_counts, _ = np.histogram(fig2b_time_s, bins=fig2b_edges)
fig2b_centers = fig2b_edges[:-1] + 0.5 * fig2b_bin_s
fig2b_baseline = fig2b_counts[fig2b_centers < min(2.0, 0.4 * float(fig2b_time_s[-1]))]
fig2b_median = float(np.median(fig2b_baseline))
fig2b_mad = float(np.median(np.abs(fig2b_baseline - fig2b_median)))
fig2b_threshold = fig2b_median + 20.0 * max(fig2b_mad, 1.0)
fig2b_candidates = np.flatnonzero(fig2b_counts > fig2b_threshold)
if len(fig2b_candidates) == 0:
    raise RuntimeError('Off_set1_trail3中未检测到锤击时刻')
fig2b_impact_s = float(fig2b_edges[fig2b_candidates[0]])
fig2b_start_s = fig2b_impact_s + fig2b_delay_s
fig2b_mask = ((fig2b_time_s >= fig2b_start_s)
              & (fig2b_time_s < fig2b_start_s + fig2b_duration_s))
fig2b_selected = fig2b_events[fig2b_mask]

# 将正、负极性分别累积成密度图，并在白色背景上进行颜色混合。
fig2b_height, fig2b_width = 720, 1280
fig2b_on = np.zeros((fig2b_height, fig2b_width), dtype=np.uint32)
fig2b_off = np.zeros_like(fig2b_on)
fig2b_positive = fig2b_selected['p'] == 1
np.add.at(fig2b_on,
          (fig2b_selected['y'][fig2b_positive], fig2b_selected['x'][fig2b_positive]), 1)
np.add.at(fig2b_off,
          (fig2b_selected['y'][~fig2b_positive], fig2b_selected['x'][~fig2b_positive]), 1)

def fig2b_log_normalize(density):
    transformed = np.log1p(density.astype(np.float64))
    nonzero = transformed[transformed > 0.0]
    scale = float(np.percentile(nonzero, 99.5)) if len(nonzero) else 1.0
    return np.clip(transformed / max(scale, 1e-12), 0.0, 1.0)

fig2b_on_n = fig2b_log_normalize(fig2b_on)
fig2b_off_n = fig2b_log_normalize(fig2b_off)
fig2b_on_color = np.array([0.10, 0.42, 0.78])
fig2b_off_color = np.array([0.92, 0.34, 0.13])
fig2b_weight = fig2b_on_n + fig2b_off_n
fig2b_mixed = (fig2b_on_n[..., None] * fig2b_on_color
               + fig2b_off_n[..., None] * fig2b_off_color)
fig2b_mixed /= np.maximum(fig2b_weight[..., None], 1e-12)
fig2b_alpha = np.clip(0.92 * fig2b_weight, 0.0, 0.96)
fig2b_rgb = ((1.0 - fig2b_alpha[..., None])
             + fig2b_alpha[..., None] * fig2b_mixed)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12})
fig2b_fig, (fig2b_ax, fig2b_detail_ax) = plt.subplots(
    1, 2, figsize=(10.0, 6.0), gridspec_kw={'width_ratios': (1.0, 1.15)})
fig2b_fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.03)
fig2b_ax.imshow(fig2b_rgb, origin='upper', extent=(0, 1280, 720, 0),
                interpolation='nearest')
fig2b_ax.set_xlim(340, 730)
fig2b_ax.set_ylim(680, 0)
fig2b_ax.set_axis_off()

fig2b_xmin, fig2b_xmax, fig2b_ymin, fig2b_ymax = fig2b_roi
fig2b_ax.add_patch(Rectangle(
    (fig2b_xmin, fig2b_ymin), fig2b_xmax - fig2b_xmin,
    fig2b_ymax - fig2b_ymin, fill=False, edgecolor='#00A6D6',
    linewidth=2.2, linestyle='--'))
fig2b_ax.text(700, 60, 'ROI', color='#00A6D6', fontsize=30,
              fontweight='bold', ha='left', va='center')
fig2b_detail_ax.imshow(fig2b_rgb, origin='upper', extent=(0, 1280, 720, 0),
                       interpolation='nearest')
fig2b_detail_ax.set_xlim(585, 695)
fig2b_detail_ax.set_ylim(115, 5)
fig2b_detail_ax.set_axis_off()
fig2b_zoom_arrow = FancyArrowPatch(
    (0.475, 0.875), (0.535, 0.815), transform=fig2b_fig.transFigure,
    arrowstyle='-|>', mutation_scale=44, linewidth=6.4,
    color='#00A6D6', clip_on=False)
fig2b_fig.add_artist(fig2b_zoom_arrow)

fig2b_png = fig2b_output_dir / 'Fig2b.png'
fig2b_pdf = fig2b_output_dir / 'Fig2b.pdf'
fig2b_fig.savefig(fig2b_png, dpi=600, facecolor='white')
fig2b_fig.savefig(fig2b_pdf, facecolor='white')
plt.show()
plt.close(fig2b_fig)

print(f'锤击时刻：{fig2b_impact_s:.3f} s')
print(f'可视化区间：{fig2b_start_s:.3f}--{fig2b_start_s + fig2b_duration_s:.3f} s')
print(f'可视化事件数：{len(fig2b_selected):,}')
print(f'PNG：{fig2b_png}')
print(f'PDF：{fig2b_pdf}')
