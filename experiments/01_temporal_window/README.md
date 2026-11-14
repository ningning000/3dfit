# 01 Temporal-window experiment

Uses all 16 real loudspeaker records from 20--1000 Hz.  GPE and ECT are evaluated
with 0.5, 1, and 2 ms windows; 3DFIT works directly on the event cloud.  The
runner saves per-record estimates, adapted-window summaries, reconstructed
signals, and plotting data.  `plot_fig3_real_20_1000.py` creates the compact
paper figure and the aggregate MAE/MRE/RMSE table.

```bash
python experiments/01_temporal_window/run_experiment.py
python experiments/01_temporal_window/plot_fig3_real_20_1000.py \\
  --results results/01_temporal_window \\
  --output results/01_temporal_window/figures/Fig3_real_20_1000.pdf
```

