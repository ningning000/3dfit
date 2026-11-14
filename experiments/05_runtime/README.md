# 05 Runtime experiment

Benchmarks method computation on all 16 loudspeaker records and all 30 XJTU
beam records.  Loudspeaker segments are 0.2 s and GPE/ECT use a 0.5 ms window.
File loading, impact detection, ROI extraction, plotting, and serialization are
excluded from the timed region.  Detailed per-record results and the paper
LaTeX table are written under `results/05_runtime/`.

```bash
python experiments/05_runtime/run_experiment.py
python experiments/05_runtime/profile_3dfit.py
```

