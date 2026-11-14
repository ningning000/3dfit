# 04 XJTU beam validation against LDV

Processes all 30 paired XJTU event-camera and LDV records.  Impact detection,
post-impact interval selection, and ROI selection are applied consistently.
The experiment reports frequency and exponential-decay errors for GPE, ECT,
and 3DFIT, saves one auditable signal archive per sample, creates the selected
unnormalized time/spectrum figure, and writes the 30-record statistical table.

```bash
python experiments/04_xjtu_beam_ldv/run_experiment.py
python experiments/04_xjtu_beam_ldv/analyze_results.py \\
  --results results/04_xjtu_beam_ldv
```

