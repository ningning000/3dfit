# 02 Real-event sparsity experiment

Uses the first 20 ms of the real 200 Hz loudspeaker record.  Nested random
thinning is performed separately within each polarity, and all three methods
receive exactly the same retained event indices.  The compact figure shows the
unnormalized time histories and raw FFT magnitudes at 100%, 10%, and 2%
retention; repeated fixed-seed runs produce the statistical panels.

```bash
python experiments/02_event_sparsity/run_experiment.py
python experiments/02_event_sparsity/run_repeats.py
```

