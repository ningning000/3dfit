# 03 Frequency-initialization experiment

Uses the real 300 Hz loudspeaker record to measure the capture range of the
3DFIT frequency refinement.  Initial frequency bias is swept from -15% to +15%
in 1% increments.  A final relative error of 2% is the predeclared recovery
threshold.  The capture-range script saves the full frequency profile,
candidate refinements, final estimates, boundary summary, and figure data.

```bash
python experiments/03_frequency_initialization/run_profile_multistart_capture_range.py
```

`run_experiment.py` is retained as the local-optimizer diagnostic and provides
shared fitting helpers for the capture-range experiment.

