# Frozen experimental protocol

- Loudspeaker frequency study: 16 real records from 20 to 1000 Hz.
- GPE and ECT window comparison: 0.5, 1, and 2 ms.
- Aggregate loudspeaker comparison: GPE and ECT use the fixed 0.5 ms window.
- Event sparsity: real 200 Hz data over 0--20 ms with identical nested retained
  event subsets supplied to all methods.
- Frequency initialization: real 300 Hz data; supplied initialization is swept
  from -15% to +15%, and recovery is accepted at no more than 2% final relative
  frequency error.
- Beam validation: 30 paired XJTU event-camera and LDV records, common impact
  interval and common ROI, 1--100 Hz frequency search range.
- Runtime: loudspeaker duration 0.2 s and 0.5 ms GPE/ECT window; XJTU settings
  follow the beam-validation configuration.  Timing excludes file loading,
  plotting, and result serialization.
- Time-domain and spectrum figures are not normalized.  Within each comparison,
  methods use identical displayed axis limits.

