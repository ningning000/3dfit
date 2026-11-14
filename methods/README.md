# Method implementations

The three method directories contain the actual implementations used by the
experiment pipelines.  `common.py` provides the immutable shared parameter
object and spectral utilities; `experiment.py` exposes one uniform interface.

- `gpe/estimator.py`: loudspeaker Gabor-phase implementation.
- `ect/estimator.py`: loudspeaker event-centroid implementation.
- `three_dfit/estimator.py`: loudspeaker raw-event 3DFIT implementation.
- each method's `xjtu.py`: the corresponding XJTU post-impact adapter.

The XJTU adapters are separated because the beam experiment uses a detected
impact origin, a longer damped response, and direct decay estimation against
the LDV reference.  The estimator logic remains in the method packages rather
than in the experiment folder.
