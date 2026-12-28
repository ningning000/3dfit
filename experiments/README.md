# Experimental protocols

Use [run.py](../run.py) from the repository root. The runner selects the paper settings, including options that differ between studies. The scripts under `simulation/` supply kernels and internal calculation steps. All ROIs use inclusive lower and exclusive upper bounds. Timestamps in the raw event arrays are in microseconds, and the fitted motion uses seconds.

## HASTE setup for VibES

All six-method experiments use the [HASTE tracker](https://github.com/ialzugaray/haste) for VibES. The `design` and `estimation` tasks run without it. On Ubuntu or Debian, run these commands from the **3dfit repository root** after completing the [Python setup](../README.md#quick-start).

```bash
sudo apt update
sudo apt install git g++ pkg-config libeigen3-dev libopencv-dev libgoogle-glog-dev
git clone https://github.com/ialzugaray/haste.git external/haste
git -C external/haste checkout 06b2768c51f5e4f50d9f740f18b27849b0cb2df0
```

Verify the checkout with `git -C external/haste rev-parse HEAD`. The output must match the commit above. Keep the Git metadata so the runner can verify the revision. The runner compiles the [C++ adapter](../methods/track_haste.cpp) automatically in a temporary directory.

To reuse an existing checkout at the same revision, set `HASTE_DIR` or pass `--haste-dir /path/to/haste` to `run.py`. With both real datasets installed, run `python run.py paper --preflight` to check the inputs and compile the adapter without running the experiments.

## Method implementations

| Method | Main source files | Measurement |
|---|---|---|
| GPE | [shared kernels](../methods/methods_snapshot.py), [loudspeaker adapter](../methods/audio.py) | Gabor phase relative to the first usable frame |
| ECT | [shared kernels](../methods/methods_snapshot.py) | Event centroids over successive windows |
| ETVM | [topological reconstruction](../methods/etvm.py) | Motion from event cluster centers |
| VibES | [motion estimator](../methods/vibes_loudspeaker.py), [track selection](../methods/rerun_vibes.py), [tracker](../methods/track_haste.cpp) | Local motion estimation followed by nonuniform spectral analysis and a sinusoidal fit |
| EC-Line-SHM | [edge measurements](../methods/run_test.py) | Edge line tracking on time surfaces and matrix pencil estimation |
| 3DFIT | [joint fit](../methods/methods_snapshot.py), [loudspeaker refinement](../methods/weighted_surface.py), [beam refinement](../methods/beam/refined_negative_3dfit.py) | Joint fit of local edge geometry and vibration parameters using event positions and timestamps |

The comparison methods are study implementations. VibES refers to the motion estimator only. The tracker uses an adapted HASTE search for edge motion. The simulation-specific interfaces are in [rod_measurements.py](simulation/rod_measurements.py). [Loudspeaker measurements](../methods/measure_audio.py) and [beam measurements](beam_experiment.py) use the same GPE, ECT and ETVM trajectory kernels. Beam motion is horizontal, so the trajectory estimators exchange the two image axes. The surface fit uses the original axes.

### Readouts used in the MST figures

- GPE uses reflected spatial boundaries and the first valid frame as the phase reference. For the original readout, GPE uses a rectangular window without zero padding and parabolic interpolation of the log magnitude at the FFT peak. ECT uses window centroids and continuous peak refinement with a rectangular window throughout.
- ETVM augments the cluster centers with events outside their time range and interpolates the combined nodes at 16 kHz. The minimum cluster sizes are 10 for Fig. 3, 2 for Figs. 4–7 and Tables 1–2, and 5 for the beam. The original ETVM frequency estimates use a rectangular window without zero padding and log-parabolic FFT peak interpolation. Steady-state amplitudes use the rectangular FFT peak.
- VibES applies the same local tracking, edge consistency and [profile recovery](../methods/vibes_profile_recovery.py) tests. EC-Line-SHM uses a matrix pencil for frequency and harmonic fitting for steady amplitude.
- 3DFIT estimates the edge normal by PCA, computes a nonuniform spectrum of projected positions and refines candidate solutions. The rod and loudspeaker include a coarse search and a period consistency check for competing harmonics. The beam tries several initial decay rates at each spectral peak. Both real experiments use time weights in the final fit. The simulations use equal weights.

## Simulated rod

[design.py](design.py) generates the illustrative 30 ms center-column view in Fig. 2(a) with a 100 Hz rod, 5 px peak amplitude and a Gaussian edge blur of 1 px. The separate `rod_preview.png` uses the quantitative rod generator for Fig. 3(b). With real data, [real_event_views.py](real_event_views.py) also plots the 300 Hz loudspeaker and beam traces and a separate 200 Hz example.

[rod_generator.py](simulation/rod_generator.py) renders grayscale frames of a vertically vibrating rod and interpolates threshold crossings of log brightness. In Figs. 3–5 the rod is 48 px thick. The region x = [16, 112), y = [0, 48) isolates its upper edge. Both polarities are retained. Each trial uses the same selected events for all six estimators. The Fig. 3 brightness step fraction is 0.25. Figs. 4 and 5 use 0.15.

### Fig. 3. Frequency and amplitude accuracy

- [Frequency sweep](simulation/sweep.py) uses 20, 30, 40, 50, 70, 100, 150 Hz and 200 through 1000 Hz in 100 Hz steps. Each 0.20 s record has a peak amplitude of 5 px. Eight start phases are evaluated per frequency. GPE and ETVM use log-parabolic interpolation at the FFT peak. ECT uses continuous spectral peak refinement. The horizontal axis is logarithmic.
- [Amplitude sweep](simulation/run_accuracy.py) uses 100 Hz over 0.10 s and eight starting positions per amplitude. Fig. 3(b) covers 2–20 px in 1 px steps. All six methods use a fixed phase and the same eight initial positions. GPE and ECT use 1 ms windows. For trajectory-based FFT amplitude readout the evaluation interval is 0.01–0.09 s.
- GPE and ECT use frequency-dependent windows for the frequency sweep and for Table 2. The cutoffs are based on the prescribed frequency.

| Frequency (Hz) | Window (ms) |
|---|---:|
| 20 ≤ f < 100 | 1.0 |
| 100 ≤ f < 600 | 0.25 |
| 600 ≤ f < 1000 | 0.125 |
| 1000 | 0.10 |

### Figs. 4 and 5. Density and background noise

The motion is 100 Hz and 5 px over 0.10 s. Both experiments use 0.5 ms windows with a minimum of three events for GPE and ECT. Each level uses 600 trials for both metrics, with four starting positions and 150 draws per position (seeds 200–349). All six estimators receive the same filtered events for each trial.

- [Density](simulation/effective_noise.py) uses nested subsets of 9,600 signal events at 30, 35, 40, 45, 50, 60, 80 and 100%. The horizontal axis gives the fraction selected before filtering.
- [Noise](simulation/run_rod_noise.py) starts with 9,600 signal events and adds independent background events at random positions and times. [Calibration](simulation/effective_noise.py) targets the ratio of retained noise to retained signal from 0% to 25% in steps of 2.5 percentage points. The plot uses the mean measured ratio at each level. All six methods returned both estimates in all 600 trials at each noise level.
- The common filter requires another event within 2 px horizontally, 1 px vertically and 50 microseconds. The 100% density and zero-noise inputs are identical for each position and seed.
- Both plots use per-method means over valid estimates in `summary.csv`. See `failures.csv` for missing results and `paired_summary.csv` for the subset with all six methods valid. In Fig. 4 VibES returned valid estimates for 8, 174 and 552 of 600 trials at 30%, 35% and 40% density, respectively.

### Table 1. Effect of the parameter estimator

[estimation.py](simulation/estimation.py) regenerates the 600 paired trials at each of 0%, 10% and 25% noise using the Fig. 5 generator, filter and seeds. Each GPE, ECT and ETVM trajectory is reconstructed once. Both estimators use all available samples of that 0.10 s trajectory for frequency and amplitude. The spectral methods retain their frequency estimates and measure amplitude at the peak of the same unpadded rectangular FFT. Each `+ Fit` variant estimates both parameters in a single sinusoidal fit with a constant offset. Fig. 5 retains its central 0.01–0.09 s interval for spectral amplitudes. The seventh row uses the unchanged 3DFIT estimate. The output includes all 12,600 estimates in `trials.csv` and the mean relative errors in `Table1.csv`.

## Loudspeaker

[loudspeaker.py](loudspeaker.py) reads positive events and applies [the recorded ROIs, references and start times](../configs/loudspeaker.json). The 200 Hz ROI is x = [860, 879), y = [340, 380), with a reference amplitude of 4.975 px. These configuration values are inputs to reproduction. The program does not reselect the ROI or recalibrate the amplitude reference.

- Fig. 6 uses 40 common starts for each of nine durations from 10 to 50 ms, in 5 ms steps. GPE and ECT use 0.25 ms windows.
- Fig. 7 uses the first 50 ms of the same 200 Hz recording. The six display curves share 1,000 time samples within their common support.
- Table 2 uses the first 50 ms of each of 16 recordings, spanning 20–1000 Hz. The minimum observed cycle count for VibES peak selection is 0.75 in this task and 1.5 in the duration experiment.

## XJTU-DV-Beam

[beam_experiment.py](beam_experiment.py) runs the same six estimators for Fig. 8 and Table 3. The representative trial is `Off_set1_trail3`. All 30 paired DV/LDV recordings enter Table 3. Impact detection is performed separately on the two signals. The analysis starts 0.20 s after impact and spans 1.00 s. The ROI is x = [600, 680), y = [20, 100). The longer Fig. 2(c) visualization is independent of this evaluation.

All six methods use every negative event in the selected interval, with no subsampling. [Beam settings](../configs/beam.json) include the ROI and LDV calibration. GPE and ECT use 0.5 ms windows. The LDV velocity is baseline corrected and integrated. A [damped sinusoid with a linear baseline](../methods/beam/xjtu_methods.py) gives the reference frequency, initial amplitude and decay coefficient.

The five comparison methods report their native frequency. A separate damped fit to each displacement trace estimates the initial amplitude and decay. This fit can refine frequency internally. Its frequency is recorded separately in `envelope_frequency_hz`. The LDV, GPE, ECT and ETVM fits use five additional frequency seeds, while VibES and EC-Line-SHM use seven. 3DFIT reports all three parameters from the time-weighted surface. Initial amplitude refers to the envelope at the common interval origin.

Each `cases/<trial>/` directory contains `relative_to_ldv.csv`, `curves.npz`, `surface.json` and `fit_diagnostics.json`. The beam task also writes `all_trials_method_metrics.csv` and `Table3.csv`.

## Metrics

Each relative error is 100 times the absolute difference divided by the magnitude of the reference. Plots average these errors over valid estimates. MAE and RMSE use individual trials in Hz, px and (for the beam) inverse seconds. Missing estimates are excluded by parameter and counts are retained. No error is replaced with zero.
