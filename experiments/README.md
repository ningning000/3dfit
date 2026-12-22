# Experimental protocols

Use [run.py](../run.py) from the repository root. The runner selects the paper settings, including options that differ between studies. The scripts under `simulation/` supply kernels and internal calculation steps. All ROIs use inclusive lower and exclusive upper bounds. Timestamps in the raw event arrays are in microseconds, and the fitted motion uses seconds.

## Method implementations

| Method | Main source files | Measurement |
|---|---|---|
| GPE | [shared kernels](../methods/methods_snapshot.py), [loudspeaker adapter](../methods/audio.py) | Gabor phase relative to the first usable frame |
| ECT | [shared kernels](../methods/methods_snapshot.py) | Event centroids over successive windows |
| ETVM | [topological reconstruction](../methods/etvm.py), [beam adapter](../methods/beam/fast_etvm.py) | Motion from event cluster centers |
| VibES | [motion estimator](../methods/vibes_loudspeaker.py), [track selection](../methods/rerun_vibes.py), [tracker](../methods/track_haste.cpp) | Local motion estimation followed by nonuniform spectral analysis and a sinusoidal fit |
| EC-Line-SHM | [edge measurements](../methods/run_test.py) | Edge line tracking on time surfaces and matrix pencil estimation |
| 3DFIT | [joint fit](../methods/methods_snapshot.py), [loudspeaker refinement](../methods/weighted_surface.py), [beam refinement](../methods/beam/refined_negative_3dfit.py) | Joint fit of local edge geometry and vibration parameters using event positions and timestamps |

The comparison methods are study implementations. VibES refers to the motion estimator only. The tracker uses an adapted HASTE search for edge motion. The simulation-specific interfaces are in [rod_measurements.py](simulation/rod_measurements.py). The beam worker uses its own [measurement adapters](../methods/beam/single_trial_cell_snapshot.py) and [topology code](../methods/beam/topology_snapshot.py).

## Simulated rod

[design.py](design.py) draws the Fig. 2(a) illustration using a Gaussian-blurred edge and also writes a preview from the quantitative generator. The schematic and its coordinate origin are independent of the measurements. With real data, [real_event_views.py](real_event_views.py) also plots the 300 Hz loudspeaker and beam traces and a separate 200 Hz example.

[rod_generator.py](simulation/rod_generator.py) renders grayscale frames of a vertically vibrating rod and interpolates threshold crossings of log brightness. In Figs. 3–5 the rod is 48 px thick. The region x = [16, 112), y = [0, 48) isolates its upper edge. Both polarities are retained. Each trial uses the same selected events for all six estimators. The Fig. 3 brightness step fraction is 0.25. Figs. 4 and 5 use 0.15.

### Fig. 3. Frequency and amplitude accuracy

- [Frequency sweep](simulation/sweep.py) uses 20, 30, 40, 50, 70, 100, 150 Hz and 200 through 1000 Hz in 100 Hz steps. Each 0.20 s record has a peak amplitude of 5 px. Eight start phases are evaluated per frequency. GPE, ECT and ETVM use continuous spectral peak refinement. The horizontal axis is logarithmic.
- [Amplitude sweep](simulation/run_accuracy.py) uses 100 Hz over 0.10 s and eight starting positions per amplitude. Fig. 3(b) displays 2–20 px. The raw sweep also retains the 1 px diagnostic. GPE and ECT use 1 ms windows. GPE uses reflected boundaries and [eight phase offsets](simulation/run_gpe_phase_repeats.py) per position. For trajectory-based FFT amplitude readout the evaluation interval is 0.01–0.09 s.
- GPE and ECT use frequency-dependent windows for the frequency sweep and for Table 1. The cutoffs are based on the prescribed frequency.

| Frequency (Hz) | Window (ms) |
|---|---:|
| 20 ≤ f < 100 | 1.0 |
| 100 ≤ f < 600 | 0.25 |
| 600 ≤ f < 1000 | 0.125 |
| 1000 | 0.10 |

### Figs. 4 and 5. Density and background noise

The motion is 100 Hz and 5 px over 0.10 s. Both experiments use 0.5 ms windows with a minimum of three events for GPE and ECT. The VibES variant uses a fixed 71 px event profile with 0.5 ms packets to obtain the trajectory.

- [Density](simulation/run_rod_density.py) uses nested subsets with 2,400 events at 100%. Levels are 20, 25, 30, 40, 50, 60, 70, 80, 90 and 100%. Four initial positions and 40 random draws per position give 160 trials per level. ETVM uses a harmonic fit for amplitude.
- [Noise generation](simulation/run_rod_noise.py) starts from 9,600 signal events. Independent background events are uniform in time and over the edge strip. An event needs at least one other event within 2 px horizontally, 1 px vertically and 50 microseconds. [Noise calibration](simulation/effective_noise.py) adjusts the injection count to target the **retained** background count divided by the retained signal count, from 0% to 25% in 2.5 percentage point steps. The plots use measured ratios. ECT uses a Hann window for its frequency readout. ETVM uses the FFT amplitude readout.
- Fig. 5(a) uses 600 trials per level (four positions and seeds 200–349). Fig. 5(b) uses 40 trials per level (the same four positions and seeds 200–209). Use `summary.csv` for Fig. 5(a) and `amplitude_summary.csv` for Fig. 5(b). Density and noise therefore have distinct clean baselines.

## Loudspeaker

[loudspeaker.py](loudspeaker.py) reads positive events and applies [the recorded ROIs, references and start times](../configs/loudspeaker.json). The 200 Hz ROI is x = [860, 879), y = [340, 380), with a reference amplitude of 4.975 px. These configuration values are inputs to reproduction. The program does not reselect the ROI or recalibrate the amplitude reference.

- Fig. 6 uses 40 common starts for each of nine durations from 10 to 50 ms, in 5 ms steps. GPE and ECT use 0.25 ms windows.
- Fig. 7 uses the first 50 ms of the same 200 Hz recording. The six display curves share 1,000 time samples within their common support.
- Table 1 uses the first 50 ms of each of 16 recordings, spanning 20–1000 Hz. The minimum observed cycle count for VibES peak selection is 0.75 in this task and 1.5 in the duration experiment.

## XJTU-DV-Beam

[beam_experiment.py](beam_experiment.py) runs the same six estimators for Fig. 8 and Table 2. The representative trial is `Off_set1_trail3`. All 30 paired DV/LDV recordings enter Table 2. Impact detection is performed separately on the two signals. The analysis starts 0.05 s after impact and spans 1.5 s. The ROI is x = [600, 680), y = [20, 100).

The five comparison methods use positive events. GPE and ECT use 0.5 ms windows. ETVM uses the [fixed beam parameters](../configs/beam.json). The beam 3DFIT pipeline uses negative events, multiple starting values and a final fit with temporal weights. It reports the fitted frequency, initial amplitude and decay coefficient. The calibrated LDV displacement provides the reference. Initial amplitude is the envelope at the start of the analysis interval.

The final estimates are in `cases/<trial>/relative_to_ldv.csv`. Each `curves.npz` contains the final six curves and the LDV trace. Missing trajectory endpoints remain missing when the track ends before the LDV grid. The `_intermediate/` folder contains preprocessing output and the preliminary fit used for the direction convention. Use only the final CSV files for evaluation.

## Metrics

Each relative error is 100 times the absolute difference divided by the magnitude of the reference. Plots average these errors over valid estimates. MAE and RMSE use individual trials in Hz, px and (for the beam) inverse seconds. Missing estimates are excluded by parameter and counts are retained. No error is replaced with zero.
