# MST numerical reference values

These regression fixtures are taken from the numeric series used to plot the MST figures.
Only tests/check_results.py reads them. The experiment tasks generate measurements from
simulated or recorded events without consulting these files.

- Figs. 3–6 contain all six relative error curves, in percent. The x values are
  frequency (Hz), amplitude (px), event density (%), measured noise ratio (%) or duration (s).
- Figs. 7–8 contain 41 checkpoints on each display grid, in pixels. The final
  VibES value in Fig. 8 is empty because its track stops before the last LDV sample.
- Tables 1–3 are checked against the manuscript to three decimal places. When
  both `noise` and `estimation` are checked, each Table 1 trial must also match
  its Fig. 5 event digest, the four original frequency estimates and the 3DFIT
  amplitude. Table 1 uses the full trajectory for spectral amplitudes, whereas
  Fig. 5 uses the central 0.01–0.09 s interval.

Numerical checks allow 0.0005 percentage points on error curves and 0.001 px
on displacement checkpoints. The 20 Hz Fig. 3(a) and GPE Fig. 5(a) cases also
retain tighter frequency checks. A failed comparison leaves the computed values unchanged.
