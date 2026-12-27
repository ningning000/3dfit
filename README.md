# 3DFIT

**Three-Dimensional Fitting for Event-Based Vibration Measurement**

[Quick start](#quick-start) · [Paper experiments](#paper-experiments) · [Data access](data/README.md) · [Methods and protocols](experiments/README.md)

3DFIT measures the vibration of an edge directly from the pixel coordinates and timestamps recorded by an event camera. As the edge moves, events along it trace a surface in $(x,y,t)$ space. Fitting this surface jointly determines the local edge orientation and the vibration frequency, amplitude, phase and decay coefficient.

![3DFIT workflow from raw events through region selection and surface fitting to vibration parameters](docs/3dfit-workflow.png)

The fit uses each event at its original timestamp. A nonuniform Fourier transform supplies candidate frequencies, and nonlinear optimization refines the edge geometry and motion together. The fitted model gives a continuous displacement curve along the edge normal.

## Quick start

Start in a Linux environment with Git and Python 3.10. The simulation example needs no camera recordings or external tracker.

```bash
git clone https://github.com/ningning000/3dfit.git
cd 3dfit
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py design
```

Open **`results/design/rod_preview.png`** to see the moving rod, the accumulated events and the event times along a single pixel column.

### Measure one simulated vibration

This example runs 3DFIT on one trial from Fig. 3(b). The rod oscillates at 100 Hz with a peak amplitude of 5 px. The estimator receives both event polarities from the upper edge over 0.10 s. The example prints the event count, frequency and peak amplitude.

```bash
PYTHONPATH=experiments/simulation python - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from run_accuracy import calculate

# Sweep, frequency (Hz), amplitude (px), duration (s), initial rod center (px)
case = ('amplitude', 100, 5, 0.10, 48.0)
with TemporaryDirectory() as tmp:
    stem = calculate(case, ['3DFIT'], {}, Path(tmp), 'both', 'reflect')
    fit = json.loads((Path(tmp) / stem / '3DFIT.json').read_text())

print(f"{fit['input_events']} events, {fit['frequency_hz']:.3f} Hz, {fit['amplitude_px']:.3f} px")
PY
```

```text
19200 events, 100.000 Hz, 5.000 px
```

## Paper experiments

### Reproduce MST Figures 3–8 and Tables 1–2

Install the [HASTE dependency](#haste-tracker) and prepare the [recordings](data/README.md).
For a checkout next to the data directory, run these commands from the repository root.

```bash
python run.py paper --data ../data --preflight
python run.py paper --data ../data --workers 2
```

The first command checks the data layout, decodes a sample in each HDF5 file and
builds a temporary HASTE adapter. It does not run a measurement. The second
command performs the same checks and starts an independent run in a new directory
under `results/paper/`. Use `--out PATH` to change this parent directory.
All six tasks start with empty output directories. The beam task produces both
Fig. 8 and Table 2 from the same set of 30 recordings.

After numerical verification, the run's `manuscript/` directory contains
`fig3` through `fig8` in PDF and PNG, `Table1.csv` and `Table2.csv` to three
decimal places, and LaTeX table rows. Full-precision estimates and diagnostics
remain in the task directories. If a check fails, inspect the task outputs in
the printed run directory. Reference values in [tests/mst](tests/mst/) are used only by
the independent results checker. They never enter estimation or plotting.

### Run individual tasks

The experiments compare **3DFIT** with **GPE**, **ECT**, **ETVM**, the **VibES** motion estimator and **EC-Line-SHM**. The [method guide](experiments/README.md#method-implementations) links to each implementation and describes the adaptations used in this study.

| Paper | Experiment | Command | Requirements beyond Python |
|---|---|---|---|
| Fig. 2(a) | Simulated rod and event generation | `python run.py design` | None |
| Fig. 2(c) | Loudspeaker and beam event traces | `python run.py design --data data` | Both datasets |
| Fig. 3 | Frequency sweep from 20 to 1000 Hz and amplitude sweep from 2 to 20 px | `python run.py accuracy` | HASTE |
| Fig. 4 | Eight pre-filter densities from 30% to 100% | `python run.py density` | HASTE |
| Fig. 5 | Eleven post-filter noise ratios from 0% to 25% | `python run.py noise` | HASTE |
| Figs. 6–7 | Observation duration and displacement at 200 Hz | `python run.py duration` | Loudspeaker data and HASTE |
| Table 1 | First 50 ms of 16 recordings from 20 to 1000 Hz | `python run.py wideband` | Loudspeaker data and HASTE |
| Fig. 8 | Beam displacement after impact in `Off_set1_trail3` | `python run.py fig8` | Beam data and HASTE |
| Fig. 8 and Table 2 | All 30 beam trials against a laser Doppler vibrometer (LDV) | `python run.py beam` | Beam data and HASTE |

The design task generates the data views for Fig. 2. The workflow drawing, apparatus photograph and composite page layout are separate manuscript assets.

Each command writes to `results/<task>/`. Use `--data PATH` to point to recordings outside `data/`, `--out PATH` to select an output directory and `--workers N` to control parallelism. The density and noise experiments cache completed trials. Repeating the same command resumes an interrupted run when the code and settings are unchanged.

### HASTE tracker

The VibES implementation uses [HASTE](https://github.com/ialzugaray/haste) for feature tracking in all six-method experiments. On Ubuntu or Debian, install the build dependencies and check out the revision used in the paper.

```bash
sudo apt install git g++ pkg-config libeigen3-dev libopencv-dev libgoogle-glog-dev fonts-wqy-zenhei
git clone https://github.com/ialzugaray/haste.git external/haste
git -C external/haste checkout 06b2768c51f5e4f50d9f740f18b27849b0cb2df0
```

The runner compiles the [C++ tracker adapter](methods/track_haste.cpp) in a temporary directory. To use an existing checkout, set `HASTE_DIR` or pass `--haste-dir PATH`. VibES first attempts local tracking and applies the same profile recovery rule across datasets.

### Real recordings

Raw recordings are distributed separately. For a checkout next to the dataset directory, append `--data ../data` to each real-data command. See [data access and directory layout](data/README.md) for file names and access instructions.

- **Loudspeaker** — The HDF5 recordings require the Metavision ECF filter. If needed, set `HDF5_PLUGIN_PATH` to the directory containing `libH5Zecf.so`. The [recording configuration](configs/loudspeaker.json) specifies each region of interest, reference amplitude and temporal window.
- **XJTU-DV-Beam** — Keep the paired `DV/` and `LDV/` files and the supplied `Code/` reader together. The single-trial and batch commands use the [same six-method pipeline](experiments/beam_experiment.py) using all negative events in the ROI over 1.00 s starting 0.20 s after impact. The LDV reference comes from a damped sinusoid fitted to integrated velocity.

## Reference results

On the 200 Hz loudspeaker recording, 3DFIT measures two cycles in 10 ms. Across 40 start times, its mean relative errors are **0.57% for frequency** and **3.68% for amplitude**. The two evaluations below report mean absolute error (MAE) and root mean square error (RMSE) for 3DFIT.

| Dataset | Parameter | MAE | RMSE |
|---|---|---:|---:|
| Loudspeaker · 16 recordings | Frequency (Hz) | 0.303 | 0.530 |
| | Peak amplitude (px) | 0.123 | 0.156 |
| XJTU-DV-Beam · 30 recordings | Frequency (Hz) | 0.057 | 0.060 |
| | Initial amplitude (px) | 0.613 | 0.772 |
| | Decay coefficient (s⁻¹) | 0.047 | 0.062 |

For all six methods, see `results/wideband/Table1.csv` and `results/beam/Table2.csv` after running the corresponding commands. The [experimental protocols](experiments/README.md) document trial counts, event selection, amplitude definitions and error metrics.

## Verification

Run the unit tests without recordings. For completed experiments, pass the task names to the results checker. The results checker reads completed outputs without rerunning any estimator. It checks the trial counts, the shared clean baseline of Figs. 4–5, the Fig. 8 example and both tables at the precision reported in the MST manuscript.

```bash
python -m unittest discover -s tests
python tests/check_results.py accuracy density noise duration wideband beam
```
