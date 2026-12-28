# 3DFIT

**Three-Dimensional Fitting for Event-Based Vibration Measurement**

[Quick start](#quick-start) · [Paper experiments](#paper-experiments) · [Data access](#data-access) · [Methods and protocols](experiments/README.md)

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

The experiments compare **3DFIT** with **GPE**, **ECT**, **ETVM**, the **VibES** motion estimator and **EC-Line-SHM**. The [method guide](experiments/README.md#method-implementations) links to each implementation and describes the adaptations used in this study.

| Paper | Experiment | Command |
|---|---|---|
| Fig. 2(a) | Simulated rod and event generation | `python run.py design` |
| Fig. 2(c) | Loudspeaker and beam event traces | `python run.py design --data data` |
| Fig. 3 | Frequency sweep from 20 to 1000 Hz and amplitude sweep from 2 to 20 px | `python run.py accuracy` |
| Fig. 4 | Eight pre-filter densities from 30% to 100% | `python run.py density` |
| Fig. 5 | Eleven post-filter noise ratios from 0% to 25% | `python run.py noise` |
| Table 1 | Spectral estimates and continuous sinusoidal fits at 0%, 10% and 25% noise | `python run.py estimation` |
| Figs. 6–7 | Observation duration and displacement at 200 Hz | `python run.py duration` |
| Table 2 | First 50 ms of 16 recordings from 20 to 1000 Hz | `python run.py wideband` |
| Fig. 8 | Beam displacement after impact in `Off_set1_trail3` | `python run.py fig8` |
| Fig. 8 and Table 3 | All 30 beam trials against a laser Doppler vibrometer (LDV) | `python run.py beam` |

The design task generates Fig. 2(a) and the individual event views for Fig. 2(c). The workflow diagram, apparatus photograph and assembled Fig. 2(c) are [fixed illustrations](docs/panels/).

Each command writes to `results/<task>/`. Use `--data PATH` to point to recordings outside `data/`, `--out PATH` to select an output directory and `--workers N` to control parallelism. The density and noise experiments cache completed trials. Repeating the same command resumes an interrupted run when the code and settings are unchanged.

## Data access

The simulation commands generate their own events. To run the two real-data experiments, follow the steps below from the repository root.

### Loudspeaker recordings

[Download 3DFIT-Loudspeaker-v2.zip (48.45 MiB)](https://github.com/ningning000/3dfit/releases/download/data-v1/3DFIT-Loudspeaker-v2.zip) · [Release page](https://github.com/ningning000/3dfit/releases/tag/data-v1) · [SHA-256 and file details](data/README.md#loudspeaker-event-data)

The compact dataset contains the portions of all 16 recordings (20–1000 Hz) needed for the loudspeaker view in Fig. 2(c), Figs. 6–7 and Table 2. It preserves every event within the retained intervals. Standard `h5py` reads these files without the Metavision ECF plugin.

For a fresh checkout, save the ZIP in `data/` and run the following commands from the repository root. If you already have the full recordings, [extract v2 separately](data/README.md#keeping-both-editions) to avoid overwriting them.

```bash
unzip data/3DFIT-Loudspeaker-v2.zip -d data
(cd data && sha256sum -c SHA256SUMS)
```

The [recording configuration](configs/loudspeaker.json) lists the file names, regions of interest, reference amplitudes and time windows.

### XJTU-DV-Beam recordings

1. Open the [original authors’ XJTU-DV download page](https://gr.xjtu.edu.cn/lixiang/zh_CN/zdylm/1074001/list/index.htm). Under **Downloads**, choose Google Drive, Baidu Netdisk (code `6vkd`) or Tencent Weiyun and download the **XJTU-DV-Beam** subset.
2. Extract the subset into `data/XJTU-DV-Beam/`. Keep all 30 paired event-camera and laser Doppler vibrometer recordings in `DV/` and `LDV/`, together with the original `Code/` reader. Preserve the original file names.
3. Check the [expected directory layout and dataset citation](data/README.md). The example in Fig. 8 uses `Off_set1_trail3` from this subset.

### Reproduce the paper

Install [HASTE for VibES](experiments/README.md#haste-setup-for-vibes) before running the six-method comparisons. The first command checks that the recordings are accessible, the HDF5 events can be read and the tracker compiles. The second runs the experiments and checks the numerical results.

```bash
python run.py paper --preflight --data data
python run.py paper --data data --workers 4
```

If the dataset directory is next to the repository, replace `--data data` with `--data ../data`. Each full run writes to a new directory under `results/paper/`. Its `manuscript/` folder contains the figures, three CSV tables and the corresponding LaTeX rows.

## Reference results

On the 200 Hz loudspeaker recording, 3DFIT measures two cycles in 10 ms. Across 40 start times, its mean relative errors are **0.57% for frequency** and **3.68% for amplitude**. The two evaluations below report mean absolute error (MAE) and root mean square error (RMSE) for 3DFIT.

| Dataset | Parameter | MAE | RMSE |
|---|---|---:|---:|
| Loudspeaker · 16 recordings | Frequency (Hz) | 0.303 | 0.530 |
| | Peak amplitude (px) | 0.123 | 0.156 |
| XJTU-DV-Beam · 30 recordings | Frequency (Hz) | 0.057 | 0.060 |
| | Initial amplitude (px) | 0.613 | 0.772 |
| | Decay coefficient (s⁻¹) | 0.047 | 0.062 |

For the paired comparison in Table 1, see `results/estimation/Table1.csv`. For all six methods, see `results/wideband/Table2.csv` and `results/beam/Table3.csv` after running the corresponding commands. The [experimental protocols](experiments/README.md) document trial counts, event selection, amplitude definitions and error metrics.

## Verification

Run the unit tests without recordings. For completed experiments, pass the task names to the results checker. The results checker reads completed outputs without rerunning any estimator. It checks the trial counts, the shared clean baseline of Figs. 4–5, the Fig. 8 example and all three tables at the precision reported in the MST manuscript.

```bash
python -m unittest discover -s tests
python tests/check_results.py accuracy density noise estimation duration wideband beam
```
