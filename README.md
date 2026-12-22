# 3DFIT for event-based vibration measurement

3DFIT fits a continuous surface to asynchronous edge events in space and time. The model jointly estimates local edge geometry and vibration parameters. This repository contains the six-method experiments for the revised paper, including simulations, loudspeaker recordings and impact tests on a beam.

## Quick start

Run from the repository root on Linux. Python 3.10 is a suitable target for the pinned numerical stack. The first example generates a rod illustration and a preview of grayscale frames and events without external recordings or a C++ tracker.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --list
python run.py design
python -m unittest discover -s tests
```

### Tracker and real recordings

The accuracy, duration, wideband and beam experiments compile an adapter for [HASTE](https://github.com/ialzugaray/haste) in a temporary directory. Install Git, GNU C++17, pkg-config, Eigen3 and OpenCV 4 development headers. On Debian/Ubuntu the relevant packages are `git g++ pkg-config libeigen3-dev libopencv-dev libgoogle-glog-dev`. Keep the following checkout at the specified revision.

```bash
git clone https://github.com/ialzugaray/haste.git external/haste
git -C external/haste checkout 06b2768c51f5e4f50d9f740f18b27849b0cb2df0
```

An existing checkout can be selected with `--haste-dir PATH` or `HASTE_DIR`. The build adapts a temporary copy of the headers to the patch sizes used for edge tracking. The upstream checkout remains unchanged.

See [data access and directory layout](data/README.md) for the required recordings. Set `HDF5_PLUGIN_PATH` to the directory containing the Metavision ECF filter (typically `libH5Zecf.so`) if it differs from `/usr/local/lib/hdf5/plugin`. Keep the supplied XJTU DAT reader with the beam data.

## Reproducing the experiments

| Paper output | Command | Main output under `results/<task>/` |
|---|---|---|
| Fig. 2(a) and raw traces for Fig. 2(c) | `python run.py design --data data` | Simulation schematic, rod preview, loudspeaker and beam traces |
| Fig. 3 | `python run.py accuracy --workers 4` | Frequency and amplitude sweeps, phase repeats and plots |
| Fig. 4 | `python run.py density --workers 4` | Nested density subsets, trial errors and plots |
| Fig. 5 | `python run.py noise --workers 4` | Filtered noise trials, separate panel summaries and plots |
| Figs. 6 and 7 | `python run.py duration --data data --workers 4` | `duration_summary.csv`, `Fig7_curves.npz` and plots |
| Table 1 | `python run.py wideband --data data --workers 4` | `trials.csv` and `Table1.csv` |
| Fig. 8 only | `python run.py fig8 --data data` | Displacement plot and per-method LDV errors |
| Fig. 8 and Table 2 | `python run.py beam --data data --workers 2` | Representative plot, `all_trials_method_metrics.csv` and `Table2.csv` |

Run a single task at a time. `--out PATH` replaces that task's output directory. Use distinct directories for different tasks. The noise experiment has 6,600 trials and can take substantially longer than the other simulations. The density and noise runners cache individual trials by protocol and source hash. Repeating the same command reuses completed trials. Beam processing is memory intensive, so begin with one or two workers. Use only trusted local data and caches.

The paper's workflow drawing, apparatus photograph and final composite layout are outside the numerical pipelines. The quantitative experiments are independent of the original notebooks and manuscript directories. [Protocol notes](experiments/README.md) explain the estimator settings, simulation generator, aggregation and file locations.

## Checking results

After running the experiments, check the generated results against the reported table precision and the trial counts. Specify the task folders that have been computed.

```bash
python tests/check_results.py duration wideband fig8
python tests/check_results.py accuracy density noise beam
```

The checks read the outputs without altering them. Measurement code never reads the expected values in the tests. Raw recordings, tracker sources, compiled binaries, caches and generated results are excluded from version control.
