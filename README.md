# 3DFIT reproducibility repository

This repository contains the method implementations and real-data experiment
pipelines used in the revised 3DFIT paper.  Raw event data and generated
results are intentionally excluded.

3DFIT operates directly on asynchronous events and fits a continuous,
parameterized damped-oscillatory surface.  GPE and ECT are retained as the two
window-based comparison methods.

## Layout

```text
methods/
  gpe/                 GPE implementation and XJTU adapter
  ect/                 ECT implementation and XJTU adapter
  three_dfit/          3DFIT implementation and XJTU adapter
  common.py            immutable configuration and shared spectral utilities
  experiment.py        common three-method interface
experiments/
  00_experimental_design/  XJTU platform/ROI figure-generation code
  01_temporal_window/  20--1000 Hz loudspeaker temporal-window study
  02_event_sparsity/   200 Hz, 0--20 ms real-event thinning study
  03_frequency_initialization/  300 Hz initialization capture-range study
  04_xjtu_beam_ldv/    30 paired XJTU event-camera/LDV records
  05_runtime/          runtime benchmark on both real datasets
configs/
  loudspeaker/         loudspeaker experiment configurations
  xjtu_beam/           XJTU beam configurations
data/                   empty placeholder; local data are ignored by Git
results/                empty placeholder; generated outputs are ignored by Git
```

Each experiment directory contains both the numerical pipeline and the code
that creates its paper figures or tables.  Every run writes numerical plotting
data next to the generated figures so that the visualization can be audited.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

FINUFFT is used for the nonuniform-frequency initialization.  If it is not
available, the loudspeaker implementation falls back to a SciPy-based path;
the XJTU adapter has a direct nonuniform-DFT fallback that is considerably
slower.

## Data placement

See [data/README.md](data/README.md).  The configuration files contain only
repository-relative paths.  No raw data are committed.

### Data access

The beam validation uses **XJTU-DV: Open-source Dynamic Vision Dataset for
Non-contact Vibration Measurement and Fault Diagnosis of Mechanical Systems**.
The XJTU event-camera/LDV data can be requested or accessed by following the
dataset information associated with:

Xiang Li, Shupeng Yu, Yaguo Lei, Naipeng Li, and Bin Yang, “Dynamic
Vision-Based Machinery Fault Diagnosis With Cross-Modality Feature
Alignment,” *IEEE/CAA Journal of Automatica Sinica*, vol. 11, no. 10,
pp. 2068–2081, 2024. [Paper and dataset information](https://www.ieee-jas.net/en/article/id/9f2a228e-0131-4345-b542-c9ea35dadf64).

The real loudspeaker event recordings used in the 20–1000 Hz experiments are
not hosted in this repository.  To request access for academic reproduction,
please contact the repository owner through GitHub.

## Running an experiment

List the available experiments:

```bash
python run.py --list
```

Run one experiment with its default configuration and output location:

```bash
python run.py temporal-window
python run.py event-sparsity
python run.py frequency-initialization
python run.py xjtu-beam
python run.py runtime
```

The default output root is `results/`.  Individual scripts also expose their
own command-line options where applicable; refer to each experiment README.

## Method-output contract

For GPE and ECT, the reported frequency is obtained from the reconstructed
windowed displacement signal.  For 3DFIT, the reported frequency is the
continuous nonlinear-fit result, not a later FFT-bin peak.  Plotting code uses
that same value for annotations, while retaining the sampled spectrum peak as
diagnostic metadata.
