# Local data layout

Raw data are not distributed in this repository.  The default data directory is ignored by Git apart from its documentation and placeholder.

## Data access

### XJTU event-camera and LDV beam data

The beam experiment uses **XJTU-DV: Open-source Dynamic Vision Dataset for
Non-contact Vibration Measurement and Fault Diagnosis of Mechanical Systems**.
Information about obtaining this dataset is available from the following
publication:

Xiang Li, Shupeng Yu, Yaguo Lei, Naipeng Li, and Bin Yang, “Dynamic
Vision-Based Machinery Fault Diagnosis With Cross-Modality Feature
Alignment,” *IEEE/CAA Journal of Automatica Sinica*, vol. 11, no. 10,
pp. 2068–2081, 2024. [Paper and dataset information](https://www.ieee-jas.net/en/article/id/9f2a228e-0131-4345-b542-c9ea35dadf64).

After obtaining the dataset, retain its paired `DV`, `LDV`, and supplied
`Code` directories as shown below.

### Loudspeaker event data

The real event-camera recordings used for the 20–1000 Hz loudspeaker
experiments are available for academic reproduction upon request.  Please
contact the repository owner through GitHub to request access.  These data are
not committed to the public code repository because of their size.

## Expected local layout

Pass the parent of the recording directories to `--data`. The default is the repository's `data/` directory.

```text
data/
  11-2/
    11-2-20hz-2.hdf5
    11-2-30hz-2.hdf5
    ...
  11-7/
    11-7-200hz.hdf5
    11-7-300hz.hdf5
    ...
  XJTU-DV-Beam/
    DV/Off_set1_trail3.dat
    LDV/Off_set1_trail3.txt
    Code/utils/io/psee_loader.py
    ...
```

See [loudspeaker.json](../configs/loudspeaker.json) for all 16 relative file names, reference amplitudes and ROIs. Each HDF5 file must contain `CD/events` with x, y, polarity p and timestamp t in microseconds. The ECF filter must be installed and discoverable before h5py opens the recordings.

Keep the full XJTU reader and its supporting modules under `Code/`. The beam task requires 30 paired records. The runner normalizes the dataset's `_trai4` spelling to `_trail4` when matching names. The standalone Fig. 8 task uses `Off_set1_trail3`.
