# Local data layout

Raw data are not distributed in this repository.  Place them locally using the
following structure; every path is ignored by Git except this README.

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

```text
data/
  loudspeaker/
    11-2/
      11-2-20hz-2.hdf5
      11-2-30hz-2.hdf5
      ...
    11-7/
      11-7-100hz.hdf5
      ...
      11-7-1000hz.hdf5
  xjtu_beam/
    DV/                  30 event-camera .dat records
    LDV/                 30 paired LDV .txt records
    Code/                XJTU dataset DAT reader (utils/io)
```

The loudspeaker experiments use 16 records covering 20--1000 Hz.  The XJTU
experiment expects exactly 30 DV/LDV pairs.  The XJTU dataset's supplied
`Code/utils/io` reader must remain beside the data because the public scripts
use it to decode the DAT event format.
