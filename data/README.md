# Local data layout

The loudspeaker recordings are available as a GitHub release. Obtain the beam recordings separately from XJTU-DV. Git ignores downloaded files in this directory.

## Data access

### XJTU event-camera and LDV beam data

The beam experiment uses **XJTU-DV: Open-source Dynamic Vision Dataset for
Non-contact Vibration Measurement and Fault Diagnosis of Mechanical Systems**.
The dataset is described by Li, X., Yu, S., Chen, X., Lei, Y., Yang, B., and Li, N.
(2026), [Chinese Journal of Mechanical Engineering, 39, 100163](https://doi.org/10.1016/j.cjme.2025.100163).

On the [original authors’ download page](https://gr.xjtu.edu.cn/lixiang/zh_CN/zdylm/1074001/list/index.htm),
select a mirror under **Downloads** and obtain **XJTU-DV-Beam**. For Baidu Netdisk
use extraction code `6vkd`. Keep `DV/`, `LDV/` and the full `Code/` reader directly
under `data/XJTU-DV-Beam/` as shown below.

### Loudspeaker event data

[Download the loudspeaker dataset (ZIP, 676 MB)](https://github.com/ningning000/3dfit/releases/download/data-v1/3DFIT-Loudspeaker.zip)
from [release data-v1](https://github.com/ningning000/3dfit/releases/tag/data-v1).
The archive contains 16 HDF5 recordings spanning 20–1000 Hz, a copy of
`loudspeaker.json`, a README and file checksums.

The SHA-256 digest of the release archive is
`88a459aa742e99b50a86b0136ab599d6f70a5f6cf78dc99005e78bb79d000914`.
The release omits the camera serial number and acquisition date. Its event
streams, timestamps and indexes match the experimental files. Use the current
repository checkout for the table numbering and the additional simulation in
Table 1. The link inside the archive points to the code at release time.

Extract the ZIP directly into this directory so that the recordings are in
`data/11-2/` and `data/11-7/`. To verify all 16 recordings on Linux, run
`sha256sum -c SHA256SUMS` from this directory.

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
