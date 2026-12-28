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

[Download 3DFIT-Loudspeaker-v2.zip (48.45 MiB)](https://github.com/ningning000/3dfit/releases/download/data-v1/3DFIT-Loudspeaker-v2.zip)
from [release data-v1](https://github.com/ningning000/3dfit/releases/tag/data-v1).
The compact edition retains at least the first ten vibration cycles and the
first 50 ms of each of the 16 recordings (20–1000 Hz). The 200 Hz file retains
the first second to cover all 40 start times in the duration experiment.
See `recordings.csv` in the archive for exact time bounds and event counts.

Each retained interval preserves the full field of view, both polarities,
event order and original timestamps. The files use lossless HDF5 gzip
compression and omit camera indexes and external triggers. Standard `h5py`
can read them without the Metavision ECF plugin.

For a fresh checkout, save the ZIP in `data/`. From the repository root,
verify the archive, extract it and check the individual files on Linux.

```bash
(cd data && echo '7fd36b0ae889d72c46795bfd2fbfc4f388e3d1a0e3c5fc7a8a575abf3c1339e5  3DFIT-Loudspeaker-v2.zip' | sha256sum -c -)
unzip data/3DFIT-Loudspeaker-v2.zip -d data
(cd data && sha256sum -c SHA256SUMS)
```

#### Keeping both editions

Both editions use the same recording names. To keep the full recordings
intact, extract v2 into a new directory and pass it to the loudspeaker tasks.
Install [HASTE for VibES](../experiments/README.md#haste-setup-for-vibes) first.

```bash
unzip data/3DFIT-Loudspeaker-v2.zip -d ../data-compact
(cd ../data-compact && sha256sum -c SHA256SUMS)
python run.py duration --data ../data-compact
python run.py wideband --data ../data-compact
```

The original full-length files require the Metavision ECF filter.
If necessary, set `HDF5_PLUGIN_PATH` to the directory containing `libH5Zecf.so`
when reading those files.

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

See [loudspeaker.json](../configs/loudspeaker.json) for all 16 relative file names, reference amplitudes and ROIs. Each HDF5 file must contain `CD/events` with x, y, polarity p and timestamp t in microseconds.

Keep the full XJTU reader and its supporting modules under `Code/`. The beam task requires 30 paired records. The runner normalizes the dataset's `_trai4` spelling to `_trail4` when matching names. The standalone Fig. 8 task uses `Off_set1_trail3`.
