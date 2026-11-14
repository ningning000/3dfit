# Local data layout

Raw data are not distributed in this repository.  Place them locally using the
following structure; every path is ignored by Git except this README.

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

