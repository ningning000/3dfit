# Experiments

The subdirectories mirror the real-data experimental subsections in the
revised paper.  Each directory is self-contained at the experiment level: it
contains the runner, figure/table-generation code, and a short protocol note.
Canonical GPE, ECT, and 3DFIT estimators are imported from `methods/`; method
implementations are not copied into experiment folders.

`00_experimental_design` contains the code-generated event/ROI panel of the
experimental-platform figure.  The remaining numbered directories correspond
to Sections 4.2--4.6.

Generated data and figures are written beneath the repository-level
`results/` directory and are not committed.
