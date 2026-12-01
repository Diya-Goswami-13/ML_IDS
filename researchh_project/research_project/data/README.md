# Data
## NSL-KDD (executed in this project)
`scripts/download_data.sh` fetches `KDDTrain+.txt` (125,973 rows) and `KDDTest+.txt` (22,544 rows) from a public GitHub mirror
(`defcom17/NSL_KDD`) and verifies SHA-256 against `CHECKSUMS.sha256`. Original source: Canadian Institute for Cybersecurity, UNB
(https://www.unb.ca/cic/datasets/nsl.html) — the UNB host was not reachable from the build sandbox, so the mirror was used.
Format: 41 features + attack name + difficulty score. Label mapping: `normal`→0, every other name→1; attack names are mapped to
DoS/Probe/R2L/U2R in `src/data_loading.py`.
## CICIDS2017 (loader implemented, NOT executed here)
Download the `MachineLearningCVE` CSVs from https://www.unb.ca/cic/datasets/ids-2017.html into `data/cicids2017/`. The loader strips header
whitespace, reads latin-1, drops identifier columns and the duplicated `Fwd Header Length.1`, converts ±inf to NaN, derives `y`, `family`
and `capture_day`. Known dataset defects (Engelen et al., 2021) mean results on it should be treated with caution; a chronological or
capture-day split must be defined before use — NSL-KDD and CICIDS2017 have incompatible schemas and must be evaluated independently.
