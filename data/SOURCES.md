# Data sources

The replication uses four public input files. None of them is redistributed with this package; `download_data.py` fetches them and checks
every file against the SHA-256 listed here. All files were downloaded in December 2026 and their hashes are those of that download.

| File (under `data/raw/`) | Source URL | Bytes | SHA-256 |
|---|---|---|---|
| `jkp_all_countries/all_countries_all_factors_monthly_vw_cap.zip` | https://data.jkpfactors.com/public/%5Ball_countries%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip | 45,548,226 | `c0c68ebfc6122a3b1f6e937fa2e55a55dd869b822e70399a1ae689c054f90d8e` |
| `jkp_all_regions/all_regions_all_factors_monthly_vw_cap.zip` | https://data.jkpfactors.com/public/%5Ball_regions%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip | 5,198,181 | `e9c7f3149ad8f5ba1535e77d97435a92416a08574b6f55c5694170fcdf1c7038` |
| `jkp_factor_details/Factor Details.xlsx` | https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/Analysis/Factor%20Details.xlsx | 39,959 | `21d313570153b9f6bff3417e9134cf22bf873c94e529ace381770ad194745ce7` |
| `jkp_cluster_labels/Cluster Labels.csv` | https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/GlobalFactors/Cluster%20Labels.csv | 3,207 | `22c7fdd214218d1210ab9922efed59bf607538098cc06b6f2c5f326d2e6cf64b` |

Each zip holds a single CSV, which `download_data.py` unpacks and renames (no other change):

| File (under `data/extracted/`) | Member of the zip | Bytes | SHA-256 |
|---|---|---|---|
| `jkp_all_countries/factors_monthly_vw_cap.csv` | `[all_countries]_[all_factors]_[monthly]_[vw_cap].csv` | 191,517,509 | `d5e92bc956ab719b87e483f6cd24c80e34fd65b54efd8bc0d4194fa50d0951c0` |
| `jkp_all_regions/factors_monthly_vw_cap.csv` | `[all_regions]_[all_factors]_[monthly]_[vw_cap].csv` | 25,887,602 | `e12c7ea524be8f7d7ef8812c2259a5d86cdd1b36a4970454c75916e672079d1f` |

## What is used

* Monthly value-weighted (capped) returns of 153 characteristic-based long-short factors: the `usa` series from the country file and the
  `developed` (ex US), `emerging` and `frontier` series from the region file (columns `location`, `name`, `date`, `ret`; `ret` is already signed
  by the factor direction).
* `Factor Details.xlsx` (sheet `details`, rows with a non-empty `abr_jkp`): publication year (parsed from the `cite` column; two factors, `gp_atl1`
  and `cop_at`, have no parsable year and are set to 2013 and 2016 in `code/data.py`) and the original sample period.
* `Cluster Labels.csv`: the assignment of each factor to one of 13 themes.

## Licence and citation

The factor data are released under CC BY-NC 4.0 (non-commercial, attribution); the authors' code is MIT-licensed. Use of the data requires citing

Jensen, T. I., Kelly, B., and Pedersen, L. H. (2023), "Is There a Replication Crisis in Finance?", *Journal of Finance* 78(5), 2465-2518.

The code in this package is released under the licence stated in the top-level README.
