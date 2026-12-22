# Replication package: "How Many Factor Premia Survive Publication?"

Author: Qinming Zhang (School of Statistics, University of International Business and Economics, Beijing, China; 202301412021@uibe.edu.cn).
Repository: https://github.com/zhangevrieveri-create/factor-survival

This package reproduces every table, figure and headline number of the paper from the public factor data of Jensen, Kelly and Pedersen (2023).
The paper's method is called FLOOR (factor lower bounds for out-of-sample replication). Some code identifiers keep older names; the table in
Section 7 translates them.

## 1. Contents

```
README.md             this file
requirements.txt      Python package versions
run_all.sh            one command that runs everything (quick, full, or on pseudo data)
data/
  download_data.py    download the four input files, check SHA-256, unpack (--verify-only checks files already in place)
  SOURCES.md          URL, size, SHA-256 and licence of every input file
  make_pseudo_data.py synthetic stand-in data with the same file layout (no real return is used)
code/                 all programs (see Section 4); compare_expected.py checks results against expected/
results/              programs write their numerical results here (results/real, results/sim, results/tstat_inputs)
output/tables/        the .tex tables;  output/figures/  the figures (PDF, SVG, PNG, TIFF)
expected/             the numbers behind the paper, for comparison: real/ (real-data results), sim/ (simulation summaries, figure and table numbers),
                      tables/ (the five .tex tables). The per-replication simulation files (rep_*.csv.gz) are not included; they are regenerated.
```

## 2. Environment

* Python 3.12.1 with numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, openpyxl 3.1.5 (`pip install -r requirements.txt`).
  Bit-for-bit agreement of the output was verified with these versions only; other versions have not been tested.
* Linux; the paper's runs used a 16-core machine with 10 GB of memory. Every program is single-threaded (the scripts set `OMP_NUM_THREADS=1`
  and `OPENBLAS_NUM_THREADS=1`); parallelism is only between independent programs. Peak memory is about 1 GB per process.
* The Gaussian-copula theme p-value uses scipy's `multivariate_normal.cdf` (a quasi-Monte-Carlo routine with an unseeded random state). It is used only in
  a robustness column (`TH|gauss`, `p_gauss_r*`) that the paper does not report; those entries can differ in the sixth decimal between runs. Everything else is
  deterministic given the seeds.

## 3. Data

The paper uses four public files (value-weighted monthly returns of 153 long-short factors for the US, developed ex US, emerging and frontier markets,
the factor description table and the theme labels). They are not redistributed. To obtain and check them:

```
python data/download_data.py                  # downloads into data/raw, checks SHA-256, unpacks into data/extracted
python data/download_data.py --verify-only    # only checks files already in place
```

`data/SOURCES.md` lists URL, size, SHA-256 and licence. The data are released under CC BY-NC 4.0; **use requires citing** Jensen, Kelly and Pedersen (2023),
"Is There a Replication Crisis in Finance?", *Journal of Finance* 78(5), 2465-2518.
If the download location changes, place the files under `data/raw` and `data/extracted` with the names in `SOURCES.md`; a file that fails the hash check should not be used.
Set `FLOOR_DATA=/path/to/dir` to keep the data elsewhere (the directory must contain `raw/` and `extracted/`).

**Pseudo-data mode.** `./run_all.sh quick --pseudo` generates synthetic files with the same layout (70 invented factors, 5 themes, heavy-tailed correlated
returns with gaps) into `data_pseudo/` and runs the whole pipeline on them, writing to `pseudo_run/`. It shows that the pipeline runs end to end;
the numbers are unrelated to the paper's, and the checks that hold only for the real data (e.g. 559 cells, 63 certified cells) are skipped.

## 4. Running

```
./run_all.sh quick           # about 6 minutes with 4 jobs: all steps, few replications; numbers differ from the paper
./run_all.sh full            # the paper's replication counts; 55 minutes with --jobs 5 (about 3.5 CPU-hours)
./run_all.sh quick --pseudo  # synthetic data
```

Options: `--jobs N` (parallel processes, default 4, at most 6); environment variable `PYTHON` selects the interpreter. All processes run with `nice -n 10`.
After `full` on the real data the script calls `code/compare_expected.py`, which compares every result with `expected/` (CSV byte-identical; JSON
identical except run-time fields; see its docstring). Logs are in `logs/`.

The steps and the programs behind them (all in `code/`, run from that directory; each program reads `data/` and writes to `results/`):

| Step | Program | What it does | Time (one process) |
|---|---|---|---|
| 1a | `build_tstat_inputs.py` | post-publication cells, their Newey-West t, correlation matrix R (inputs of the t-statistic design) | seconds |
| 1b | `calibrate_tstat_thresholds.py` | thresholds of the t-statistic design (50,000 draws), seed 20261202 | seconds |
| 2a | `real_cells.py` | `cells.csv`: the 559 post-publication and the post-sample cells with single-cell p-values | seconds |
| 2b | `real_v45.py` | cell-, factor- and theme-level Simes/Holm bounds and theme breadth (`*_v4.csv`), seed 20261202+1200 | ~1.5 min |
| 2c | `real_v7.py` | FLOOR on the real data: calibration (400,000 Gaussian draws), bounds for k0 = 1,2,3,5,10, theme layer, top-k and post-hoc sets; seed 20261202+1600 | ~1 min |
| 2d | `robust_bw_v7.py` | bandwidth robustness (ell = 6, 12, 24) | ~3 min |
| 2e | `m2_real_v7.py` | the "regions as independent studies" rule on the real data | seconds |
| 3a | `run_sim.py --dgp A ...` | t-statistic design, scenarios S0-S7, 1,000 replications each | ~5 min |
| 3b | `run_sim.py --dgp B --pmode V6 ...` | resampled-returns design, scenarios S0, S1, S5, S6, 500 replications each, 50,000 draws per calibration | ~30 min per scenario |
| 3c | `run_sim.py --dgp B --pmode V1 ...` | the same design with Newey-West normal p-values (global null, 500 replications) | ~7 min |
| 3d | `run_sim.py ... --seed 20270001 --tag fresh` | global null of the resampled design with a new seed (500 replications) | ~25 min |
| 3e | `scale_diag.py` (five batches) | false-certification rates on global-null panels for Figure 1(a) | 10-20 min each |
| 4 | `full2_summary.py`, `null0_summary.py`, `fresh_seed_summary.py` | error-rate and bound summaries from the replication files | seconds |
| 5 | `make_tables_v7.py`, `make_paper_figs_v7.py` | tables and figures | ~1 min |

The exact command lines of step 3 are in `run_all.sh` (variable `RA`, `RB`, ... hold the counts of the `full` mode). Seeds: replication `b` of a batch uses
seed `20261203 + b` (the fresh batch `20270001 + b`); the Gaussian calibration of the t-statistic design uses 424243, the theme draws of that design 424242;
`scale_diag.py` uses 20261220 (one random stream per batch). Every seed is a default or a command-line argument in the code.

## 5. Where the paper's tables, figures and numbers come from

| Item in the paper | Produced by | File |
|---|---|---|
| Table `tab_sim_design` (simulation designs) | `make_tables_v7.py` | `output/tables/tab_sim_design_v7.tex` |
| Table `tab_sim_level` (error rates) | `make_tables_v7.py` from `full2_summary.json`, `null0_summary.json` | `output/tables/tab_sim_level_v7.tex` |
| Table `tab_data_regions` (cells by region and certified counts) | `make_tables_v7.py` from the real-data results | `output/tables/tab_data_regions_v7.tex` |
| Table `tab_robust` (robustness) | `make_tables_v7.py` from `bme_bounds_v7.csv`, `bw_robust_v7.csv`, `theme_breadth_v7.csv` | `output/tables/tab_robust_v7.tex` |
| Table `tab_sim_k0` (choice of k0, supplementary) | `make_tables_v7.py` from `full2_summary.json`, `null0_summary.json`, `fresh_seed_summary.json` | `output/tables/tab_sim_k0_v7.tex` |
| Numbers printed in the tables | same scripts | `output/tables/table_numbers_v7.json` |
| Figure 1 (false certification under global nulls) | `make_paper_figs_v7.py` from `scale_diag_*.json`, `full2_summary.json` | `output/figures/fig1_level_global_null.*` |
| Figure 2 (cost of assuming independent regions) | same, from `full2_summary.json`, `null0_summary.json` | `fig2_independence_assumption.*` |
| Figure 3 (true signals certified) | same | `fig3_power.*` |
| Figure 4 (t-statistics by region and certified cells) | same, from the real data and `v7_calibration.json` | `fig4_cells_by_region.*` |
| Figure 5 (threshold curves) | same | `fig5_threshold_curves.*` |
| Figure 6 (post-hoc selections) | same, from `topk_v7.csv`, `posthoc_v7.csv` | `fig6_posthoc.*` |
| Figure 7 (breadth of themes and factors) | same, from `theme_breadth_v7.csv`, `bme_bounds_v7.csv` | `fig7_breadth.*` |
| Numbers behind the figures | same | `output/figures/fig_numbers_v7.json` |
| Main real-data numbers: 63 certified cells (34 outside the US), factor-level bounds, FLOOR by region and k0 | `real_v7.py` | `results/real/bme_bounds_v7.csv` (`kmin` = k0; `layer` = cell or factor; `r` = number of regions) |
| Simes (11) and Holm (6) cell counts; Simes/Holm factor counts (8 and 6) | `real_v45.py` | `results/real/cell_bounds_v4.csv`, `factor_bounds_v4.csv` |
| Cell counts and single-cell p-values (559 cells, 139 with p <= 0.05) | `real_cells.py` | `results/real/cells.csv` |
| Theme breadth | `real_v7.py` | `results/real/theme_breadth_v7.csv` |
| Calibrated thresholds | `real_v7.py` | `results/real/v7_calibration.json` |
| Top-k and post-hoc sets | `real_v7.py` | `results/real/topk_v7.csv`, `posthoc_v7.csv` |
| Bandwidth robustness | `robust_bw_v7.py` | `results/real/bw_robust_v7.csv` |
| The "regions as independent studies" list on the real data | `m2_real_v7.py` | `results/real/m2_real_v7.json` |
| Simulation error rates and bounds | `full2_summary.py` | `results/sim/full2_summary.json` (+ `.md`) |
| Error rates over all sets incl. the least favourable set | `null0_summary.py` | `results/sim/null0_summary.json` |
| New-seed validation | `fresh_seed_summary.py` | `results/sim/fresh_seed_summary.json` |
| Figure 1(a) inputs | `scale_diag.py` | `results/sim/scale_diag_{synth240,synth600,real,realV5,realV6}.json` |

## 6. Interpreting differences from `expected/`

`expected/` holds the paper's result files unchanged except that two descriptive text fields were translated to English (`info` in `scale_diag_*.json`, `note` in `m2_real_v7.json`); `compare_expected.py` ignores those fields.


In `quick` mode the simulation summaries use 10-50 replications and will differ from the paper. In `full` mode on the real data every file should agree
with `expected/` as described in `code/compare_expected.py`: the real-data CSV files are byte-identical, the JSON summaries agree except for run-time
fields and the `gauss` entries mentioned in Section 2. Different numpy/scipy versions can change floating-point results in the last digits.

## 7. Code names and method names

Variable, column and file names keep the names used while the code was developed; the paper's names are:

| In the code | In the paper |
|---|---|
| `BMEQ` with `kmin = 5` (`BMEQ5`), `bme_bounds`, "envelope", `tQ`, `K` | FLOOR with smallest rank k0 = 5; the threshold curve (thresholds `tQ` at the ranks `K`) |
| `BMEQ`, `BMEQ1g` (kmin = 1), `BMEQ3` | FLOOR with k0 = 1 (t-statistic design: Gaussian calibration under the known correlation, `BMEQ1g`), k0 = 3 |
| `BMEL` | the linear-template variant (not used in the paper's tables) |
| `M3` (`M3h`) | Simes closed testing with the Hommel shortcut (Hommel-adjusted, valid under arbitrary dependence) |
| `Holm` | Holm step-down on cells |
| `M5`, `M1` | factor-level benchmarks: Simes closed testing on Bonferroni partial-conjunction p-values; Holm on the same p-values |
| `M2` | partial conjunction (r = 2) assuming independent regions, with Benjamini-Hochberg across factors |
| `TH|mult`, `TH|bonf`, `TH|gauss` | theme layer: multiplier-bootstrap, Bonferroni-type (used in the paper) and Gaussian-copula partial-conjunction breadth |
| `null0` columns | bound on the least favourable set (cells without a premium; factors with fewer than r premium regions) |
| DGP A / DGP B (`B2`) | t-statistic design / resampled-returns design |
| `V1` ... `V6` | p-value and null conventions of `pvariants.py`: V1 Newey-West normal; V4 EWC variance with t_nu p-values; V6 Gaussian-copula null (the paper's) |
| `ell`, `ridge`, `Bz` | bandwidth (12 months), ridge (0.05), number of Gaussian draws in a calibration |
| `usa`, `developed`, `emerging`, `frontier` | US, developed ex US, emerging, frontier |
| `post_pub`, `post_sample` | post-publication window, window after the original sample |
| `kappa` | monthly threshold on the premium (0, 5, 10, 20 basis points) |

## 8. Licence and citation

Data: CC BY-NC 4.0 (see Section 3). Code: [AUTHOR: licence]. If you use this package, please cite the paper [AUTHOR: citation] and Jensen, Kelly and Pedersen (2023).
