"""Bandwidth robustness of FLOOR: bandwidth ell in {6, 12, 24} of the correlation matrix, kmin in {1, 5}.
Otherwise as real_v7.py (V6 calibration, ridge 0.05, Bz = 400,000, seed SEED0 + 1600, +7 for the post-sample period); ell = 12 reproduces bme_bounds_v7.csv.
The theme layer (Bonferroni type) uses only EWC p-values and does not depend on the bandwidth.
Output: results/real/bw_robust_v7.csv."""
import time
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paths import RES
from data import Data, PERIODS
from methods.bme import Struct, bme_bounds, pad_p, nw_stats, make_panel, dwb_corr, calibrate_gauss_grids
from pvariants import EWC

OUT = str(RES / 'real') + '/'
BZ = 400000; SEED0 = 20261202; RIDGE = 0.05; KMINS = (1, 5); ELLS = (12, 6, 24)
t0 = time.time(); D = Data(); rows = []
for per in PERIODS:
    cells, xs = D.cells(per); cells = cells.reset_index(drop=True)
    keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]; st = Struct(cells); m = st.m
    X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
    ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2); nu = ewc.nu
    p = tdist.sf(mean / se_e, nu); pf = pad_p(p, st)
    non_us = (cells.unit != 'usa').to_numpy()
    for ell in ELLS:
        rng = np.random.default_rng(SEED0 + 1600 + (0 if per == 'post_pub' else 7))
        C = (1 - RIDGE) * dwb_corr(E, ell) + RIDGE * np.eye(m)
        cals = calibrate_gauss_grids(C, rng, BZ, kmins=KMINS)
        for km in KMINS:
            cal = cals[km]
            c, f = bme_bounds(p, cal['tQ'], cal['K'], st, pf, extra_cellsets=[('non_usa', non_us)])
            row = dict(period=per, ell=ell, kmin=km, lamQ=cal['lamQ'], t_first=float(cal['tQ'][0]))
            for n in ['all', 'u_usa', 'u_developed', 'u_emerging', 'u_frontier', 'non_usa']: row[f'cell_{n}'] = int(c[n])
            for r in (1, 2, 3): row[f'factor_r{r}'] = int(f[(r, 'all')])
            rows.append(row)
            print(per, 'ell', ell, 'kmin', km, {k: v for k, v in row.items() if k.startswith(('cell_all', 'cell_non', 'factor'))}, round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(OUT + 'bw_robust_v7.csv', index=False)
print('done', round(time.time() - t0))
