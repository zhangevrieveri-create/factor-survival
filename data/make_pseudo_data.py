#!/usr/bin/env python3
"""Generate synthetic stand-in data with the same file names, directory layout, columns and date ranges as the real input files.

    python data/make_pseudo_data.py [--out data_pseudo] [--seed 20261203]

Nothing is read from the real data. The factors, publication years, themes and returns are invented: monthly returns are heavy-tailed
(Student t, 5 df), mildly autocorrelated, and share a global and a regional common component so that the cross-section is correlated.
A random subset of series has a gap of a few months so that the missing-month code paths run. Results computed on these files
have nothing to do with the paper's numbers; they only show that the whole pipeline runs.

Use with:  FLOOR_DATA=<out> FLOOR_PSEUDO=1 ...   (run_all.sh --pseudo does this)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NF = 70                                   # number of synthetic factors
THEMES = ['Value', 'Momentum', 'Profit Growth', 'Quality', 'Low Risk']
START = {'usa': (1963, 7), 'developed': (1986, 1), 'emerging': (1994, 1), 'frontier': (2002, 1), 'world': (1963, 7), 'world_ex_us': (1986, 1)}
END = (2025, 12)


def months(start, end):
    return pd.period_range(f'{start[0]}-{start[1]:02d}', f'{end[0]}-{end[1]:02d}', freq='M')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent.parent / 'data_pseudo'))
    ap.add_argument('--seed', type=int, default=20261203)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)

    # ---- factor table (Factor Details.xlsx, sheet 'details') and cluster labels
    names = [f'pseudo_{i:02d}' for i in range(NF)]
    theme = [THEMES[i % len(THEMES)] for i in range(NF)]
    pub = rng.integers(1996, 2018, NF)
    s_end = pub - rng.integers(2, 6, NF)
    s_start = s_end - rng.integers(10, 30, NF)
    direction = rng.choice([-1, 1], NF)
    det = pd.DataFrame(dict(abr_hxz=[f'P{i}' for i in range(NF)], name=[f'Pseudo factor {i}' for i in range(NF)], name_new=[f'Pseudo factor {i}' for i in range(NF)],
                            abr_jkp=names, time_to_create=np.nan, lagged_denom=np.nan,
                            cite=[f'Author{i} and Author{i + 1} ({y})' for i, y in enumerate(pub)], variations=3.0, group=theme,
                            **{'in-sample period': [f'{s} - {e}' for s, e in zip(s_start, s_end)]},
                            **{'t-stat': np.round(rng.uniform(2, 6, NF), 2), 'p-value': np.nan}, direction=direction.astype(float), significance=1.0, controls=0.0))
    (out / 'raw/jkp_factor_details').mkdir(parents=True, exist_ok=True)
    det.to_excel(out / 'raw/jkp_factor_details/Factor Details.xlsx', sheet_name='details', index=False)
    (out / 'raw/jkp_cluster_labels').mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(characteristic=names, cluster=theme)).to_csv(out / 'raw/jkp_cluster_labels/Cluster Labels.csv', index=False)

    # ---- returns
    allm = months((1963, 7), END)
    n = len(allm)
    g = rng.standard_normal(n) * 0.012                                   # global common component
    reg_common = {u: rng.standard_normal(n) * 0.010 for u in START}      # regional common components
    mu_f = rng.normal(0.0012, 0.0015, NF)                                # factor-level mean (monthly)
    rows = {u: [] for u in START}
    for u, st in START.items():
        i0 = list(allm).index(pd.Period(f'{st[0]}-{st[1]:02d}', freq='M'))
        idx = np.arange(i0, n)
        for f in range(NF):
            load_g = rng.uniform(0.2, 1.0); load_r = rng.uniform(0.2, 1.0)
            eps = rng.standard_t(5, len(idx)) * 0.02 / np.sqrt(5 / 3)
            x = np.zeros(len(idx)); prev = 0.0
            for t in range(len(idx)):                                     # AR(1) idiosyncratic part
                prev = 0.07 * prev + eps[t]; x[t] = prev
            ret = mu_f[f] * rng.uniform(0.3, 1.5) + load_g * g[idx] + load_r * reg_common[u][idx] + x
            keep = np.ones(len(idx), bool)
            if rng.random() < 0.15 and len(idx) > 200:                    # a gap of 3-12 months
                s0 = rng.integers(60, len(idx) - 20); keep[s0:s0 + rng.integers(3, 13)] = False
            d = allm[idx][keep].to_timestamp(how='end').normalize().strftime('%Y-%m-%d')
            rows[u].append(pd.DataFrame(dict(location=u, name=names[f], freq='monthly', weighting='vw_cap', direction=int(direction[f]),
                                             n=int(rng.integers(3, 20)), date=d, ret=ret[keep])))
    reg = pd.concat([pd.concat(rows[u]) for u in ('developed', 'emerging', 'frontier', 'world', 'world_ex_us')], ignore_index=True)
    reg = reg.rename(columns={'n': 'n_countries'})[['location', 'name', 'freq', 'weighting', 'direction', 'n_countries', 'date', 'ret']]
    cty = pd.concat(rows['usa'], ignore_index=True)
    cty = cty.rename(columns={'n': 'n_stocks'}).assign(n_stocks_min=1)[['location', 'name', 'freq', 'weighting', 'direction', 'n_stocks', 'n_stocks_min', 'date', 'ret']]
    (out / 'extracted/jkp_all_regions').mkdir(parents=True, exist_ok=True); (out / 'extracted/jkp_all_countries').mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / 'extracted/jkp_all_regions/factors_monthly_vw_cap.csv', index=False)
    cty.to_csv(out / 'extracted/jkp_all_countries/factors_monthly_vw_cap.csv', index=False)
    print(f'pseudo data written to {out}: {NF} factors, {len(reg)} regional and {len(cty)} US rows')


if __name__ == '__main__':
    main()
