"""Inputs of the t-statistic simulation design: the post-publication cells (T >= 60, four regions) with their Newey-West t-statistics
(cells_post_pub.csv) and the correlation matrix of their influence functions (R_post_pub.npy, lag 0).
The correlation is computed on the panel that also contains the world_ex_us cells and then restricted to the four regions
(this keeps the floating-point operations identical to the original construction).
Output: results/tstat_inputs/cells_post_pub.csv, R_post_pub.npy."""
import math, re
import numpy as np
import pandas as pd
from paths import DATA, RES

OUT = RES / 'tstat_inputs'
UNITS = ['usa', 'developed', 'emerging', 'frontier']
REF_UNIT = 'world_ex_us'
MINT = 60


def midx(y, m):
    return y * 12 + (m - 1)


def to_midx(dates):
    d = pd.to_datetime(dates)
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy()


def mstr(m):
    return f'{m // 12}-{m % 12 + 1:02d}'


# ------------------------------------------------------------------ factor table
det = pd.read_excel(DATA / 'raw/jkp_factor_details/Factor Details.xlsx', sheet_name='details')
det = det[det.abr_jkp.notna()].copy().reset_index(drop=True)
det['factor'] = det.abr_jkp
det['pub_year'] = pd.to_numeric(det.cite.astype(str).str.extract(r'\((\d{4})\)\s*$')[0], errors='coerce')
det.loc[det.factor == 'gp_atl1', 'pub_year'] = 2013    # publication years that cannot be parsed from the citation
det.loc[det.factor == 'cop_at', 'pub_year'] = 2016
FAC = det.set_index('factor')

# ------------------------------------------------------------------ returns
reg = pd.read_csv(DATA / 'extracted/jkp_all_regions/factors_monthly_vw_cap.csv')
cty = pd.read_csv(DATA / 'extracted/jkp_all_countries/factors_monthly_vw_cap.csv', usecols=['location', 'name', 'direction', 'date', 'ret'])
reg['m'] = to_midx(reg.date); cty['m'] = to_midx(cty.date)
SER = {}
for (u, f), g in cty[cty.location == 'usa'].groupby(['location', 'name']):
    g = g.sort_values('m'); SER[('usa', f)] = (g.m.to_numpy(), g.ret.to_numpy(float))
for (u, f), g in reg[reg.location.isin(UNITS[1:] + [REF_UNIT])].groupby(['location', 'name']):
    g = g.sort_values('m'); SER[(u, f)] = (g.m.to_numpy(), g.ret.to_numpy(float))
DATA_END = {u: int(max(SER[k][0].max() for k in SER if k[0] == u)) for u in UNITS + [REF_UNIT]}


def nw_t(x, m):
    """Newey-West t (missing months aligned on the calendar and set to zero; the denominator is the number of observations T)."""
    T = len(x); mu = x.mean(); e = x - mu
    L = int(math.floor(4 * (T / 100) ** (2 / 9)))
    full = np.zeros(int(m.max() - m.min()) + 1); full[(m - m.min()).astype(int)] = e
    lrv = e @ e / T
    for j in range(1, L + 1):
        if j < len(full):
            lrv += 2 * (1 - j / (L + 1)) * (full[j:] @ full[:-j]) / T
    return mu / math.sqrt(lrv / T), L


def stats(x, m):
    T = len(x)
    if T < 12: return dict(t_nw=np.nan)
    t, L = nw_t(x, m)
    return dict(t_nw=t)


# ------------------------------------------------------------------ cells (post-publication window only)
XS = {}; tnw = {}; Tn = {}
for u in UNITS + [REF_UNIT]:
    for f in det.factor:
        if (u, f) not in SER: continue
        m, r = SER[(u, f)]
        py = FAC.loc[f].pub_year
        if not pd.notna(py): continue
        w = (midx(int(py) + 1, 1), DATA_END[u])
        sel = (m >= w[0]) & (m <= w[1])
        x = r[sel]; T = int(sel.sum())
        if T >= MINT:
            XS[(f, u)] = (m[sel], x); tnw[(f, u)] = stats(x, m[sel])['t_nw']; Tn[(f, u)] = T

# ------------------------------------------------------------------ correlation of influence functions (lag 0)
M0, M1 = midx(1926, 1), midx(2025, 12)
NM = M1 - M0 + 1
keys = sorted([k for k in XS], key=lambda k: (k[1], k[0]))
Z = np.zeros((NM, len(keys)))
for j, k in enumerate(keys):
    m, x = XS[k]
    Z[m - M0, j] = (x - x.mean()) / len(x)
C = Z.T @ Z
s = np.sqrt(np.diag(C))
R0 = C / np.outer(s, s)
sel = [i for i, k in enumerate(keys) if k[1] in UNITS]
kk = [keys[i] for i in sel]
R = R0[np.ix_(sel, sel)]
np.save(OUT / 'R_post_pub.npy', R)
rows = [dict(idx=i, factor=k[0], group=FAC.loc[k[0], 'group'], unit=k[1], T=Tn[k], t_nw=float(tnw[k])) for i, k in enumerate(kk)]
pd.DataFrame(rows).to_csv(OUT / 'cells_post_pub.csv', index=False)
print('saved', R.shape)
