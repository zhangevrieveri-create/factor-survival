"""Real data, single-cell p-values by V4 (EWC variance, t_nu tail), threshold-curve null by V5 (studentized dependent-wild-bootstrap EWC t,
converted to rank p by cell), cell-, factor- and theme-level benchmark bounds (Simes, Hommel-adjusted, Holm; theme breadth by multiplier bootstrap
and by Bonferroni type). ell = 12, B = 50,000 (theme layer 9,999).
Output (results/real/): cell_bounds_v4.csv, factor_bounds_v4.csv, theme_breadth_v4.csv, bme_bounds_v45.csv, v45_calibration.json."""
import time, json
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paths import RES
from data import Data, PERIODS, KAPPAS
from methods.bme import Struct, bme_bounds, pad_p, nw_stats, make_panel, calibrate_p, rank_p_null, dwb_draw
from methods.cell_closed import simes_bounds, hommel_alpha, holm_reject
from methods.factor_closed import factor_layer
from methods.theme_pc import pc_p_mult, breadth
from pvariants import EWC

OUT = str(RES / 'real') + '/'
ALPHA = 0.05; B = 50000; BT = 9999; SEED0 = 20261202; ELL = 12; UN = ['usa', 'developed', 'emerging', 'frontier']
t0 = time.time(); D = Data(); nrow = D.M1 - D.M0 + 1; nth = len(D.themes)
bme_rows, cb_rows, fb_rows, th_rows, info = [], [], [], [], {}

def ewc_T(E, valid, ewc, rng, Bn, chunk=2000):
    """Studentized dependent-wild-bootstrap EWC t: (Bn, N)."""
    G = ewc.G(E); Eb = E / np.maximum(ewc.T, 1)[None, :]; out = np.empty((Bn, E.shape[1]))
    for s in range(0, Bn, chunk):
        k = min(chunk, Bn - s); xi = dwb_draw(rng, k, E.shape[0], ELL)
        out[s:s + k] = (xi @ Eb) / ewc.se_from_lambda((xi @ G) ** 2)
    return out

for per in PERIODS:
    cells, xs = D.cells(per); cells = cells.reset_index(drop=True)
    keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]; st = Struct(cells); m = st.m
    X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
    ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2); nu = ewc.nu
    rng = np.random.default_rng(SEED0 + 1200 + (0 if per == 'post_pub' else 7))
    Ts = ewc_T(E, valid, ewc, rng, B)
    cal = calibrate_p(rank_p_null(Ts)); del Ts
    info[per] = dict(lamQ=cal['lamQ'], lamL=cal['lamL'], tQ=cal['tQ'].tolist(), K=cal['K'].tolist(), nu_median=float(np.median(nu)), se_ratio_ewc_over_nw_median=float(np.median(se_e / se)))
    sets = [('all', 'all', np.ones(m, bool))] + [('unit', u, (cells.unit == u).to_numpy()) for u in UN] \
        + [('theme', g, (cells.theme == g).to_numpy()) for g in D.themes] \
        + [('theme_unit', f'{g}|{u}', ((cells.theme == g) & (cells.unit == u)).to_numpy()) for g in D.themes for u in UN]
    sets = [s for s in sets if s[2].any()]; masks = [s[2] for s in sets]
    for kap in KAPPAS:
        p = tdist.sf((mean - kap) / se_e, nu); pf = pad_p(p, st)
        for tag, tkq, ks in (('BMEQ_V5', cal['tQ'], cal['K']), ('BMEL_V5', cal['tL'], cal['ksL'])):
            c, f = bme_bounds(p, tkq, ks, st, pf, extra_cellsets=st.cellsets_tu)
            for n, v in c.items():
                ty = 'all' if n == 'all' else 'unit' if n.startswith('u_') else 'theme' if n.startswith('t_') else 'theme_unit'
                bme_rows.append(dict(period=per, kappa=kap, method=tag, layer='cell', r=0, set_type=ty, set=n, bound=v))
            for (r, n), v in f.items():
                bme_rows.append(dict(period=per, kappa=kap, method=tag, layer='factor', r=r, set_type='all' if n == 'all' else 'theme', set=n, bound=v))
        ds = simes_bounds(p, masks, ALPHA); dh = simes_bounds(p, masks, hommel_alpha(m, ALPHA)); rej = holm_reject(p, ALPHA)
        for (ty, nm, mk), a_, b_ in zip(sets, ds, dh):
            cb_rows.append(dict(period=per, kappa=kap, set_type=ty, set=nm, n_cells=m, n_set=int(mk.sum()), simes=int(a_), hommel=int(b_), holm=int((rej & mk).sum())))
        pfd = {f: p[(cells.factor == f).to_numpy()] for f in cells.factor.unique()}; thm = {f: D.det.loc[f, 'theme'] for f in pfd}
        for r in (1, 2, 3, 4):
            res = factor_layer(pfd, thm, r, ALPHA)
            if res:
                for row in res: fb_rows.append(dict(period=per, kappa=kap, **row))
    print(per, 'cells done', round(time.time() - t0), flush=True)
    # theme layer: EWC t and t_nu p; null = studentized dependent-wild-bootstrap EWC t (B = 9999)
    ts = D.theme_series(per); tkeys = list(ts.keys()); Y = np.full((nrow, len(tkeys)), np.nan)
    for j, kk in enumerate(tkeys): mm, x = ts[kk]; Y[mm - D.M0, j] = x
    mth, seth, Tth, Eth, vth = nw_stats(Y); ew2 = EWC(vth); se_th = ew2.se_from_lambda(ew2.G(Eth).sum(0) ** 2); nu_th = ew2.nu
    Tsh = ewc_T(Eth, vth, ew2, np.random.default_rng(SEED0 + 1300 + (0 if per == 'post_pub' else 7)), BT)
    idx = {kk: j for j, kk in enumerate(tkeys)}
    for kap in KAPPAS:
        for g in D.themes:
            units = [u for u in UN if (g, u) in idx]; n = len(units)
            if n == 0: continue
            js = [idx[(g, u)] for u in units]
            tobs = (mth[js] - kap) / se_th[js]; Tm = Tsh[:, js]
            pm = [pc_p_mult(tobs, Tm, r) for r in range(1, n + 1)]
            pt = np.sort(tdist.sf(tobs, nu_th[js])); pb = [min(1.0, (n - r + 1) * pt[r - 1]) for r in range(1, n + 1)]
            row = dict(period=per, kappa=kap, theme=g, n_units=n, L_mult=breadth(pm, ALPHA / nth), L_bonf=breadth(pb, ALPHA / nth))
            for r in range(1, 5):
                row[f'p_mult_r{r}'] = pm[r - 1] if r <= n else np.nan
            th_rows.append(row)
    print(per, 'themes done', round(time.time() - t0), flush=True)
pd.DataFrame(bme_rows).to_csv(OUT + 'bme_bounds_v45.csv', index=False); pd.DataFrame(cb_rows).to_csv(OUT + 'cell_bounds_v4.csv', index=False)
pd.DataFrame(fb_rows).to_csv(OUT + 'factor_bounds_v4.csv', index=False); pd.DataFrame(th_rows).to_csv(OUT + 'theme_breadth_v4.csv', index=False)
json.dump(info, open(OUT + 'v45_calibration.json', 'w'), indent=1)
print('done', round(time.time() - t0))
