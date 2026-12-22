"""Real data, FLOOR with Gaussian-copula (V6) calibration and sub-grids (kmin = 1, 2, 3, 5, 10); theme layer (multiplier bootstrap, Bonferroni type,
Gaussian copula); post-publication, kappa = 0: top-k sets and post-hoc sets.
Observed p as V4 (EWC, t_nu); ell = 12; Bz = 400,000; seed SEED0 + 1600 (+ 7 for the post-sample period).
Needs results/real/theme_breadth_v4.csv (real_v45.py).
Output (results/real/): bme_bounds_v7.csv, v7_calibration.json, theme_breadth_v7.csv, topk_v7.csv, posthoc_v7.csv."""
import time, json
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paths import RES
from data import Data, PERIODS, KAPPAS
from methods.bme import Struct, bme_bounds, pad_p, nw_stats, make_panel, dwb_corr, calibrate_gauss_grids
from methods.cell_closed import simes_bounds, holm_reject
from methods.theme_pc import pc_p_gauss, breadth
from pvariants import EWC

OUT = str(RES / 'real') + '/'
BZ = 400000; SEED0 = 20261202; ELL = 12; RIDGE = 0.05; ALPHA = 0.05; KMINS = (1, 2, 3, 5, 10); UN = ['usa', 'developed', 'emerging', 'frontier']


def env_d(psub, tk, ks):
    """Same expression as the cell level of bme_bounds: d(A) = max_k (#{c in A: p_c <= t_k} - k + 1)_+."""
    sp = np.sort(psub)
    return int(max(0, (np.searchsorted(sp, tk, side='right') - ks + 1).max()))


t0 = time.time(); D = Data(); nrow = D.M1 - D.M0 + 1; nth = len(D.themes)
v4 = pd.read_csv(OUT + 'theme_breadth_v4.csv').set_index(['period', 'kappa', 'theme'])
rows, info, th_rows, topk_rows, post_rows = [], {}, [], [], []
for per in PERIODS:
    cells, xs = D.cells(per); cells = cells.reset_index(drop=True)
    keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]; st = Struct(cells); m = st.m
    X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
    ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2); nu = ewc.nu
    rng = np.random.default_rng(SEED0 + 1600 + (0 if per == 'post_pub' else 7))
    C = (1 - RIDGE) * dwb_corr(E, ELL) + RIDGE * np.eye(m)
    t1 = time.time(); cals = calibrate_gauss_grids(C, rng, BZ, kmins=KMINS)
    info[per] = {str(km): dict(lamQ=c['lamQ'], lamL=c['lamL'], tQ=c['tQ'].tolist(), K=c['K'].tolist(), mq=c['mq'], Bz=BZ, ell=ELL, sec=time.time() - t1) for km, c in cals.items()}
    print(per, {km: (c['lamQ'], float(c['tQ'][0])) for km, c in cals.items()}, round(time.time() - t1), flush=True)
    for kap in KAPPAS:
        p = tdist.sf((mean - kap) / se_e, nu); pf = pad_p(p, st)
        for km in KMINS:
            cal = cals[km]
            c, f = bme_bounds(p, cal['tQ'], cal['K'], st, pf, extra_cellsets=st.cellsets_tu)
            for n, v in c.items():
                ty = 'all' if n == 'all' else 'unit' if n.startswith('u_') else 'theme' if n.startswith('t_') else 'theme_unit'
                rows.append(dict(period=per, kappa=kap, method='BMEQ', layer='cell', r=0, set_type=ty, set=n, bound=v, kmin=km))
            for (r, n), v in f.items():
                rows.append(dict(period=per, kappa=kap, method='BMEQ', layer='factor', r=r, set_type='all' if n == 'all' else 'theme', set=n, bound=v, kmin=km))
    # ---- theme layer (series as in real_v45.py; L_bonf and L_gauss computed here, L_mult copied from theme_breadth_v4.csv)
    ts = D.theme_series(per); tkeys = list(ts.keys()); Y = np.full((nrow, len(tkeys)), np.nan)
    for j, kk in enumerate(tkeys): mm, x = ts[kk]; Y[mm - D.M0, j] = x
    mth, seth, Tth, Eth, vth = nw_stats(Y); ew2 = EWC(vth); se_th = ew2.se_from_lambda(ew2.G(Eth).sum(0) ** 2); nu_th = ew2.nu
    Cth = (1 - RIDGE) * dwb_corr(Eth, ELL) + RIDGE * np.eye(Eth.shape[1])
    idx = {kk: j for j, kk in enumerate(tkeys)}
    for kap in KAPPAS:
        for g in D.themes:
            units = [u for u in UN if (g, u) in idx]; n = len(units)
            if n == 0: continue
            js = [idx[(g, u)] for u in units]
            tobs = (mth[js] - kap) / se_th[js]; pv = tdist.sf(tobs, nu_th[js])
            pt = np.sort(pv); pb = [min(1.0, (n - r + 1) * pt[r - 1]) for r in range(1, n + 1)]
            pg = [pc_p_gauss(pv, Cth[np.ix_(js, js)], r) for r in range(1, n + 1)]
            row = dict(period=per, kappa=kap, theme=g, n_units=n, L_mult=int(v4.loc[(per, kap, g), 'L_mult']), L_mult_src='theme_breadth_v4.csv',
                       L_bonf=breadth(pb, ALPHA / nth), L_bonf_v4=int(v4.loc[(per, kap, g), 'L_bonf']), L_gauss=breadth(pg, ALPHA / nth))
            for r in range(1, 5):
                row[f'p_gauss_r{r}'] = pg[r - 1] if r <= n else np.nan
                row[f'p_bonf_r{r}'] = pb[r - 1] if r <= n else np.nan
            for u in UN:
                row[f't_{u}'] = float(tobs[units.index(u)]) if u in units else np.nan
            th_rows.append(row)
    print(per, 'themes done', round(time.time() - t0), flush=True)
    # ---- post-publication, kappa = 0: top-k and post-hoc sets
    if per == 'post_pub':
        p = tdist.sf(mean / se_e, nu); tz = mean / se_e
        o = np.argsort(p, kind='stable'); ps_ = p[o]
        masks = [np.isin(np.arange(m), o[:k]) for k in range(1, 201)]
        sim = simes_bounds(p, masks, ALPHA); rj = holm_reject(p, ALPHA)
        for k in range(1, 201):
            holm = int(rj[o[:k]].sum())
            for km in KMINS:
                topk_rows.append(dict(period=per, kappa=0.0, k=k, kmin=km, bound=env_d(p[o[:k]], cals[km]['tQ'], cals[km]['K']), simes=int(sim[k - 1]), holm=holm))
        pub = cells.factor.map(D.det.pub_year).to_numpy()
        usa = (cells.unit == 'usa').to_numpy()
        sets = [('all', np.ones(m, bool)), ('usa', usa), ('non_usa', ~usa), ('t_gt_3', tz > 3), ('t_gt_2', tz > 2), ('pub_2000_2009', (pub >= 2000) & (pub <= 2009))]
        sets += [(f'{g}|non_usa', (cells.theme == g).to_numpy() & ~usa) for g in ('Value', 'Momentum', 'Profit Growth')]
        sim2 = simes_bounds(p, [mk for _, mk in sets], ALPHA)
        for (nm, mk), sv in zip(sets, sim2):
            for km in KMINS:
                post_rows.append(dict(period=per, kappa=0.0, set=nm, n_cells=int(mk.sum()), kmin=km, bound=env_d(p[mk], cals[km]['tQ'], cals[km]['K']), simes=int(sv), holm=int((rj & mk).sum())))
        # internal check: env_d equals bme_bounds
        c1, _ = bme_bounds(p, cals[5]['tQ'], cals[5]['K'], st, with_factor=False)
        assert c1['all'] == env_d(p, cals[5]['tQ'], cals[5]['K'])
pd.DataFrame(rows).to_csv(OUT + 'bme_bounds_v7.csv', index=False)
json.dump(info, open(OUT + 'v7_calibration.json', 'w'), indent=1)
pd.DataFrame(th_rows).to_csv(OUT + 'theme_breadth_v7.csv', index=False)
pd.DataFrame(topk_rows).to_csv(OUT + 'topk_v7.csv', index=False)
pd.DataFrame(post_rows).to_csv(OUT + 'posthoc_v7.csv', index=False)
print('done', round(time.time() - t0))
