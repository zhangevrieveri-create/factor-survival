"""Simulations. Usage: python run_sim.py --dgp A|B --scen S0,S1,... --reps 20 [--seed 20261203] [--ell 12] [--B 5000] [--tag small]
The seed of each replication is the main seed plus the replication number (written into the result file).
DGP A: t-statistic design (one-time Gaussian calibration under the estimated correlation matrix).
DGP B with --pmode V1..V6: resampled-returns design (each replication recalibrates); V6 is the Gaussian-copula null used in the paper.
Output: results/sim/rep_A_<scen>_<tag>.csv.gz and results/sim/rep_B2_<scen>_<pmode>_<tag>.csv.gz."""
import sys, time, argparse
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
from scipy.special import ndtr
from paths import RES
from methods.bme import RS, dwb_draw, bme_bounds, pad_p, true_counts, nw_stats, calibrate_p, calibrate_gauss_grids, dwb_corr
from methods.theme_pc import pc_p_gauss
from dgp import CtxA, CtxB, make_delta
from common_months import CommonMonths
from pvariants import variant, EWC, v6_cal, v6_cal_grids
from metrics import m2_fdr, theme_L, theme_L_rank, ALPHA
from bench_lib import bench_bounds   # noqa  (benchmarks: M3, M3h, Holm, M5, M5h, M1)

ap = argparse.ArgumentParser()
ap.add_argument('--dgp', required=True); ap.add_argument('--scen', required=True); ap.add_argument('--reps', type=int, default=20)
ap.add_argument('--seed', type=int, default=20261203); ap.add_argument('--ell', type=int, default=12); ap.add_argument('--B', type=int, default=5000)
ap.add_argument('--tag', default='small'); ap.add_argument('--pmode', default='V6', help='p-value / null convention V1..V6 (DGP B)')
ap.add_argument('--BT', type=int, default=4999, help='number of studentized bootstrap draws for the theme layer under V6, V6b (real data: 9999)')
ap.add_argument('--kmins', default='', help='sub-grid thresholds, e.g. 1,3,5 (V6 and DGP A); empty = none')
a = ap.parse_args()
KM = [int(x) for x in a.kmins.split(',') if x.strip()]
OUT = RES / 'sim'


def flat(prefix, c, f, row):
    if c is not None:
        for n, v in c.items(): row[f'{prefix}|c|{n}'] = v
    if f is not None:
        for (r, n), v in f.items(): row[f'{prefix}|f{r}|{n}'] = v


def null0_cols(row, st, p, Z, delta, pf, bme):
    """Bounds on the least favourable sets (true value zero). Cell level: the set C0 of cells with a true premium <= 0; factor level for rank r:
    the factors (with n_j >= r) with fewer than r regions that truly have a premium. Columns <method>|c|null0 and <method>|f{r}|null0.
    Uses the ordinary bme_bounds and bench_bounds on a structure copy that contains only that set; draws no random numbers."""
    import copy
    pos = delta > 0
    npos = np.zeros(st.F, int)
    for k in range(4):
        ok = st.fpad[:, k] >= 0
        npos[ok] += pos[st.fpad[ok, k]]
    s0 = copy.copy(st)
    s0.cellsets = [('null0', ~pos)]; s0.cnames = ['null0']
    s0.fsets = {r: [('null0', np.nonzero((st.nj >= r) & (npos < r))[0])] for r in RS}; s0.fnames = ['null0']
    for tag, tk, ks in bme: flat(tag, *bme_bounds(p, tk, ks, s0, pf), row)
    for tag, (c, f) in bench_bounds(p, Z, s0, pf).items(): flat(tag, c, f, row)


def common(row, st, p, Z, delta, bme, theme_rows):
    """bme: [(tag, tk, ks)]; theme_rows: [(theme index, Lm, Lb, Ltrue[, Lg])]."""
    pf = pad_p(p, st)
    tc, tf = true_counts(delta[None, :], st)
    for n, v in tc.items(): row[f'TRUE|c|{n}'] = int(v[0])
    for (r, n), v in tf.items(): row[f'TRUE|f{r}|{n}'] = int(v[0])
    for tag, tk, ks in bme: flat(tag, *bme_bounds(p, tk, ks, st, pf), row)
    for tag, (c, f) in bench_bounds(p, Z, st, pf).items(): flat(tag, c, f, row)
    for tr in theme_rows:
        i, Lm, Lb, Lt = tr[:4]
        g = st.themes[i]; row[f'TH|mult|{g}'] = Lm; row[f'TH|bonf|{g}'] = Lb; row[f'TRUE|th|{g}'] = Lt
        if len(tr) > 4: row[f'TH|gauss|{g}'] = tr[4]
    nrej, fdp, anyf = m2_fdr(Z, delta, st)
    row['M2|nrej'] = nrej; row['M2|fdp'] = fdp; row['M2|anyfalse'] = anyf
    null0_cols(row, st, p, Z, delta, pf, bme)   # least-favourable-set columns: appended last, no random numbers


def run_A():
    ctx = CtxA(); st = ctx.st
    th = np.load(RES / 'tstat_inputs/thresholds.npz'); tL, tQ, K = th['tL'], th['tQ'], th['K']
    ksL = np.arange(1, st.m + 1)
    extra = []
    if KM:   # calibrate once under the known correlation matrix ctx.R (kmin = 1 is recorded as BMEQ1g, the others as BMEQ{kmin})
        t_ = time.time(); calg = calibrate_gauss_grids(ctx.R, np.random.default_rng(424243), 400000, kmins=sorted(set(KM) | {1}))
        extra = [('BMEQ1g', calg[1]['tQ'], calg[1]['K'])] + [(f'BMEQ{k}', calg[k]['tQ'], calg[k]['K']) for k in KM if k != 1]
        print('A gauss grids calibrated sec', round(time.time() - t_, 1), {k: (c['lamQ'], float(c['tQ'][0])) for k, c in calg.items()}, flush=True)
    for sc in a.scen.split(','):
        rows = []; t1 = time.time()
        for b in range(a.reps):
            seed = a.seed + b; rng = np.random.default_rng(seed)
            delta = make_delta(sc, rng, st, ctx.tobs)
            Z = delta + ctx.Lc @ rng.standard_normal(st.m); p = ndtr(-Z)
            Zgu = Z @ ctx.Anorm; dsum = delta @ ctx.A
            trows = []
            for i in range(st.T):
                us = ctx.th_units[i]; idx = [i * 4 + u for u in us]
                Lm, Lb = theme_L(Zgu[idx], ctx.th_draws[i], ALPHA / st.T)
                trows.append((i, Lm, Lb, int((dsum[idx] > 0).sum())))
            row = dict(dgp='A', scen=sc, rep=b, seed=seed)
            common(row, st, p, Z, delta, [('BMEL', tL, ksL), ('BMEQ', tQ, K)] + extra, trows)
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / f'rep_A_{sc}_{a.tag}.csv.gz', index=False)
        print(f'A {sc} reps {a.reps} sec {time.time() - t1:.1f} per_rep {(time.time() - t1) / a.reps:.2f}', flush=True)


def ewc_T_th(E, ewc, rng, Bn, ell, chunk=1000):
    """Studentized dependent-wild-bootstrap EWC t: (Bn, N); same as ewc_T in real_v45.py with the bandwidth as a parameter."""
    G = ewc.G(E); Eb = E / np.maximum(ewc.T, 1)[None, :]; out = np.empty((Bn, E.shape[1]))
    with np.errstate(divide='ignore', invalid='ignore'):
        for s in range(0, Bn, chunk):
            k = min(chunk, Bn - s); xi = dwb_draw(rng, k, E.shape[0], ell)
            out[s:s + k] = (xi @ Eb) / ewc.se_from_lambda((xi @ G) ** 2)
    return out


def run_B2():
    """DGP B (fold-back version): missing pattern as in the data, sample sizes unchanged; p-value conventions V1-V6 in pvariants.py."""
    t0 = time.time(); ctx = CtxB(); st = ctx.st; ell = a.ell; ctx._setup_fold(); cm = CommonMonths(ctx.X, ell)
    print('ctxB ready', round(time.time() - t0, 1), 'n_months', ctx.n, 'N', st.m, 'variant', a.pmode, flush=True)
    for sc in a.scen.split(','):
        rows = []; t1 = time.time()
        for b in range(a.reps):
            seed = a.seed + b; rng = np.random.default_rng(seed)
            delta = make_delta(sc, rng, st, ctx.tobs); mu = delta * ctx.se_obs
            Xs = cm.resample(rng) + mu[None, :]
            mean, se, T, E, valid = nw_stats(Xs)
            keep = (T >= 60) & (se > 0)
            extra = []
            if a.pmode in ('V6', 'V6b') and KM:
                pobs, cals = v6_cal_grids(Xs, rng, a.B, ell, sorted(set(KM) | {1}), valid=keep, b=(a.pmode == 'V6b')); p = np.where(keep, pobs, 1.0)
                cal = cals[1]; extra = [(f'BMEQ{k}', cals[k]['tQ'], cals[k]['K']) for k in KM if k != 1]
            elif a.pmode in ('V6', 'V6b'):
                pobs, cal = v6_cal(Xs, rng, a.B, ell, valid=keep, b=(a.pmode == 'V6b')); p = np.where(keep, pobs, 1.0)
            else:
                pobs, P = variant(a.pmode, Xs, rng, a.B, ell, ewc=(EWC(valid) if a.pmode in ('V4', 'V5') else None))
                p = np.where(keep, pobs, 1.0); cal = calibrate_p(P, valid=keep); del P
            t = np.clip(norm.isf(p), -10.0, None)
            de = np.where(keep, delta, 0.0)
            Xz = np.where(np.isnan(Xs), 0.0, Xs)
            Yth = np.where(ctx.cnt > 0, (Xz @ ctx.Gind) / np.maximum(ctx.cnt, 1), np.nan)
            new_th = a.pmode in ('V6', 'V6b')
            if new_th:
                # theme layer on the same footing as the real data (real_v45.py): EWC t; null = studentized dependent-wild-bootstrap EWC t;
                # Bonferroni type from t_nu tails
                mth, _, Tth, Eth, vth = nw_stats(Yth); ew2 = EWC(vth)
                seth = ew2.se_from_lambda(ew2.G(Eth).sum(0) ** 2); kth = (Tth >= 60) & (seth > 0)
                tth = mth / np.where(kth, seth, 1); Tst = ewc_T_th(Eth, ew2, rng, a.BT, ell)
                Cth = 0.95 * dwb_corr(Eth, ell) + 0.05 * np.eye(Eth.shape[1])   # correlation matrix for the Gaussian-copula theme p-value
            else:
                mth, seth, Tth, Eth, _ = nw_stats(Yth); kth = (Tth >= 60) & (seth > 0); tth = mth / np.where(kth, seth, 1)
                xi = dwb_draw(rng, min(a.B, 5000), Xs.shape[0], ell)
                Tst = xi @ (Eth / np.where(kth, Tth * seth, 1.0)[None, :])
            trows = []
            for i in range(st.T):
                js = [j for j, (ii, u, ci) in enumerate(ctx.groups) if ii == i and kth[j]]
                if not js: continue
                if new_th:
                    Lm, _ = theme_L(tth[js], Tst[:, js], ALPHA / st.T)
                    n_ = len(js); pt = np.sort(tdist.sf(tth[js], ew2.nu[js])); Lb = 0
                    for r in range(1, n_ + 1):
                        if min(1.0, (n_ - r + 1) * pt[r - 1]) <= ALPHA / st.T: Lb += 1
                        else: break
                    pg_ = tdist.sf(tth[js], ew2.nu[js]); Cg_ = Cth[np.ix_(js, js)]; Lg = 0
                    for r in range(1, n_ + 1):
                        if pc_p_gauss(pg_, Cg_, r) <= ALPHA / st.T: Lg += 1
                        else: break
                else:
                    Lm, Lb = theme_L_rank(tth[js], Tst[:, js], ALPHA / st.T)
                trows.append((i, Lm, Lb, int(sum(delta[ctx.groups[j][2]].sum() > 0 for j in js))) + ((Lg,) if new_th else ()))
            row = dict(dgp='B2', scen=sc, rep=b, seed=seed, ell=ell, variant=a.pmode, n_dropped=int((~keep).sum()), lamQ=cal['lamQ'], lamL=cal['lamL'])
            common(row, st, p, t, de, [('BMEL', cal['tL'], cal['ksL']), ('BMEQ', cal['tQ'], cal['K'])] + extra, trows)
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / f'rep_B2_{sc}_{a.pmode}_{a.tag}.csv.gz', index=False)
        print(f'B2 {sc} {a.pmode} reps {a.reps} sec {time.time() - t1:.1f} per_rep {(time.time() - t1) / a.reps:.2f}', flush=True)


if a.dgp == 'A': run_A()
elif a.pmode.startswith('V'): run_B2()
else: raise SystemExit('DGP B requires --pmode V1..V6')
