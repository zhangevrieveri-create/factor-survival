"""Scale diagnostics: rejection rates under global-null panels for the different p-value conventions (Figure 1a).
Usage: python scale_diag.py --panel synth|real --T 240 --reps 1000 --B 2000 --variants V1,V2,V3,V4 --tag x
Output: results/sim/scale_diag_<tag>.json (the 'info' field keeps the original descriptive strings)."""
import sys, time, json, argparse
import numpy as np, pandas as pd
from scipy.signal import lfilter
from paths import RES
from methods.bme import Struct, bme_bounds, pad_p, calibrate_p, GRIDK
from pvariants import variant, EWC, v6_cal

ap = argparse.ArgumentParser()
ap.add_argument('--panel', required=True); ap.add_argument('--T', type=int, default=240); ap.add_argument('--reps', type=int, default=1000)
ap.add_argument('--B', type=int, default=2000); ap.add_argument('--variants', default='V1,V2,V3,V4'); ap.add_argument('--tag', default='x')
ap.add_argument('--seed', type=int, default=20261220); ap.add_argument('--ell', type=int, default=12)
a = ap.parse_args(); ALPHA = 0.05
rng = np.random.default_rng(a.seed)

if a.panel == 'synth':
    n = a.T; N = 40; K = np.array([1, 2, 3, 5, 8, 12, 20, 30, 40])
    cells = pd.DataFrame(dict(factor=[f'f{i // 4}' for i in range(N)], theme=['A' if i // 4 < 5 else 'B' for i in range(N)], unit=[['usa', 'developed', 'emerging', 'frontier'][i % 4] for i in range(N)]))
    st = Struct(cells); phi = 0.1
    def gen():
        f = rng.standard_normal((n + 50, 3)); Lm = rng.standard_normal((N, 3)) * 0.45; Lm /= np.maximum(1, np.sqrt((Lm ** 2).sum(1) / 0.85))[:, None]
        e = f @ Lm.T + rng.standard_normal((n + 50, N)) * np.sqrt(1 - (Lm ** 2).sum(1))
        x = lfilter([1.0], [1.0, -phi], e, axis=0)[50:]
        s0 = rng.integers(0, 61, N); ln = rng.integers(int(0.625 * n), n + 1, N); X = x.copy()
        for c in range(N): X[:s0[c], c] = np.nan; X[min(n, s0[c] + ln[c]):, c] = np.nan
        return X
    info = dict(N=N, n=n, windows='start uniform on 0-60, length uniform on %d-%d' % (int(0.625 * n), n), AR=phi, cross_section='three common factors, loadings N(0, 0.45^2) (redrawn every replication, common-factor variance share capped at 0.85), rest idiosyncratic', distribution='normal')
else:
    from dgp import CtxB
    ctx = CtxB(); st = ctx.st; K = GRIDK; N = st.m; Xr = ctx.X; valid = ~np.isnan(Xr); n = Xr.shape[0]
    z = np.where(valid, Xr, 0.0)
    ac = (z[1:] * z[:-1]).sum(0) / np.maximum((z * z).sum(0), 1e-12); phi = float(np.median(ac))
    cor = pd.DataFrame(Xr).corr(min_periods=36).fillna(0).values.copy(); np.fill_diagonal(cor, 1.0)
    w, V = np.linalg.eigh((cor + cor.T) / 2); w = np.clip(w, 1e-3, None); R = (V * w) @ V.T; d = np.sqrt(np.diag(R)); R = R / np.outer(d, d)
    Lc = np.linalg.cholesky(R)
    def gen():
        e = rng.standard_normal((n + 50, N)) @ Lc.T
        x = lfilter([1.0], [1.0, -phi], e, axis=0)[50:]
        return np.where(valid, x, np.nan)
    info = dict(N=N, n=n, windows='real windows (post-publication cells; median window %d months)' % int(np.median(valid.sum(0))), AR=round(phi, 4), cross_section='pairwise correlations of the real monthly returns (at least 36 common months; missing set to 0; projected to positive semi-definite and rescaled to a correlation matrix); mean pairwise correlation %.3f' % ((cor.sum() - N) / (N * (N - 1))), distribution='normal')
    ewc_cache = EWC(valid)

vs = a.variants.split(','); ev = {v: np.zeros(4) for v in vs}; tm = {v: 0.0 for v in vs}
extra = {v: np.zeros(2) for v in vs}   # mean share of observed p <= 0.05, mean of the smallest p
for r in range(a.reps):
    X = gen()
    for v in vs:
        t0 = time.time()
        if v in ('V6', 'V6b'):
            pobs, cal = v6_cal(X, rng, a.B, a.ell, ewc=(ewc_cache if a.panel == 'real' else None), b=(v == 'V6b'))
        else:
            pobs, P = variant(v, X, rng, a.B, a.ell, ewc=(ewc_cache if (a.panel == 'real' and v in ('V4', 'V5')) else None))
        ps = np.sort(pobs)
        holm = ps[0] <= ALPHA / N; simes = bool((ps <= ALPHA * np.arange(1, N + 1) / N).any())
        if v not in ('V6', 'V6b'): cal = calibrate_p(P, K=K)
        c, f = bme_bounds(pobs, cal['tQ'], cal['K'], st, pad_p(pobs, st))
        bq = any(x > 0 for x in c.values()) or any(x > 0 for x in f.values())
        cl_, fl_ = bme_bounds(pobs, cal['tL'], cal['ksL'], st, pad_p(pobs, st))
        bl = any(x > 0 for x in cl_.values()) or any(x > 0 for x in fl_.values())
        ev[v] += [holm, simes, bq, bl]; tm[v] += time.time() - t0; extra[v] += [(pobs <= 0.05).mean(), ps[0]]
    if (r + 1) % (10 if any(v.startswith('V6') for v in vs) else 50) == 0: print(r + 1, {v: np.round(ev[v] / (r + 1), 3).tolist() for v in vs}, flush=True)
R_ = a.reps
out = dict(info=info, reps=R_, B=a.B, ell=a.ell, tag=a.tag, rates={v: dict(Holm=ev[v][0] / R_, Simes=ev[v][1] / R_, BMEQ=ev[v][2] / R_, BMEL=ev[v][3] / R_) for v in vs},
           mc_se=float(np.sqrt(0.05 * 0.95 / R_)), sec_per_rep={v: tm[v] / R_ for v in vs}, mean_frac_p_le_0p05={v: extra[v][0] / R_ for v in vs}, mean_min_p={v: extra[v][1] / R_ for v in vs})
json.dump(out, open(RES / 'sim' / f'scale_diag_{a.tag}.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float))
