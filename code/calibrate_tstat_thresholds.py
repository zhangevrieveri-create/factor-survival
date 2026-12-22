"""Calibration of the thresholds of the t-statistic design (B = 50,000 null draws; 20,000 independent check draws).
Output: results/tstat_inputs/thresholds.npz (tL, tQ, K, lamL, lamQ) and calibration.json."""
import time, json
import numpy as np
from scipy.stats import norm
from paths import RES
from bench_lib import Ctx, GRIDK, ALPHA, null_draws

OUT = RES / 'tstat_inputs'
t0 = time.time()
ctx = Ctx(); N = ctx.m; B = 50000; K = GRIDK
kk = np.arange(1, N + 1)
statL = np.empty(B); Pg = np.empty((B, len(K))); o = 0
for Z in null_draws(ctx, B, 20261202):
    p = norm.sf(-np.sort(-Z, axis=1))             # ascending p
    n = len(Z); statL[o:o + n] = (N * p / kk).min(1); Pg[o:o + n] = p[:, K - 1]; o += n
lamL = np.sort(statL)[int(np.ceil(ALPHA * B)) - 1]
tL = lamL * kk / N
h = B // 2
Fs = np.sort(Pg[:h], axis=0)                       # first half: empirical distribution F_k
Lam = np.empty(B - h)
for j, k in enumerate(K):
    Lam = np.minimum(Lam, np.searchsorted(Fs[:, j], Pg[h:, j], side='right') / h) if j else np.searchsorted(Fs[:, j], Pg[h:, j], side='right') / h
lamQ = np.sort(Lam)[int(np.ceil(ALPHA * (B - h))) - 1]
mq = int(np.floor(h * lamQ + 1e-9))
tQ = Fs[mq - 1, :]                                  # t_k = F_k^{-1}(lamQ): the mq-th order statistic of the first half
print('lamL', lamL, 'lamQ', lamQ, 'mq', mq, flush=True)
# check on independent null draws
n2 = 20000; hit = np.zeros(2); o = 0; hitc = np.zeros(2)
for Z in null_draws(ctx, n2, 777):
    p = norm.sf(-np.sort(-Z, axis=1))
    hit[0] += ((p <= tL[None, :]).any(1)).sum()
    hit[1] += ((p[:, K - 1] <= tQ[None, :]).any(1)).sum()
cal = dict(B=B, lamL=float(lamL), lamQ=float(lamQ), mq=mq, check_n=n2, check_L=float(hit[0] / n2), check_Q=float(hit[1] / n2),
           mc_se=float(np.sqrt(ALPHA * (1 - ALPHA) / n2)), tQ=[float(x) for x in tQ], K=[int(x) for x in K],
           tL_first=[float(x) for x in tL[:10]])
cal['simes_k'] = [float(ALPHA * k / N) for k in K]; cal['holm_k'] = float(ALPHA / N)
json.dump(cal, open(OUT / 'calibration.json', 'w'), ensure_ascii=False, indent=1)
np.savez(OUT / 'thresholds.npz', tL=tL, tQ=tQ, K=K, lamL=lamL, lamQ=lamQ)
print(json.dumps({k: v for k, v in cal.items() if k not in ('tQ', 'simes_k', 'tL_first')}, ensure_ascii=False), 'sec', round(time.time() - t0), flush=True)
