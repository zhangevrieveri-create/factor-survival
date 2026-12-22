"""Block-symmetrized global-null diagnostic (Section V.B).
Multiplies each 12-month calendar block of the common-month resampled panel by
a shared Rademacher sign (+/-1) across all cells, removing skewness while
preserving heavy tails, serial correlation, unequal windows, and the full
cross-cell correlation matrix.
"""
import json, time
import numpy as np
from paths import RES
from dgp import CtxB
from common_months import CommonMonths
from methods.bme import nw_stats, ALPHA
from pvariants import v6_cal_grids


def main(reps=500, B=50000, ell=12):
    t0 = time.time()
    ctx = CtxB(); ctx._setup_fold()
    cm = CommonMonths(ctx.X, ell)
    n, N = ctx.X.shape
    nb = (n + ell - 1) // ell
    counts = [0, 0, 0, 0, 0]  # Holm, Simes, k1, k3, k5
    for b in range(reps):
        rng = np.random.default_rng(20261203 + b)
        Xs = cm.resample(rng)
        signs = np.random.default_rng(20269900 + b).choice([-1.0, 1.0], size=nb)
        Xs = Xs * np.repeat(signs, ell)[:n, None]
        mean, se, T, E, valid = nw_stats(Xs)
        keep = (T >= 60) & (se > 0)
        pobs, cals = v6_cal_grids(Xs, rng, B, ell, [1, 3, 5], valid=keep, b=False)
        p = np.where(keep, pobs, 1.0)
        sp = np.sort(p)
        if sp[0] <= ALPHA / N:
            counts[0] += 1
        if (sp <= ALPHA * np.arange(1, N + 1) / N).any():
            counts[1] += 1
        for idx, km in enumerate((1, 3, 5), start=2):
            cal = cals[km]
            if int(max(0, (np.searchsorted(sp, cal['tQ'], side='right') - cal['K'] + 1).max())) > 0:
                counts[idx] += 1
    out = dict(
        n=reps,
        Holm=counts[0] / reps,
        Simes=counts[1] / reps,
        FLOOR_k1=counts[2] / reps,
        FLOOR_k3=counts[3] / reps,
        FLOOR_k5=counts[4] / reps,
        counts=counts,
        sec=round(time.time() - t0, 1),
    )
    out_path = RES / 'sim' / 'sym_s0_exact.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
