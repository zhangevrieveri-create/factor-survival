"""t-statistic-level benchmark bounds (Simes closed testing M3, Holm, factor-level M5/M1) and the context used to calibrate the t-statistic design."""
import numpy as np, pandas as pd
from scipy.stats import norm
from paths import DATA, RES
from mt_lib import hommel_h, d_bound, holm_reject, alpha_h, simes_closed   # noqa

R2 = RES / 'tstat_inputs'
UNITS = ['usa', 'developed', 'emerging', 'frontier']
ALPHA = 0.05
LAM = 0.05
RS = (1, 2, 3, 4)
GRIDK = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200])


class Ctx:
    """Post-publication cells (T >= 60), their correlation matrix R (shrunk by LAM towards the identity) and set structure."""
    def __init__(self, lam=LAM):
        c = pd.read_csv(R2 / 'cells_post_pub.csv')
        R = np.load(R2 / 'R_post_pub.npy')
        lab = pd.read_csv(DATA / 'raw/jkp_cluster_labels/Cluster Labels.csv').set_index('characteristic').cluster
        self.cells = c; self.m = len(c)
        self.R = (1 - lam) * R + lam * np.eye(self.m)
        self.Lc = np.linalg.cholesky(self.R)
        self.uidx = c.unit.map({u: i for i, u in enumerate(UNITS)}).to_numpy()
        self.factors = list(dict.fromkeys(c.factor)); self.F = len(self.factors)
        self.themes = sorted(set(lab[f] for f in self.factors)); self.T = len(self.themes)
        tmap = {t: i for i, t in enumerate(self.themes)}
        self.fth = np.array([tmap[lab[f]] for f in self.factors])
        self.tidx = self.fth[c.factor.map({f: i for i, f in enumerate(self.factors)}).to_numpy()]
        self.fidx = c.factor.map({f: i for i, f in enumerate(self.factors)}).to_numpy()
        self.fpad = -np.ones((self.F, 4), int); self.nj = np.zeros(self.F, int)
        for i, f in enumerate(self.fidx):
            self.fpad[f, self.nj[f]] = i; self.nj[f] += 1
        # cell-level sets
        self.cellsets = ([('all', np.ones(self.m, bool))] + [(f'u_{u}', self.uidx == i) for i, u in enumerate(UNITS)]
                         + [(f't_{t}', self.tidx == i) for i, t in enumerate(self.themes)])
        # factor-level sets (each r on the factors with n_j >= r)
        self.fsets = {}
        for r in RS:
            ok = self.nj >= r
            self.fsets[r] = [('all', np.nonzero(ok)[0])] + [(f't_{t}', np.nonzero(ok & (self.fth == i))[0]) for i, t in enumerate(self.themes)]
        self.cnames = [n for n, _ in self.cellsets]
        self.fnames = [n for n, _ in self.fsets[1]]


def pad_p(p, ctx):
    """p: [m] -> [F, 4], padded with inf."""
    pf = np.full((ctx.F, 4), np.inf)
    for k in range(4):
        ok = ctx.fpad[:, k] >= 0
        pf[ok, k] = p[ctx.fpad[ok, k]]
    return pf


def bench_bounds(p, Z, ctx, pf=None):
    """M3 (Simes closed testing), M3h (Hommel-adjusted), Holm (cells); M5, M5h (factor level, Simes on Bonferroni partial-conjunction p),
    M1 (factor level, Holm). Returns dict[method] -> (cell dict or None, factor dict or None)."""
    m = ctx.m
    masks = [mk for _, mk in ctx.cellsets]
    res = {}
    for tag, al in (('M3', ALPHA), ('M3h', alpha_h(m))):
        ds = simes_closed(p, masks, al)
        res[tag] = (dict(zip(ctx.cnames, ds)), None)
    rej = holm_reject(p[None, :], np.ones(m, bool))[0]
    res['Holm'] = ({n: int(rej[mk].sum()) for n, mk in ctx.cellsets}, None)
    # factor-level Bonferroni partial-conjunction p-values
    zf = np.full((ctx.F, 4), -99.0)
    for k in range(4):
        ok = ctx.fpad[:, k] >= 0
        zf[ok, k] = Z[ctx.fpad[ok, k]]
    zd = -np.sort(-zf, axis=1)
    f5 = {}; f5h = {}; f1 = {}
    for r in RS:
        ok = ctx.nj >= r
        P1 = np.where(ok, np.minimum(1.0, (ctx.nj - r + 1) * norm.sf(zd[:, r - 1])), 1.0)
        idxs = [idx for _, idx in ctx.fsets[r]]
        mf = []
        for idx in idxs:
            mk = np.zeros(ctx.F, bool); mk[idx] = True; mf.append(mk[ok])
        pv = P1[ok]
        for tag, dd, al in (('M5', f5, ALPHA), ('M5h', f5h, alpha_h(int(ok.sum())))):
            ds = simes_closed(pv, mf, al)
            for (n, _), d in zip(ctx.fsets[r], ds): dd[(r, n)] = d
        rj = holm_reject(P1[None, :], ok)[0]
        for n, idx in ctx.fsets[r]: f1[(r, n)] = int(rj[idx].sum())
    res['M5'] = (None, f5); res['M5h'] = (None, f5h); res['M1'] = (None, f1)
    return res


def null_draws(ctx, B, seed, chunk=5000):
    rng = np.random.default_rng(seed)
    for s in range(0, B, chunk):
        n = min(chunk, B - s)
        yield rng.standard_normal((n, ctx.m)) @ ctx.Lc.T
