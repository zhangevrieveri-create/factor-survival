"""Data-generating processes. DGP A (t-statistic level): Z ~ N(delta, R_lambda). DGP B (return level): calendar-block resampling of the
cell panel plus a set mean."""
import numpy as np, pandas as pd
from methods.bme import Struct, make_panel, UNITS
from paths import DATA, RES

SCEN_A = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']


def make_delta(sc, rng, st, tobs):
    """delta (length m) for one replication. st: Struct; tobs: observed t-statistics (S1, S4)."""
    m = st.m; F = st.F
    if sc == 'S0': return np.zeros(m)
    base = np.maximum(0, 0.8 * tobs - 0.5)
    if sc == 'S1': return base.copy()
    if sc == 'S4':
        d = base.copy(); d[tobs < -1] = -1.5; return d
    if sc in ('S2', 'S3'):
        frac, val = (0.2, 3.0) if sc == 'S2' else (0.6, 1.0)
        k = int(round(frac * m)); d = np.zeros(m); d[rng.permutation(m)[:k]] = val; return d
    if sc == 'S5':   # least favourable for partial conjunction: one random cell per factor with delta = 6
        d = np.zeros(m); pick = (rng.random(F) * st.nj).astype(int)
        d[st.fpad[np.arange(F), pick]] = 6.0; return d
    if sc == 'S6':   # least favourable for themes: every theme gets one random region; all factors of the theme have delta = 4 there
        d = np.zeros(m)
        for i in range(st.T):
            us = np.unique(st.uidx[st.tidx == i]); u = us[rng.integers(len(us))]
            d[(st.tidx == i) & (st.uidx == u)] = 4.0
        return d
    if sc == 'S7':   # mixed breadth: k_j in {0,1,2,3} random cells per factor with delta = 6
        kj = rng.integers(0, 4, F); rnd = rng.random((F, 4)); rnd = np.where(st.fpad < 0, 2.0, rnd)
        rk = np.argsort(np.argsort(rnd, axis=1), axis=1)
        sel = (rk < kj[:, None]) & (st.fpad >= 0); d = np.zeros(m); d[st.fpad[sel]] = 6.0; return d
    raise ValueError(sc)


class CtxA:
    """DGP A: the post-publication cells (order of tstat_inputs/cells_post_pub.csv), R_lambda, theme-by-region aggregation."""
    def __init__(self, lam=0.05, Bth=4999, seed=424242):
        c = pd.read_csv(RES / 'tstat_inputs/cells_post_pub.csv')
        lab = pd.read_csv(DATA / 'raw/jkp_cluster_labels/Cluster Labels.csv').set_index('characteristic').cluster
        c['theme'] = c.factor.map(lab)
        self.st = Struct(c[['factor', 'theme', 'unit']]); st = self.st
        self.tobs = c.t_nw.to_numpy()
        R = np.load(RES / 'tstat_inputs/R_post_pub.npy')
        self.R = (1 - lam) * R + lam * np.eye(st.m); self.Lc = np.linalg.cholesky(self.R)
        # theme layer: aggregation matrix A (m x T*4)
        A = np.zeros((st.m, st.T * 4)); A[np.arange(st.m), st.tidx * 4 + st.uidx] = 1
        cov = A.T @ self.R @ A; nr = np.sqrt(np.diag(cov))
        self.A = A; self.Anorm = A / nr
        Cgu = cov / np.outer(nr, nr)
        rng = np.random.default_rng(seed)
        self.th_units = []; self.th_draws = []
        for i in range(st.T):
            us = [u for u in range(4) if A[:, i * 4 + u].any()]
            C = Cgu[np.ix_([i * 4 + u for u in us], [i * 4 + u for u in us])]
            self.th_units.append(us)
            self.th_draws.append(rng.standard_normal((Bth, len(us))) @ np.linalg.cholesky(C).T)


class CtxB:
    """DGP B: calendar panel of the post-publication cells in the four regions (each cell demeaned)."""
    def __init__(self):
        from data import Data
        D = Data(); cells, xs = D.cells('post_pub'); cells = cells.reset_index(drop=True)
        keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]
        self.st = Struct(cells[['factor', 'theme', 'unit']])
        self.cells = cells; self.tobs = cells.t0.to_numpy(); self.se_obs = cells.se_nw.to_numpy()
        M0 = min(xs[k][0].min() for k in keys); M1 = max(xs[k][0].max() for k in keys)
        X = make_panel(xs, keys, int(M0), int(M1))
        self.X = X - np.nanmean(X, axis=0)[None, :]
        self.n = X.shape[0]; self.M0 = int(M0); self.M1 = int(M1)
        st = self.st
        self.groups = [(i, u, np.nonzero((st.tidx == i) & (st.uidx == u))[0]) for i in range(st.T) for u in range(4)]
        self.groups = [g for g in self.groups if len(g[2])]
        # theme-by-region series: equal-weighted average of all cells present (a cell need not have 60 months), then demeaned;
        # the added mean follows the average over the cells present in each month
        V = (~np.isnan(self.X)).astype(float)
        Gind = np.zeros((st.m, len(self.groups)))
        for j, (i, u, cidx) in enumerate(self.groups): Gind[cidx, j] = 1.0
        self.Gind = Gind; self.V = V; self.cnt = V @ Gind
        Y = np.where(self.cnt > 0, np.where(np.isnan(self.X), 0.0, self.X) @ Gind / np.maximum(self.cnt, 1), np.nan)
        self.Y = Y - np.nanmean(Y, axis=0)[None, :]

    def _setup_fold(self):
        """Circular fold-back: s'(t) = window start + ((s(t) - start) mod T_c). For cells with missing months inside the window
        (about 120 cells) the fold-back runs over the rank of the valid month, s'(t) = the ((s(t) - start) mod T_c)-th valid month, so
        that the sample size is always T_c and never lands on a missing month; cells without gaps follow the formula exactly.
        The fold-back gives unequal weights to the source months, so every cell is demeaned again with these weights, which makes
        the true mean of the bootstrap world zero."""
        valid = ~np.isnan(self.X); n, N = valid.shape
        self.valid = valid; self.Tc = valid.sum(0)
        self.start = np.array([np.nonzero(valid[:, c])[0].min() for c in range(N)])
        self.VR = np.zeros((int(self.Tc.max()), N), int)
        for c in range(N):
            vr = np.nonzero(valid[:, c])[0]; self.VR[:len(vr), c] = vr
        Fall = self._fold(np.arange(n))
        Xc = np.empty_like(self.X)
        for c in range(N):
            w = np.bincount(Fall[:, c], minlength=n).astype(float)
            Xc[:, c] = self.X[:, c] - (w * np.where(valid[:, c], self.X[:, c], 0.0)).sum() / n
        self.Xc = Xc

    def _fold(self, idx):
        pos = (idx[:, None] - self.start[None, :]) % self.Tc[None, :]
        return self.VR[pos, np.arange(self.VR.shape[1])[None, :]]

    def resample_fold(self, rng, ell):
        """Returns the (n x N) resampled panel: missing pattern as in the data (sample sizes unchanged), values from the folded source months;
        all cells share the same source months idx."""
        if not hasattr(self, 'Xc'): self._setup_fold()
        idx = self.resample(rng, ell)
        F = self._fold(idx)
        Xs = self.Xc[F, np.arange(F.shape[1])[None, :]]
        return np.where(self.valid, Xs, np.nan)

    def resample(self, rng, ell):
        """Circular block resampling (start points uniform over all months, blocks wrap around the end so that every source month has equal
        weight). Returns row indices."""
        nb = -(-self.n // ell)
        starts = rng.integers(0, self.n, nb)
        return ((starts[:, None] + np.arange(ell)[None, :]) % self.n).ravel()[:self.n]
