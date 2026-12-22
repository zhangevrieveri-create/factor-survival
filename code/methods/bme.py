"""FLOOR core (code name BME-Q): threshold-curve (envelope) lower bounds, calibration and null distributions.
BME-Q = quantile template (the FLOOR threshold curve), BME-L = linear template.
Null distribution with calendar-month multipliers xi: T*_c = [(1/T_c) sum_t xi_t E_{t,c}] / se_c, p*_c = 1 - Phi(T*_c).
"""
import math
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata

GRIDK = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200])
UNITS = ['usa', 'developed', 'emerging', 'frontier']
RS = (1, 2, 3, 4)
ALPHA = 0.05


# ---------------------------------------------------------------- structure of the cell family
class Struct:
    """cells: table with columns factor, theme, unit (row order = cell order)."""
    def __init__(self, cells):
        c = cells.reset_index(drop=True)
        self.cells = c; self.m = len(c)
        self.uidx = c.unit.map({u: i for i, u in enumerate(UNITS)}).to_numpy()
        self.factors = list(dict.fromkeys(c.factor)); self.F = len(self.factors)
        self.themes = sorted(set(c.theme)); self.T = len(self.themes)
        tmap = {t: i for i, t in enumerate(self.themes)}
        fmap = {f: i for i, f in enumerate(self.factors)}
        self.fidx = c.factor.map(fmap).to_numpy()
        self.tidx = c.theme.map(tmap).to_numpy()
        self.fth = np.zeros(self.F, int)
        self.fth[self.fidx] = self.tidx
        self.fpad = -np.ones((self.F, 4), int); self.nj = np.zeros(self.F, int)
        for i, f in enumerate(self.fidx):
            self.fpad[f, self.nj[f]] = i; self.nj[f] += 1
        self.cellsets = ([('all', np.ones(self.m, bool))] + [(f'u_{u}', self.uidx == i) for i, u in enumerate(UNITS)]
                         + [(f't_{t}', self.tidx == i) for i, t in enumerate(self.themes)])
        self.cellsets_tu = [(f'tu_{t}|{u}', (self.tidx == i) & (self.uidx == j)) for i, t in enumerate(self.themes) for j, u in enumerate(UNITS)]
        self.cellsets_tu = [(n, mk) for n, mk in self.cellsets_tu if mk.any()]
        self.fsets = {}
        for r in RS:
            ok = self.nj >= r
            self.fsets[r] = [('all', np.nonzero(ok)[0])] + [(f't_{t}', np.nonzero(ok & (self.fth == i))[0]) for i, t in enumerate(self.themes)]
        self.cnames = [n for n, _ in self.cellsets]
        self.fnames = [n for n, _ in self.fsets[1]]


def pad_p(p, st):
    pf = np.full((st.F, 4), np.inf)
    for k in range(4):
        ok = st.fpad[:, k] >= 0
        pf[ok, k] = p[st.fpad[ok, k]]
    return pf


def true_counts(delta, st):
    """delta: [B, m] -> true cell-level counts {name: [B]} and factor-level counts {(r, name): [B]}."""
    pos = delta > 0; B = len(delta)
    tc = {n: pos[:, mk].sum(1) for n, mk in st.cellsets}
    pad = np.zeros((B, st.F, 4), bool)
    for k in range(4):
        ok = st.fpad[:, k] >= 0
        pad[:, ok, k] = pos[:, st.fpad[ok, k]]
    np_ = pad.sum(2)
    tf = {}
    for r in RS:
        for n, idx in st.fsets[r]: tf[(r, n)] = (np_[:, idx] >= r).sum(1)
    return tc, tf


# ---------------------------------------------------------------- FLOOR lower bounds
def bme_bounds(p, tk, ks, st, pf=None, extra_cellsets=None, with_factor=True):
    """Thresholds tk at ranks ks. Cell level: d(A) = max_k (#{c in A: p_c <= t_k} - k + 1)_+;
    factor level: K_r(G) = max_k (|G| - M_k). Returns (cell {name: d}, factor {(r, name): K})."""
    out_c = {}; out_f = {}
    sets = list(st.cellsets) + (list(extra_cellsets) if extra_cellsets else [])
    for n, mk in sets:
        sp = np.sort(p[mk])
        cnt = np.searchsorted(sp, tk, side='right')
        out_c[n] = int(max(0, (cnt - ks + 1).max()))
    if not with_factor: return out_c, out_f
    if pf is None: pf = pad_p(p, st)
    cj = (pf[None, :, :] <= tk[:, None, None]).sum(2)  # [K, F]
    for r in RS:
        a = np.clip(cj - r + 1, 0, None)
        for n, idx in st.fsets[r]:
            if len(idx) == 0:
                out_f[(r, n)] = 0; continue
            sub = np.sort(a[:, idx], axis=1)
            cs = np.cumsum(sub, axis=1)
            M = (cs <= (ks - 1)[:, None]).sum(1)
            out_f[(r, n)] = int((len(idx) - M).max())
    return out_c, out_f


# ---------------------------------------------------------------- panel and Newey-West statistics
def nw_stats(X):
    """X: n x N calendar panel (NaN = missing). Returns mean, se (Newey-West, as data.nw_t), T,
    E (demeaned, missing months = 0) and the validity mask."""
    valid = ~np.isnan(X)
    T = valid.sum(0); Tm = np.maximum(T, 1)
    mean = np.where(valid, X, 0.0).sum(0) / Tm
    E = np.where(valid, X - mean, 0.0)
    L = np.floor(4 * (Tm / 100) ** (2 / 9)).astype(int)
    lrv = (E * E).sum(0) / Tm
    for j in range(1, int(L.max()) + 1):
        g = (E[j:] * E[:-j]).sum(0) / Tm
        lrv = lrv + 2 * (1 - j / (L + 1)) * g * (j <= L)
    se = np.sqrt(np.maximum(lrv, 0) / Tm)
    return mean, se, T, E, valid


def block_sums(E, ell):
    """E: n x N -> block sums nb x N (row i belongs to block i // ell)."""
    n, N = E.shape; nb = -(-n // ell)
    Ep = np.zeros((nb * ell, N)); Ep[:n] = E
    return Ep.reshape(nb, ell, N).sum(1)


def make_panel(xs, keys, M0, M1):
    """xs: key -> (m, x); returns the n x N panel (row = month - M0)."""
    X = np.full((M1 - M0 + 1, len(keys)), np.nan)
    for j, k in enumerate(keys):
        m, x = xs[k]; X[np.asarray(m, int) - M0, j] = x
    return X


# ---------------------------------------------------------------- calibration
def dwb_draw(rng, B, n, ell):
    """Dependent wild bootstrap multipliers (Shao 2010): xi_t = ell^{-1/2} sum_{s=0}^{ell-1} eta_{t-s}, eta iid N(0,1);
    the autocorrelation is the Bartlett kernel. Shape (B, n), indexed by calendar month."""
    cs = np.cumsum(rng.standard_normal((B, n + ell - 1)), axis=1)
    prev = np.concatenate([np.zeros((B, 1)), cs[:, :n - 1]], axis=1)
    return (cs[:, ell - 1:] - prev) / math.sqrt(ell)


class Mult:
    """Null multipliers. mode = 'dwb' (dependent wild bootstrap) or 'block' (block multipliers). n: number of calendar months."""
    def __init__(self, mode, ell, n):
        assert mode in ('dwb', 'block'); self.mode, self.ell, self.n = mode, ell, n

    def W(self, E, T, se):
        """Turn demeaned series E (n x N, missing = 0) into W so that T* = xi @ W; columns with T*se = 0 are protected by the caller."""
        den = (T * se)[None, :]
        return (block_sums(E, self.ell) if self.mode == 'block' else E) / den

    def draw(self, rng):
        """Returns draw(k) -> (k, rows) multiplier sampler."""
        if self.mode == 'block':
            nb = -(-self.n // self.ell)
            return lambda k: rng.standard_normal((k, nb))
        return lambda k: dwb_draw(rng, k, self.n, self.ell)


def calibrate(W, xi, K=GRIDK, alpha=ALPHA, valid=None, chunk=5000, B=None):
    """W: matrix with T* = xi @ W; xi: B x rows array, or a function draw(k) (then B must be given). valid: boolean of length N;
    cells with False get p* = 1. Returns dict: tL (= lamL * k, k = 1..Nv), ksL, K, tQ (thresholds at the grid K), lamL, lamQ, mq, Nv."""
    if callable(xi): B = int(B); draw = xi
    else: B = xi.shape[0]; draw = None
    N = W.shape[1]
    Nv = N if valid is None else int(valid.sum())
    K = np.asarray(K); K = K[K <= Nv]
    kk = np.arange(1, Nv + 1)
    pg = np.empty((B, len(K))); stat = np.empty(B)
    for s in range(0, B, chunk):
        T = (draw(min(chunk, B - s)) if draw else xi[s:s + chunk]) @ W
        if valid is not None: T[:, ~valid] = -40.0
        Ts = -np.sort(-T, axis=1)[:, :Nv]
        p = ndtr(-Ts)
        pg[s:s + chunk] = p[:, K - 1]; stat[s:s + chunk] = (p / kk).min(1)
    lamL = np.sort(stat)[int(math.ceil(alpha * B)) - 1]
    h = B // 2
    Fs = np.sort(pg[:h], axis=0)
    piv = np.full(B - h, np.inf)
    for j in range(len(K)):
        piv = np.minimum(piv, np.searchsorted(Fs[:, j], pg[h:, j], side='right') / h)
    lamQ = np.sort(piv)[int(math.ceil(alpha * (B - h))) - 1]
    mq = int(np.floor(h * lamQ + 1e-9))
    tQ = Fs[mq - 1, :] if mq >= 1 else np.zeros(len(K))
    return dict(tL=lamL * kk, ksL=kk, K=K, tQ=tQ, lamL=float(lamL), lamQ=float(lamQ), mq=mq, Nv=Nv)


# ---------------------------------------------------------------- bootstrap rank p-values
def null_T(W, draw, B, chunk=5000):
    """Null draws T* (B x N) = xi @ W, with xi supplied in chunks by draw(k)."""
    out = np.empty((B, W.shape[1]))
    for s in range(0, B, chunk):
        out[s:s + chunk] = draw(min(chunk, B - s)) @ W
    return out


def rank_p_obs(T, tobs):
    """Observed bootstrap p-value: p_c = (1 + #{b: T*_{c,b} >= t_c}) / (B + 1). T: B x N; tobs: length N."""
    return (1.0 + (T >= tobs[None, :]).sum(0)) / (T.shape[0] + 1.0)


def rank_p_null(T):
    """Null p-values: each draw of each cell is converted to its own rank p-value, (1 + #{b' != b: T*_{c,b'} >= T*_{c,b}}) / (B + 1)."""
    return rankdata(-T, axis=0, method='ordinal') / (T.shape[0] + 1.0)


def _finish(pg, stat, K, Nv, alpha):
    B = len(stat); kk = np.arange(1, Nv + 1)
    lamL = np.sort(stat)[int(math.ceil(alpha * B)) - 1]
    h = B // 2
    Fs = np.sort(pg[:h], axis=0)
    piv = np.full(B - h, np.inf)
    for j in range(len(K)):
        piv = np.minimum(piv, np.searchsorted(Fs[:, j], pg[h:, j], side='right') / h)
    lamQ = np.sort(piv)[int(math.ceil(alpha * (B - h))) - 1]
    mq = int(np.floor(h * lamQ + 1e-9))
    tQ = Fs[mq - 1, :] if mq >= 1 else np.zeros(len(K))
    return dict(tL=lamL * kk, ksL=kk, K=K, tQ=tQ, lamL=float(lamL), lamQ=float(lamQ), mq=mq, Nv=Nv)


def calibrate_p(P, K=GRIDK, alpha=ALPHA, valid=None, chunk=10000):
    """P: matrix of null p-values (B x N, e.g. from rank_p_null); cells with valid False get p* = 1.
    The first and second halves of the draws play different roles (as in calibrate)."""
    B, N = P.shape
    Nv = N if valid is None else int(valid.sum())
    K = np.asarray(K); K = K[K <= Nv]; kk = np.arange(1, Nv + 1)
    pg = np.empty((B, len(K))); stat = np.empty(B)
    for s in range(0, B, chunk):
        Q = P[s:s + chunk].copy()
        if valid is not None: Q[:, ~valid] = 1.0
        Q = np.sort(Q, axis=1)[:, :Nv]
        pg[s:s + chunk] = Q[:, K - 1]; stat[s:s + chunk] = (Q / kk).min(1)
    return _finish(pg, stat, K, Nv, alpha)


# ---------------------------------------------------------------- Gaussian copula null (V6)
def dwb_corr(E, ell):
    """Correlation matrix of the unstudentized numerators xi @ E under the dependent wild bootstrap: S = E' K E with K the
    Bartlett kernel of bandwidth ell, computed by shifted sums. Columns with zero diagonal (all missing or constant) get
    zero off-diagonal entries and a unit diagonal."""
    n, N = E.shape
    KE = E.copy()   # h = 0
    for h in range(1, ell):
        w = 1.0 - h / ell
        if h >= n: break
        KE[h:] += w * E[:n - h]    # shift(E, +h)
        KE[:n - h] += w * E[h:]    # shift(E, -h)
    S = E.T @ KE
    d = np.diag(S).copy(); ok = d > 0
    sd = np.sqrt(np.where(ok, d, 1.0))
    C = S / np.outer(sd, sd)
    C[~ok, :] = 0.0; C[:, ~ok] = 0.0
    C[np.arange(N), np.arange(N)] = 1.0
    return C


def calibrate_gauss(C, rng, Bz, K=GRIDK, alpha=ALPHA, valid=None, chunk=5000):
    """Z ~ N(0, C) (Cholesky), p* = Phibar(Z), drawn in chunks (Bz draws); cells with valid False get p* = 1. The rest follows calibrate_p (via _finish)."""
    N = C.shape[0]
    Lc = np.linalg.cholesky(C)
    Nv = N if valid is None else int(valid.sum())
    K = np.asarray(K); K = K[K <= Nv]; kk = np.arange(1, Nv + 1)
    pg = np.empty((Bz, len(K))); stat = np.empty(Bz)
    for s in range(0, Bz, chunk):
        k = min(chunk, Bz - s)
        Q = ndtr(-(rng.standard_normal((k, N)) @ Lc.T))
        if valid is not None: Q[:, ~valid] = 1.0
        Q = np.sort(Q, axis=1)[:, :Nv]
        pg[s:s + k] = Q[:, K - 1]; stat[s:s + k] = (Q / kk).min(1)
    return _finish(pg, stat, K, Nv, alpha)


# ---------------------------------------------------------------- sub-grids (k0)
def calibrate_gauss_grids(C, rng, Bz, kmins=(1, 3, 5), K=GRIDK, alpha=ALPHA, valid=None, chunk=5000):
    """Uses random numbers exactly as calibrate_gauss; after the draws, for each kmin only the thresholds with K >= kmin go to _finish.
    Returns {kmin: cal}."""
    N = C.shape[0]
    Lc = np.linalg.cholesky(C)
    Nv = N if valid is None else int(valid.sum())
    K = np.asarray(K); K = K[K <= Nv]; kk = np.arange(1, Nv + 1)
    pg = np.empty((Bz, len(K))); stat = np.empty(Bz)
    for s in range(0, Bz, chunk):
        k = min(chunk, Bz - s)
        Q = ndtr(-(rng.standard_normal((k, N)) @ Lc.T))
        if valid is not None: Q[:, ~valid] = 1.0
        Q = np.sort(Q, axis=1)[:, :Nv]
        pg[s:s + k] = Q[:, K - 1]; stat[s:s + k] = (Q / kk).min(1)
    out = {}
    for km in kmins:
        sel = K >= km
        out[int(km)] = _finish(pg[:, sel], stat, K[sel], Nv, alpha)
    return out
