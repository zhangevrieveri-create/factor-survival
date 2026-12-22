"""Single-cell p-value conventions and null distributions (variants V1-V6), used in the scale diagnostics and the simulations.
Input: a calendar panel (n x N, NaN = missing); output: observed p-values (length N) and a null p-value matrix P* (B x N).
V1: Newey-West normal p; null p = normal tail of the unstudentized dependent-wild-bootstrap T* (= xi @ (E / (T se))).
V2: rank p of the unstudentized dependent wild bootstrap (observed and null).
V3: studentized dependent wild bootstrap: in every draw se* is recomputed with the same Newey-West formula on x*_t = xi_t (x_t - xbar),
    T* = mean* / se*; observed and null p-values are rank p-values of the T* distribution.
V4: EWC variance (nu = floor(0.4 T^{2/3}) cosine bases) and t_nu p-value; null p = t_nu tail of the studentized dependent-wild-bootstrap EWC t.
V5: observed p as V4; null from the studentized dependent wild bootstrap EWC t, converted cell by cell to rank p over all B draws
    (borrows only the dependence structure of the bootstrap draws; margins uniform).
V6: observed p as V4; null = Gaussian copula with the closed-form correlation of the dependent-wild-bootstrap numerators plus a ridge (v6_cal)."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import t as tdist
from methods.bme import nw_stats, dwb_draw, rank_p_obs, rank_p_null


def nw_lags(T):
    return np.floor(4 * (np.maximum(T, 1) / 100) ** (2 / 9)).astype(int)


def studentized_T(E, valid, T, rng, B, ell, bs=None):
    """Studentized dependent wild bootstrap: returns (B, N) T* = mean* / se* (se* recomputed on the bootstrap data with the same
    Newey-West formula and lag rule)."""
    n, N = E.shape; L = nw_lags(T); Lmax = int(L.max()); Tm = np.maximum(T, 1)
    bs = bs or max(1, int(3e6 // (n * N)))
    out = np.empty((B, N)); vm = valid[None].astype(float)
    for s in range(0, B, bs):
        k = min(bs, B - s)
        xi = dwb_draw(rng, k, n, ell)
        xs = xi[:, :, None] * E[None]
        m = xs.sum(1) / Tm
        es = (xs - m[:, None, :]) * vm
        lrv = (es * es).sum(1) / Tm
        for j in range(1, Lmax + 1):
            g = (es[:, j:, :] * es[:, :-j, :]).sum(1) / Tm
            lrv = lrv + 2 * (1 - j / (L + 1)) * g * (j <= L)
        out[s:s + k] = m / np.sqrt(np.maximum(lrv, 1e-300) / Tm)
    return out


class EWC:
    """Equal-weighted cosine variance estimator: every cell uses nu_c = floor(0.4 T_c^{2/3}) cosine bases on its own valid months;
    Lambda = column sums of G (observed) or xi @ G (bootstrap)."""
    def __init__(self, valid):
        n, N = valid.shape; T = valid.sum(0); self.T = T; self.nu = np.maximum(1, np.floor(0.4 * T ** (2 / 3)).astype(int))
        tot = int(self.nu.sum()); C = np.zeros((n, tot)); self.starts = np.zeros(N, int); self.cell = np.zeros(tot, int); o = 0
        for c in range(N):
            idx = np.nonzero(valid[:, c])[0]; Tc = len(idx); v = self.nu[c]
            j = np.arange(1, v + 1)[None, :]; s = np.arange(1, Tc + 1)[:, None]
            C[idx, o:o + v] = np.sqrt(2.0 / Tc) * np.cos(np.pi * j * (s - 0.5) / Tc)
            self.starts[c] = o; self.cell[o:o + v] = c; o += v
        self.C = C

    def G(self, E): return self.C * E[:, self.cell]

    def se_from_lambda(self, L2):
        """L2: (..., tot) array of Lambda^2; returns (..., N) se = sqrt((1/nu) sum Lambda^2 / T)."""
        s = np.add.reduceat(L2, self.starts, axis=-1)
        return np.sqrt(s / self.nu / np.maximum(self.T, 1))


def variant(name, X, rng, B, ell, ewc=None, bs=None):
    """Returns (pobs, Pstar)."""
    mean, se, T, E, valid = nw_stats(X); n, N = X.shape
    tobs = mean / se
    if name in ('V1', 'V2'):
        xi = dwb_draw(rng, B, n, ell) if B * n * 8 < 6e8 else None
        W = E / (T * se)[None, :]
        Tm = np.empty((B, N))
        for s in range(0, B, 5000): Tm[s:s + 5000] = dwb_draw(rng, min(5000, B - s), n, ell) @ W
        if name == 'V1': return ndtr(-tobs), ndtr(-Tm)
        return rank_p_obs(Tm, tobs), rank_p_null(Tm)
    if name == 'V3':
        Ts = studentized_T(E, valid, T, rng, B, ell, bs)
        return rank_p_obs(Ts, tobs), rank_p_null(Ts)
    if name in ('V4', 'V5'):
        ewc = ewc or EWC(valid); Gm = ewc.G(E)
        se_o = ewc.se_from_lambda(Gm.sum(0) ** 2); nu = ewc.nu
        pobs = tdist.sf(mean / se_o, nu)
        P = np.empty((B, N)); Tstar = np.empty((B, N)) if name == 'V5' else None; Eb = E / np.maximum(T, 1)[None, :]
        for s in range(0, B, 2000):
            k = min(2000, B - s); xi = dwb_draw(rng, k, n, ell)
            m = xi @ Eb; Lam = xi @ Gm
            tt = m / ewc.se_from_lambda(Lam ** 2)
            if name == 'V5': Tstar[s:s + k] = tt
            else: P[s:s + k] = tdist.sf(tt, nu[None, :])
        if name == 'V5': P = rank_p_null(Tstar)
        return pobs, P
    raise ValueError(name)


def v6_cal(X, rng, Bz, ell, ewc=None, ridge=0.05, valid=None, b=False):
    """V6 (b = True: V6b, with ell = 1). Observed p identical to V4; null = Gaussian copula (closed-form correlation of the
    dependent-wild-bootstrap numerators plus ridge). valid: cells taking part (False: p* = 1), default all. Returns (pobs, cal)."""
    from methods.bme import dwb_corr, calibrate_gauss
    mean, se, T, E, vmask = nw_stats(X)
    ewc = ewc or EWC(vmask); Gm = ewc.G(E)
    se_o = ewc.se_from_lambda(Gm.sum(0) ** 2)
    pobs = tdist.sf(mean / se_o, ewc.nu)
    Ch = dwb_corr(E, 1 if b else ell)
    C = (1 - ridge) * Ch + ridge * np.eye(Ch.shape[0])
    return pobs, calibrate_gauss(C, rng, Bz, valid=valid)


def v6_cal_grids(X, rng, Bz, ell, kmins, ewc=None, ridge=0.05, valid=None, b=False):
    """Same as v6_cal (identical observed p and random-number stream) but calibrated with calibrate_gauss_grids; returns (pobs, {kmin: cal})."""
    from methods.bme import dwb_corr, calibrate_gauss_grids
    mean, se, T, E, vmask = nw_stats(X)
    ewc = ewc or EWC(vmask); Gm = ewc.G(E)
    se_o = ewc.se_from_lambda(Gm.sum(0) ** 2)
    pobs = tdist.sf(mean / se_o, ewc.nu)
    Ch = dwb_corr(E, 1 if b else ell)
    C = (1 - ridge) * Ch + ridge * np.eye(Ch.shape[0])
    return pobs, calibrate_gauss_grids(C, rng, Bz, kmins=kmins, valid=valid)
