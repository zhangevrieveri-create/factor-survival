"""Simulation metrics: theme-layer breadth, partial conjunction assuming independent regions (Benjamini-Heller) with BH."""
import numpy as np
from scipy.stats import norm
from mt_lib import bh_reject
from methods.theme_pc import pc_p_mult, pc_p_bonf, breadth

ALPHA = 0.05


def trpos_factor(delta, st):
    pos = delta > 0; tp = np.zeros(st.F, int)
    for k in range(4):
        ok = st.fpad[:, k] >= 0
        tp[ok] += pos[st.fpad[ok, k]]
    return tp


def m2_fdr(Z, delta, st):
    """Partial conjunction with r = 2 treating regions as independent studies: S = sum of the 2nd..n_j-th largest Z,
    p = sf(S / sqrt(n_j - 1)), BH across factors. Returns (number rejected, false-rejection proportion, any false rejection)."""
    F = st.F
    zf = np.full((F, 4), -99.0)
    for k in range(4):
        ok = st.fpad[:, k] >= 0
        zf[ok, k] = Z[st.fpad[ok, k]]
    zd = -np.sort(-zf, axis=1)
    nj = st.nj; ok = nj >= 2
    kk = np.arange(4)[None, :]
    msk = (kk >= 1) & (kk < nj[:, None])
    S = np.where(msk, zd, 0).sum(1)
    p2 = np.where(ok, norm.sf(S / np.sqrt(np.maximum(nj - 1, 1))), 1.0)
    rej = bh_reject(p2[None, :], ok)[0]
    tp = trpos_factor(delta, st)
    fa = int((rej & (tp < 2)).sum())
    return int(rej.sum()), fa / max(1, int(rej.sum())), int(fa > 0)


def theme_L(tobs, Tstar, alpha):
    """tobs: observed statistics (length n); Tstar: (B, n) null draws. Fixed order r = 1, 2, ...; stop at the first non-rejection.
    Returns (L_mult, L_bonf)."""
    n = len(tobs); Lm = 0
    for r in range(1, n + 1):
        if pc_p_mult(tobs, Tstar, r) <= alpha: Lm += 1
        else: break
    Lb = 0
    for r in range(1, n + 1):
        if pc_p_bonf(tobs, r) <= alpha: Lb += 1
        else: break
    return Lm, Lb


def theme_L_rank(tobs, Tstar, alpha):
    """As theme_L, but the Bonferroni-type version uses bootstrap marginal p-values (1 + #{T* >= t}) / (B + 1) instead of normal tails.
    The multiplier-bootstrap partial conjunction is unchanged."""
    Lm, _ = theme_L(tobs, Tstar, alpha)
    n = len(tobs); B = Tstar.shape[0]
    p = np.sort((1.0 + (Tstar >= tobs[None, :]).sum(0)) / (B + 1.0))
    Lb = 0
    for r in range(1, n + 1):
        if min(1.0, (n - r + 1) * p[r - 1]) <= alpha: Lb += 1
        else: break
    return Lm, Lb
