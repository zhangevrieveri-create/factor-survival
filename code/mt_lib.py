"""Multiple-testing helpers on t-statistic level: Hommel shortcut, Simes closed bounds, Holm and Benjamini-Hochberg (batched over rows of p)."""
import numpy as np

ALPHA = 0.05


def hommel_h(p, alpha):
    """Hommel value: size of the largest set not rejected by Simes = max{k: k*p_(m-k+i) > i*alpha, i = 1..k}."""
    ps = np.sort(p); m = len(ps)
    ar = np.arange(1, m + 1) * alpha
    for k in range(m, 0, -1):
        if np.all(k * ps[m - k:] > ar[:k]):
            return k
    return 0


def d_bound(psub, h, alpha):
    """Lower bound on true discoveries in set S: d(S) = max_{1<=u<=|S|} {1 - u + #{c in S: h*p_c <= u*alpha}} (all rejected if h = 0)."""
    n = len(psub)
    if n == 0: return 0
    if h == 0: return n
    sp = np.sort(psub)
    u = np.arange(1, n + 1)
    cnt = np.searchsorted(sp, u * alpha / h, side='right')
    return int(max(0, (1 - u + cnt).max()))


def alpha_h(m, alpha=ALPHA):
    """Hommel-adjusted level valid under arbitrary dependence: alpha / sum_{k=1}^m 1/k."""
    return alpha / np.sum(1.0 / np.arange(1, m + 1))


def simes_closed(p, masks, alpha):
    """Hommel shortcut on p; returns d(S) for every mask."""
    h = hommel_h(p, alpha)
    return [d_bound(p[mk], h, alpha) for mk in masks]


def holm_reject(p, valid, alpha=ALPHA):
    """p: [B, F]; valid: [F] or [B, F] boolean; returns a [B, F] boolean array (invalid positions are never rejected)."""
    B, F = p.shape
    valid = np.broadcast_to(valid, p.shape)
    pp = np.where(valid, p, np.inf)
    o = np.argsort(pp, axis=1); ps = np.take_along_axis(pp, o, 1)
    me = valid.sum(1)[:, None]
    i = np.arange(F)[None, :]
    thr = alpha / np.maximum(me - i, 1)
    ok = (ps <= thr) & (i < me)
    ok = np.cumprod(ok, axis=1).astype(bool)
    rej = np.zeros_like(ok); np.put_along_axis(rej, o, ok, 1)
    return rej & valid


def bh_reject(p, valid, q=ALPHA):
    B, F = p.shape
    valid = np.broadcast_to(valid, p.shape)
    pp = np.where(valid, p, np.inf)
    o = np.argsort(pp, axis=1); ps = np.take_along_axis(pp, o, 1)
    me = valid.sum(1)[:, None]
    i = np.arange(1, F + 1)[None, :]
    ok = (ps <= i * q / np.maximum(me, 1)) & (i <= me)
    kmax = np.where(ok.any(1), F - np.argmax(ok[:, ::-1], axis=1), 0)  # largest i satisfying the condition
    sel = i <= kmax[:, None]
    rej = np.zeros_like(sel); np.put_along_axis(rej, o, sel, 1)
    return rej & valid
