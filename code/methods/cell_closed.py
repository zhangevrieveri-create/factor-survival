"""Cell-level closed testing: Hommel shortcut for the Simes local test, Hommel-adjusted version valid under arbitrary dependence, and the Holm benchmark."""
import numpy as np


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


def hommel_alpha(m, alpha):
    """Version valid under arbitrary dependence: alpha divided by sum_{k=1}^m 1/k."""
    return alpha / np.sum(1.0 / np.arange(1, m + 1))


def simes_bounds(p, masks, alpha):
    h = hommel_h(p, alpha)
    return [d_bound(p[mk], h, alpha) for mk in masks]


def holm_reject(p, alpha):
    """Holm step-down; returns a boolean array."""
    p = np.asarray(p); m = len(p)
    o = np.argsort(p); ok = p[o] <= alpha / (m - np.arange(m))
    ok = np.cumprod(ok).astype(bool)
    rej = np.zeros(m, bool); rej[o] = ok
    return rej
