"""Factor level: partial-conjunction p-values min{1, (n_j - r + 1) p_(r)}, Simes closed testing (Hommel shortcut) and Hommel-adjusted version."""
import numpy as np
from .cell_closed import simes_bounds, hommel_alpha, holm_reject


def pc_bonf_p(pcells, r):
    """pcells: p-values of the cells of one factor; r <= n. Returns min{1, (n-r+1) p_(r)} (p_(r) = r-th smallest)."""
    n = len(pcells)
    return min(1.0, (n - r + 1) * np.sort(pcells)[r - 1])


def factor_layer(pf, themes, r, alpha=0.05):
    """pf: dict factor -> array of cell p-values; themes: dict factor -> theme.
    Tests the factors with n_j >= r. Returns a list of dicts: family size, Simes/Hommel lower bounds (all factors and each theme), Holm rejections."""
    fl = [f for f in pf if len(pf[f]) >= r]
    if not fl: return None
    p = np.array([pc_bonf_p(pf[f], r) for f in fl])
    th = np.array([themes[f] for f in fl])
    names = ['all'] + sorted(set(th))
    masks = [np.ones(len(fl), bool)] + [th == g for g in sorted(set(th))]
    ds = simes_bounds(p, masks, alpha)
    dh = simes_bounds(p, masks, hommel_alpha(len(fl), alpha))
    rej = holm_reject(p, alpha)
    out = []
    for nm, mk, a, b in zip(names, masks, ds, dh):
        out.append(dict(set=nm, r=r, n_family=len(fl), n_set=int(mk.sum()), simes=int(a), hommel=int(b), holm=int((rej & mk).sum())))
    return out
