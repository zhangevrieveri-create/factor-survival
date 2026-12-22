"""Theme layer: partial-conjunction p-values (multiplier bootstrap, Bonferroni type, Gaussian copula type) and the breadth L_g."""
import itertools
import numpy as np
from scipy.stats import norm


def pc_p_mult(tobs, Tstar, r):
    """Partial-conjunction p-value (multiplier bootstrap): for every subset S of size n-r+1,
    p_S = (1 + #{b: max_S T* >= T_(r)}) / (B + 1); the maximum over S. tobs: length n; Tstar: (B, n)."""
    n = len(tobs); B = Tstar.shape[0]
    tr = np.sort(tobs)[::-1][r - 1]
    best = 0.0
    for S in itertools.combinations(range(n), n - r + 1):
        mx = Tstar[:, list(S)].max(1)
        best = max(best, (1 + np.sum(mx >= tr)) / (B + 1))
    return best


def pc_p_bonf(tobs, r):
    n = len(tobs)
    p = np.sort(norm.sf(tobs))
    return min(1.0, (n - r + 1) * p[r - 1])


def breadth(pvals, alpha):
    """Fixed order r = 1, 2, ...: continue while p_r <= alpha, stop at the first non-rejection. Returns L. pvals[0] corresponds to r = 1."""
    L = 0
    for p in pvals:
        if p <= alpha: L += 1
        else: break
    return L


def pc_p_gauss(p, C, r):
    """Gaussian-copula partial-conjunction p-value. p: one-sided p-values (length n); C: n x n correlation matrix;
    x = r-th smallest p, z = Phi^{-1}(1 - x); maximum over subsets S of size n-r+1 of 1 - Phi_S(z, ..., z; C_S)
    (x for |S| = 1; 1 if x >= 0.5)."""
    from scipy.stats import multivariate_normal
    p = np.asarray(p); n = len(p); x = np.sort(p)[r - 1]
    if x >= 0.5: return 1.0
    z = norm.isf(x); best = 0.0
    for S in itertools.combinations(range(n), n - r + 1):
        if len(S) == 1: v = x
        else:
            CS_ = np.asarray(C)[np.ix_(S, S)]
            v = 1.0 - multivariate_normal.cdf(np.full(len(S), z), mean=np.zeros(len(S)), cov=CS_, allow_singular=True, abseps=1e-5, releps=1e-5)
        best = max(best, v)
    return float(best)
