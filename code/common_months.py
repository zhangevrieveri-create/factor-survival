"""Common-calendar-month block resampling for unbalanced factor panels.

Rules:
  1. Target months are partitioned into 12-month calendar blocks (row 0 is January).
  2. For block b, the source interval is I_b = [L_b, n), where L_b is the latest
     start month among all cells active in block b.
  3. One starting month is drawn uniformly from I_b and 12 consecutive months
     (wrapping within I_b) are shared by all cells in block b, preserving
     contemporaneous cross-cell correlation, within-block serial correlation,
     and heavy tails.
  4. For cells with interior missing months, if a drawn source month is missing
     in that cell, the slot is filled from the same block position in a shared
     sequence of fallback blocks drawn from I_b, preserving sample sizes,
     missingness masks, and zero-mean centering.
  5. Each cell is centered by its mean over valid observations in I_b so that
     every target cell-month has exact mean zero under the resampling law.
  6. Fallback for rare country-level cell-years with zero observations in I_b:
     draw 12-month circular blocks from that cell's own full window.
"""
import numpy as np


class CommonMonths:
    """X: (n, N) panel (NaN = outside window or missing; row 0 is January).
    XS: optional source panel aligned with X (defaults to X).
    """

    def __init__(self, X, ell=12, XS=None):
        self.X = np.asarray(X, float)
        self.n, self.N = self.X.shape
        self.ell = int(ell)
        self.valid = ~np.isnan(self.X)
        self.XS = self.X if XS is None else np.asarray(XS, float)
        assert self.XS.shape == self.X.shape
        self.VS = ~np.isnan(self.XS)
        self.XS0 = np.where(self.VS, self.XS, 0.0)
        first = np.where(self.VS.any(0), self.VS.argmax(0), self.n)
        self.first = first
        self.blocks = []
        self.Mu = []
        self.lone = []
        for a in range(0, self.n, self.ell):
            rows = np.arange(a, min(a + self.ell, self.n))
            pres = self.valid[rows].any(0)
            if not pres.any():
                self.blocks.append((rows, None, 0))
                self.Mu.append(np.zeros(self.N))
                continue
            L = int(first[pres].max())
            h = self.n - L
            cnt = self.VS[L:].sum(0)
            mu = self.XS0[L:].sum(0) / np.maximum(cnt, 1)
            lone = np.nonzero(pres & (cnt == 0))[0]
            if len(lone):
                self.lone.append((len(self.blocks), lone))
            mu[lone] = self.XS0[:, lone].sum(0) / self.VS[:, lone].sum(0)
            self.blocks.append((rows, L, h))
            self.Mu.append(mu)
        self.Mu = np.array(self.Mu)
        self.lone = dict(self.lone)

    def sources(self, rng):
        """Return (n, N) source row indices (-1 for invalid months) and primary-source mask."""
        S = np.full((self.n, self.N), -1)
        P = np.zeros((self.n, self.N), bool)
        step = np.arange(self.ell)
        for b, (rows, L, h) in enumerate(self.blocks):
            if L is None:
                continue
            need = self.valid[rows].copy()
            k = 0
            for c in self.lone.get(b, ()):
                need[:, c] = False
                f = int(self.first[c])
                w = self.n - f
                todo = self.valid[rows, c].copy()
                while todo.any():
                    q = f + (int(rng.integers(w)) + step[:len(rows)]) % w
                    ok = todo & self.VS[q, c]
                    S[rows[ok], c] = q[ok]
                    todo &= ~ok
            while need.any():
                q = L + (int(rng.integers(h)) + step[:len(rows)]) % h
                ok = need & self.VS[q]
                S[rows] = np.where(ok, q[:, None], S[rows])
                if k == 0:
                    P[rows] = ok
                need &= ~ok
                k += 1
        return S, P

    def fill(self, S):
        """Populate resampled returns from source indices and center each block."""
        out = np.full((self.n, self.N), np.nan)
        c = np.arange(self.N)[None, :]
        for b, (rows, L, h) in enumerate(self.blocks):
            if L is None:
                continue
            v = self.valid[rows]
            out[rows] = np.where(v, self.XS0[np.maximum(S[rows], 0), c] - self.Mu[b], np.nan)
        return out

    def resample(self, rng):
        return self.fill(self.sources(rng)[0])

    def share_common(self):
        """Expected share of valid cell-months drawn from the primary shared source block."""
        w = np.zeros(self.N)
        T = self.valid.sum(0)
        for rows, L, h in self.blocks:
            if L is None:
                continue
            w += self.valid[rows].sum(0) * self.VS[L:].sum(0) / h
        return w / np.maximum(T, 1), float(w.sum() / T.sum())
