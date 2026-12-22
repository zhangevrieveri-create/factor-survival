"""Data loading, estimation windows, factor-by-region cells and theme portfolios. Input files are read-only."""
import math, re
import numpy as np
import pandas as pd
from paths import DATA

UNITS = ['usa', 'developed', 'emerging', 'frontier']
MINT = 60
PERIODS = ['post_pub', 'post_sample']
KAPPAS = [0.0, 0.0005, 0.0010, 0.0020]


def midx(y, m):
    return y * 12 + (m - 1)


def to_midx(dates):
    d = pd.to_datetime(dates)
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy()


def mstr(m):
    return f'{m // 12}-{m % 12 + 1:02d}'


def nw_t(x, m, kappa=0.0):
    """Newey-West t-statistic (lag floor(4(T/100)^(2/9)), Bartlett weights). Missing months are aligned on the
    calendar and set to zero; the denominator is the number of observations T. Null hypothesis: mean = kappa.
    Returns (t, se, lag)."""
    T = len(x); mu = x.mean(); e = x - mu
    L = int(math.floor(4 * (T / 100) ** (2 / 9)))
    full = np.zeros(int(m.max() - m.min()) + 1); full[(m - m.min()).astype(int)] = e
    lrv = e @ e / T
    for j in range(1, L + 1):
        if j < len(full):
            lrv += 2 * (1 - j / (L + 1)) * (full[j:] @ full[:-j]) / T
    se = math.sqrt(lrv / T)
    return (mu - kappa) / se, se, L


class Data:
    def __init__(self):
        det = pd.read_excel(DATA / 'raw/jkp_factor_details/Factor Details.xlsx', sheet_name='details')
        det = det[det.abr_jkp.notna()].copy().reset_index(drop=True)
        det['factor'] = det.abr_jkp
        det['pub_year'] = pd.to_numeric(det.cite.astype(str).str.extract(r'\((\d{4})\)\s*$')[0], errors='coerce')
        det.loc[det.factor == 'gp_atl1', 'pub_year'] = 2013   # publication year not parsable from the citation: filled by hand
        det.loc[det.factor == 'cop_at', 'pub_year'] = 2016
        yrs = det['in-sample period'].astype(str).apply(lambda s: re.findall(r'\d{4}', s))
        det['sample_end'] = yrs.apply(lambda l: int(l[-1]) if len(l) >= 2 else np.nan)
        cl = pd.read_csv(DATA / 'raw/jkp_cluster_labels/Cluster Labels.csv').set_index('characteristic').cluster
        det['theme'] = det.factor.map(cl)
        assert det.theme.notna().all()
        self.det = det.set_index('factor')
        self.themes = sorted(det.theme.unique())
        reg = pd.read_csv(DATA / 'extracted/jkp_all_regions/factors_monthly_vw_cap.csv', usecols=['location', 'name', 'date', 'ret'])
        cty = pd.read_csv(DATA / 'extracted/jkp_all_countries/factors_monthly_vw_cap.csv', usecols=['location', 'name', 'date', 'ret'])
        cty = cty[cty.location == 'usa']; reg = reg[reg.location.isin(UNITS[1:])]
        self.SER = {}
        for df in (cty, reg):
            df = df.assign(m=to_midx(df.date))
            for (u, f), g in df.groupby(['location', 'name']):
                g = g.sort_values('m')
                self.SER[(u, f)] = (g.m.to_numpy(), g.ret.to_numpy(float))
        self.END = {u: int(max(v[0].max() for k, v in self.SER.items() if k[0] == u)) for u in UNITS}
        self.M0 = int(min(v[0].min() for v in self.SER.values()))
        self.M1 = int(max(self.END.values()))
        self._cache = {}

    def window(self, period, f, u):
        r = self.det.loc[f]
        if period == 'post_pub':
            return (midx(int(r.pub_year) + 1, 1), self.END[u]) if pd.notna(r.pub_year) else None
        if period == 'post_sample':
            return (midx(int(r.sample_end) + 1, 1), self.END[u]) if pd.notna(r.sample_end) else None
        raise ValueError(period)

    def factor_series(self, period, f, u):
        """(m, x) inside the window; None if there is no window or no series."""
        if (u, f) not in self.SER: return None
        w = self.window(period, f, u)
        if w is None: return None
        m, r = self.SER[(u, f)]
        s = (m >= w[0]) & (m <= w[1])
        return (m[s], r[s]) if s.any() else None

    def cells(self, period):
        """Table and series dictionary of the eligible cells (T >= 60)."""
        key = ('cells', period)
        if key in self._cache: return self._cache[key]
        rows, xs = [], {}
        for f in self.det.index:
            for u in UNITS:
                fs = self.factor_series(period, f, u)
                if fs is None: continue
                m, x = fs
                if len(x) < MINT: continue
                t, se, L = nw_t(x, m)
                rows.append(dict(factor=f, theme=self.det.loc[f, 'theme'], unit=u, T=len(x), start=mstr(int(m.min())), end=mstr(int(m.max())),
                                 mean=x.mean(), sd=x.std(ddof=1), sharpe=x.mean() / x.std(ddof=1) * math.sqrt(12), se_nw=se, nw_lag=L, t0=t))
                xs[(f, u)] = (m, x)
        out = (pd.DataFrame(rows), xs)
        self._cache[key] = out
        return out

    def theme_series(self, period):
        """(theme, unit) -> (m, x): equal-weighted average of the same-theme factors whose window contains the month
        (individual factors need not have 60 months); only series with T >= 60 are kept."""
        key = ('theme', period)
        if key in self._cache: return self._cache[key]
        n = self.M1 - self.M0 + 1
        acc = {}
        for f in self.det.index:
            g = self.det.loc[f, 'theme']
            for u in UNITS:
                fs = self.factor_series(period, f, u)
                if fs is None: continue
                m, x = fs
                if (g, u) not in acc: acc[(g, u)] = (np.zeros(n), np.zeros(n))
                s, c = acc[(g, u)]
                np.add.at(s, m - self.M0, x); np.add.at(c, m - self.M0, 1.0)
        out = {}
        for k, (s, c) in acc.items():
            ok = c > 0
            if ok.sum() >= MINT:
                out[k] = (np.nonzero(ok)[0] + self.M0, s[ok] / c[ok])
        self._cache[key] = out
        return out
