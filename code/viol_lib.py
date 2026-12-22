"""Violation indicators and rates used by the simulation summaries. A replication violates if some reported lower bound exceeds the true count."""
import re
import numpy as np


def cellviol(d, m):
    v = np.zeros(len(d), bool)
    for c in d.columns:
        if c.startswith(m + '|c|') and ('|c|all' in c or '|c|u_' in c or '|c|t_' in c):
            v |= d[c].to_numpy() > d['TRUE|c|' + c.split('|c|')[1]].to_numpy()
    return v


def facviol(d, m):
    v = np.zeros(len(d), bool)
    for c in d.columns:
        m_ = re.match(re.escape(m) + r'\|f(\d)\|(.*)$', c)
        if m_ and (m_.group(2) == 'all' or m_.group(2).startswith('t_')):
            v |= d[c].to_numpy() > d[f'TRUE|f{m_.group(1)}|{m_.group(2)}'].to_numpy()
    return v


def thviol(d, kind):
    v = np.zeros(len(d), bool); seen = False
    for c in d.columns:
        if c.startswith(f'TH|{kind}|'):
            seen = True; v |= d[c].to_numpy() > d['TRUE|th|' + c.split('|', 2)[2]].to_numpy()
    return v if seen else None


def rate(x):
    if x is None: return None
    p = float(np.mean(x)); return [round(p, 4), round(float(np.sqrt(max(p * (1 - p), 1e-12) / len(x))), 4)]
