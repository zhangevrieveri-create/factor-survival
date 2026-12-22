"""Error rates after the least-favourable-set check: reads results/sim/rep_A_S*_full2 and rep_B2_S*_V6_full2.
Old convention: some reported bound (all cells, regions, themes; cell and factor layer) exceeds the truth (as in full2_summary.py).
New convention: old, or <method>|c|null0 > 0, or <method>|f{r}|null0 > 0 (r = 1..4). Holm and Simes (M3) only have the cell layer;
FLOOR variants are joint over cell and factor layers. Writes results/sim/null0_summary.json and .md."""
import glob, json
import numpy as np, pandas as pd
from paths import RES
from viol_lib import cellviol, facviol

R = str(RES / 'sim') + '/'
TAG = 'full2'


def null0(d, m, fac):
    v = d[f'{m}|c|null0'].to_numpy() > 0
    if fac:
        for r in (1, 2, 3, 4): v = v | (d[f'{m}|f{r}|null0'].to_numpy() > 0)
    return v


def rate(x):
    p = float(np.mean(x)); return [round(100 * p, 2), round(100 * float(np.sqrt(max(p * (1 - p), 1e-12) / len(x))), 2)]


METH = [('Holm', 'Holm', False), ('Simes', 'M3', False), ('Envelope(BMEQ5)', 'BMEQ5', True), ('BMEQ3', 'BMEQ3', True), ('BMEQ1g', 'BMEQ1g', True)]
out = {}
for f in sorted(glob.glob(R + f'rep_A_S*_{TAG}.csv.gz')) + sorted(glob.glob(R + f'rep_B2_S*_V6_{TAG}.csv.gz')):
    d = pd.read_csv(f); dgp = 'A' if '/rep_A_' in f else 'B2'; sc = d.scen.iloc[0]; o = {'n': len(d)}
    if 'BMEQ1g|c|all' not in d.columns:   # DGP B: BMEQ with kmin = 1 is that convention; alias the column names
        d = d.rename(columns={c: c.replace('BMEQ|', 'BMEQ1g|', 1) for c in d.columns if c.startswith('BMEQ|')})
    for name, m, fac in METH:
        old = cellviol(d, m) | (facviol(d, m) if fac else False)
        n0c = d[f'{m}|c|null0'].to_numpy() > 0
        n0 = null0(d, m, fac)
        o[name] = dict(old=rate(old), new=rate(old | n0), null0_only=rate(n0), null0_cell=rate(n0c))
    out[f'{dgp}_{sc}'] = o
json.dump(out, open(R + 'null0_summary.json', 'w'), indent=1, ensure_ascii=False)
fm = lambda r: f'{r[0]:.1f} ({r[1]:.1f})'
L = ['# Error rates after the least-favourable-set check\n',
     'Error rates (%, Monte Carlo standard error in parentheses). Old = some reported bound exceeds the truth; new = old, or the bound on the true-zero set > 0 (cell layer: C0; FLOOR variants also the factor layer with the factors of "breadth < r", r = 1-4). Holm and Simes only have the cell layer.\n',
     '| Design | Scenario | Reps | ' + ' | '.join(f'{n} old | {n} new' for n, _, _ in METH) + ' |', '|' + '---|' * (3 + 2 * len(METH))]
for k, o in out.items():
    dgp, sc = k.split('_')
    L.append(f"| {dgp} | {sc} | {o['n']} | " + ' | '.join(f"{fm(o[n]['old'])} | {fm(o[n]['new'])}" for n, _, _ in METH) + ' |')
open(R + 'null0_summary.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
