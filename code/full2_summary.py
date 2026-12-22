"""Summary of the full simulations (tag full2): reads results/sim/rep_A_S*_full2, rep_B2_S*_V6_full2, rep_B2_S0_V1_full2 and writes
results/sim/full2_summary.json and full2_summary.md. Violation = some reported lower bound exceeds the true count (see viol_lib.py)."""
import glob, json
import numpy as np, pandas as pd
from paths import RES
from viol_lib import cellviol, facviol, thviol, rate

R = str(RES / 'sim') + '/'


out = {}
files = sorted(glob.glob(R + 'rep_A_S*_full2.csv.gz')) + sorted(glob.glob(R + 'rep_B2_S*_V6_full2.csv.gz'))
for f in files:
    d = pd.read_csv(f); dgp = 'A' if '/rep_A_' in f else 'B2'; sc = d.scen.iloc[0]
    envs = [m for m in ('BMEQ', 'BMEQ1g', 'BMEQ3', 'BMEQ5') if f'{m}|c|all' in d.columns]
    o = dict(n=len(d), err={}, bound={}, true={})
    o['err']['Holm_cell'] = rate(cellviol(d, 'Holm')); o['err']['Simes_cell'] = rate(cellviol(d, 'M3'))
    for m in envs:
        o['err'][f'{m}_cell'] = rate(cellviol(d, m)); o['err'][f'{m}_joint'] = rate(cellviol(d, m) | facviol(d, m))
    o['err']['M5_factor'] = rate(facviol(d, 'M5')); o['err']['M1_factor'] = rate(facviol(d, 'M1'))
    for k in ('mult', 'bonf', 'gauss'):
        o['err'][f'Theme_{k}'] = rate(thviol(d, k))
    o['M2_FDR'] = [round(float(d['M2|fdp'].mean()), 4), round(float(d['M2|fdp'].std(ddof=1) / np.sqrt(len(d))), 4)]
    o['true'] = {'cell_all': round(float(d['TRUE|c|all'].mean()), 2), 'f1_all': round(float(d['TRUE|f1|all'].mean()), 2), 'f2_all': round(float(d['TRUE|f2|all'].mean()), 2)}
    o['bound']['cell_all'] = {m: round(float(d[f'{c}|c|all'].mean()), 2) for m, c in [('Holm', 'Holm'), ('Simes', 'M3')] + [(e, e) for e in envs]}
    for r in (1, 2):
        o['bound'][f'f{r}_all'] = {m: round(float(d[f'{c}|f{r}|all'].mean()), 2) for m, c in [('M1', 'M1'), ('M5', 'M5')] + [(e, e) for e in envs]}
    thc = [c for c in d.columns if c.startswith('TH|mult|')]
    o['theme_sum'] = {k: round(float(d[[c.replace('mult', k) for c in thc]].sum(axis=1).mean()), 2) for k in ('mult', 'bonf', 'gauss') if thc[0].replace('mult', k) in d.columns}
    o['theme_sum']['true'] = round(float(d[[c.replace('TH|mult|', 'TRUE|th|') for c in thc]].sum(axis=1).mean()), 2)
    out[f'{dgp}_{sc}'] = o
v1 = pd.read_csv(R + 'rep_B2_S0_V1_full2.csv.gz')
out['B2_S0_V1'] = dict(n=len(v1), err={'Holm_cell': rate(cellviol(v1, 'Holm')), 'Simes_cell': rate(cellviol(v1, 'M3')),
                                       'Holm_all_gt0': rate(v1['Holm|c|all'].to_numpy() > 0), 'Simes_all_gt0': rate(v1['M3|c|all'].to_numpy() > 0)})
json.dump(out, open(R + 'full2_summary.json', 'w'), indent=1, ensure_ascii=False)

f = lambda r: '—' if r is None else f'{100 * r[0]:.1f} ({100 * r[1]:.1f})'
L = ['# Summary of the full simulations\n', 'Error rate: share of replications (%) in which some bound exceeds the true value; Monte Carlo standard error in parentheses. Joint = cell layer (all cells, 4 regions, 13 themes) plus factor layer (r = 1-4, all factors and themes). kmin = only thresholds with k >= kmin. For DGP A, kmin = 1 uses the thresholds of tstat_inputs (BMEQ); BMEQ1g is the Gaussian calibration under the known correlation matrix.\n',
     '## Error rates\n', '| Design | Scenario | Reps | Holm | Simes | FLOOR kmin=1 joint | kmin=1g joint | kmin=3 joint | kmin=5 joint | Theme bootstrap | Theme Bonf | Theme Gauss | M2 FDR |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for k, o in out.items():
    if k == 'B2_S0_V1': continue
    e = o['err']; dgp, sc = k.split('_')
    L.append(f"| {dgp} | {sc} | {o['n']} | {f(e['Holm_cell'])} | {f(e['Simes_cell'])} | {f(e.get('BMEQ_joint'))} | {f(e.get('BMEQ1g_joint'))} | {f(e.get('BMEQ3_joint'))} | {f(e.get('BMEQ5_joint'))} | {f(e['Theme_mult'])} | {f(e['Theme_bonf'])} | {f(e.get('Theme_gauss'))} | {f(o['M2_FDR'])} |")
L += ['', f"Newey-West normal convention (V1), resampled-returns global null, {out['B2_S0_V1']['n']} replications: Holm {f(out['B2_S0_V1']['err']['Holm_cell'])}, Simes {f(out['B2_S0_V1']['err']['Simes_cell'])}.", '',
      '## Certified true signals (mean lower bound; truth alongside)\n', '| Design | Scenario | Cells truth | Holm | Simes | FLOOR 1 | FLOOR 3 | FLOOR 5 | Factors r=1 truth | M1 | M5 | FLOOR 1 | FLOOR 5 | Factors r=2 truth | FLOOR 1 | FLOOR 5 | Theme breadth sum truth | Bootstrap | Bonf | Gauss |', '|' + '---|' * 20]
for k, o in out.items():
    if k == 'B2_S0_V1': continue
    dgp, sc = k.split('_'); b = o['bound']; t = o['true']; th = o['theme_sum']
    L.append(f"| {dgp} | {sc} | {t['cell_all']} | {b['cell_all']['Holm']} | {b['cell_all']['Simes']} | {b['cell_all']['BMEQ']} | {b['cell_all'].get('BMEQ3', '—')} | {b['cell_all'].get('BMEQ5', '—')} | {t['f1_all']} | {b['f1_all']['M1']} | {b['f1_all']['M5']} | {b['f1_all']['BMEQ']} | {b['f1_all'].get('BMEQ5', '—')} | {t['f2_all']} | {b['f2_all']['BMEQ']} | {b['f2_all'].get('BMEQ5', '—')} | {th['true']} | {th.get('mult')} | {th.get('bonf')} | {th.get('gauss', '—')} |")
open(R + 'full2_summary.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
