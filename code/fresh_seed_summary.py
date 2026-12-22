"""Fresh-seed validation (seed 20270001, resampled-returns design, global null, 500 replications): same violation rules as full2_summary.py.
Reads results/sim/rep_B2_S0_V6_fresh.csv.gz and writes results/sim/fresh_seed_summary.json; also reports the 1,000 replications pooled with the
original seed (rep_B2_S0_V6_full2)."""
import json
import numpy as np, pandas as pd
from paths import RES
from viol_lib import cellviol, facviol, thviol, rate
R = str(RES / 'sim') + '/'
fr = pd.read_csv(R + 'rep_B2_S0_V6_fresh.csv.gz'); old = pd.read_csv(R + 'rep_B2_S0_V6_full2.csv.gz')
o = {}
for nm, d in [('fresh', fr), ('original', old), ('pooled', pd.concat([fr, old], ignore_index=True))]:
    e = {'n': len(d)}
    for m in ['Holm', 'M3', 'BMEQ', 'BMEQ3', 'BMEQ5']:
        if any(c.startswith(m + '|c|') for c in d.columns):
            e[m + '_cell'] = rate(cellviol(d, m)); e[m + '_joint'] = rate(cellviol(d, m) | facviol(d, m))
    for k in ['bonf', 'mult']:
        e['Theme_' + k] = rate(thviol(d, k))
    o[nm] = e
json.dump(o, open(R + 'fresh_seed_summary.json', 'w'), indent=1)
for nm, e in o.items(): print(nm, e)
