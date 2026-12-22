"""Real data: the post-publication and post-sample cells with single-cell Newey-West normal p-values at four thresholds kappa.
Output: results/real/cells.csv."""
import numpy as np, pandas as pd
from scipy.stats import norm
from paths import RES
from data import Data, PERIODS, KAPPAS

OUT = RES / 'real'
D = Data()
cells_all = []
for per in PERIODS:
    cells, xs = D.cells(per)
    cells = cells.reset_index(drop=True)
    for k in KAPPAS:
        cells[f'p_k{int(round(k*1e4))}'] = norm.sf((cells['mean'] - k) / cells['se_nw'])
    cells.insert(0, 'period', per)
    cells_all.append(cells)
cells_all = pd.concat(cells_all)
cells_all.to_csv(OUT / 'cells.csv', index=False)
print('cells done', len(cells_all))
