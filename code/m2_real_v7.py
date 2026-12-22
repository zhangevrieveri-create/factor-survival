"""The "regions as independent studies" rule on the real data (M2 in the simulations, metrics.m2_fdr): partial conjunction with r = 2
(sum of the 2nd to n_j-th largest regional z), BH at 5% across factors. Same convention as the simulations: z = Phi^{-1}(1 - p) where p is the single-cell EWC t_nu tail probability (listed_z_from_tnu_p = 24);
listed_ewc_t (treating raw t as normal score) is reported for comparison.
Output: results/real/m2_real_v7.json."""
import json
import numpy as np
from scipy.stats import t as tdist, norm
from paths import RES, PSEUDO
from data import Data
from methods.bme import Struct, nw_stats, make_panel
from pvariants import EWC
import metrics
D = Data(); cells, xs = D.cells('post_pub'); cells = cells.reset_index(drop=True)
keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]; st = Struct(cells); m = st.m
X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2); tt = mean / se_e; p = tdist.sf(tt, ewc.nu)
if not PSEUDO: assert int((p <= 0.05).sum()) == 139 and m == 559   # holds for the real data only
zero = np.zeros(m)
n_t, _, _ = metrics.m2_fdr(tt, zero, st)
n_z, _, _ = metrics.m2_fdr(norm.isf(p), zero, st)
out = dict(period='post_pub', alpha=0.05, r=2, factors_with_2plus_regions=int((st.nj >= 2).sum()),
           listed_ewc_t=int(n_t), listed_z_from_tnu_p=int(n_z),
           note='M2 = partial conjunction r = 2 with regions treated as independent, BH 5% across factors; listed_z_from_tnu_p uses the same convention as the simulations (Phi^-1(1-p))')
json.dump(out, open(RES / 'real' / 'm2_real_v7.json', 'w'), ensure_ascii=False, indent=1)
print(out)
