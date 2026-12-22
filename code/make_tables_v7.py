"""Paper tables: simulation design, error rates, regions, robustness, k0 comparison. Numbers are read from the result files, or recomputed
with the same functions as the main programs and checked against the result files.
Output (output/tables/): tab_sim_design_v7.tex, tab_sim_level_v7.tex, tab_data_regions_v7.tex, tab_robust_v7.tex, tab_sim_k0_v7.tex and table_numbers_v7.json."""
import json
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from paths import RES as _RES, TAB as _TAB, PSEUDO
from data import Data, KAPPAS
from methods.bme import Struct, nw_stats, make_panel
from pvariants import EWC

RES = str(_RES) + '/'; OUT = str(_TAB) + '/'; A = 0.05; num = {}
KGRID5 = json.load(open(RES + 'real/v7_calibration.json'))['post_pub']['5']['K']
_cal = json.load(open(RES + 'real/v7_calibration.json'))['post_pub']['5']; assert _cal['Bz'] == 400000
S2 = json.load(open(RES + 'sim/full2_summary.json'))
from null0_overlay import overlay; S2 = overlay(S2, RES)   # error rates over all sets (reported sets and the least favourable set)
pct = lambda x: f'{100 * x:.1f}'

# ---------------- Table: simulation design (scenario definitions follow make_delta in dgp.py; replication counts from the result files) ----------------
nA = S2['A_S0']['n']; nB = S2['B2_S0']['n']
rows = [('S0', 'global null', r'$\delta_c=0$ for every cell'),
        ('S1', 'like the data', r'$\delta_c=\max(0,\,0.8\,t^{\mathrm{obs}}_c-0.5)$'),
        ('S2', 'sparse strong', r'$\delta_c=3$ for a random 20\% of cells'),
        ('S3', 'dense weak', r'$\delta_c=1$ for a random 60\% of cells'),
        ('S4', 'with reversals', r'as S1, and $\delta_c=-1.5$ where $t^{\mathrm{obs}}_c<-1$'),
        ('S5', 'one per factor', r'$\delta_c=6$ in one random region of each factor'),
        ('S6', 'one per theme', r'$\delta_c=4$ for all factors of a theme in one random region'),
        ('S7', 'mixed breadth', r'$\delta_c=6$ in $k_j\in\{0,1,2,3\}$ random regions of each factor')]
L = [r'\begin{table}[t]\centering\small', r'\caption{Simulation designs. $\delta_c$ is the mean of cell $c$ in units of its standard error; $t^{\mathrm{obs}}_c$ is the observed post-publication $t$-statistic.}\label{tab:simdesign}',
     r'\begin{tabular}{@{}lll@{}}\toprule', r'Scenario & & Cell means \\ \midrule']
L += [f'{a} & {b} & {c} \\\\' for a, b, c in rows]
L += [r'\midrule', r'\multicolumn{3}{@{}p{0.92\linewidth}@{}}{\emph{$t$-statistic design.} $Z\sim N(\delta,R)$ with $R$ the correlation of the 559 post-publication cells estimated from the data (shrunk 5\% towards the identity); all eight scenarios; ' + f'{nA:,}' + r' replications; thresholds calibrated once from $R$ with 400,000 Gaussian draws.} \\',
      r'\multicolumn{3}{@{}p{0.92\linewidth}@{}}{\emph{Resampled returns.} Demeaned monthly returns of the 559 cells resampled in blocks of 12 calendar months, each cell keeping its own window; the mean $\delta_c\,\widehat{\mathrm{se}}_c$ is added; scenarios S0, S1, S5, S6; ' + f'{nB:,}' + r' replications; 50,000 Gaussian draws per calibration.} \\',
      r'\multicolumn{3}{@{}p{0.92\linewidth}@{}}{\emph{Settings of FLOOR}, here and in Section~\ref{sec:emp}: ranks $\mathcal K=\{' + ','.join(str(k) for k in KGRID5) + r'\}$, i.e.\ $k_0=5$; $\nu_c=\lfloor0.4\,T_c^{2/3}\rfloor$; bandwidth $\ell=12$ months; ridge $\rho=0.05$; $\alpha=0.05$; $T_{\min}=60$ months. In Section~\ref{sec:emp} the calibration uses $B_z=400{,}000$ draws.} \\',
      r'\multicolumn{3}{@{}p{0.92\linewidth}@{}}{\emph{Small synthetic panels.} 40 cells (10 factors in 4 regions), three common factors, AR(1) coefficient 0.1, windows of 150--240 or 375--600 months; global null only.} \\',
      r'\bottomrule\end{tabular}\end{table}']
open(OUT + 'tab_sim_design_v7.tex', 'w').write('\n'.join(L) + '\n')

_se = []
for _k in ['A_S0','A_S1','A_S2','A_S3','A_S4','A_S5','A_S6','A_S7','B2_S0','B2_S1','B2_S5','B2_S6']:
    _e = S2[_k]['err']
    _se += [_e[m][1] for m in ['Holm_cell','Simes_cell','BMEQ5_joint','Theme_bonf']] + [S2[_k]['M2_FDR'][1]]
MCSE_LEVEL = f'{100*max(_se)+1e-9:.1f}'
_lo = []
for _k in ['A_S0','A_S1','A_S2','A_S3','A_S4','A_S5','A_S6','A_S7','B2_S0','B2_S1','B2_S5','B2_S6']:
    _e = S2[_k]['err']
    _lo += [_e[m][1] for m in ['Holm_cell','Simes_cell','BMEQ5_joint','Theme_bonf'] if _e[m][0] < 0.10]
    if S2[_k]['M2_FDR'][0] < 0.10: _lo.append(S2[_k]['M2_FDR'][1])
MCSE_LOW = f'{100*max(_lo)+1e-9:.1f}'
# ---------------- Table: error rates by scenario (global null: false-certification rate; other scenarios: share of replications with some bound above the truth) ----------------
LAB = dict(rows=None)
L = [r'\begin{table}[t]\centering\small', r'\caption{Error rates (\%) at nominal level 5\%. For Holm, Simes and FLOOR: the share of replications in which the bound for some set of cells exceeds its true count. The check covers every reported set and the set of cells without a premium, which is the least favourable set; for FLOOR, sets of factors are checked in the same way, jointly with the cells. For the theme layer: the share in which some theme is over-certified. For partial conjunction assuming independent regions: the false discovery rate of its list. Monte Carlo standard errors are at most ' + MCSE_LOW + r' points for rates below 10\%, and at most ' + MCSE_LEVEL + r' points overall.}\label{tab:simlevel}',
     r'\begin{tabular}{@{}llrrrrr@{}}\toprule', r' & & \multicolumn{4}{c}{Bounds exceed the truth} & FDR \\ \cmidrule(lr){3-6}\cmidrule(lr){7-7}', r'Design & Scenario & Holm & Simes & FLOOR & Themes & Independent \\ \midrule']
num['level'] = {}
for dgp, scs, nm in [('A', ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'], '$t$-statistics'), ('B2', ['S0', 'S1', 'S5', 'S6'], 'Resampled')]:
    for i, sc in enumerate(scs):
        e = S2[f'{dgp}_{sc}']['err']; vals = [e['Holm_cell'][0], e['Simes_cell'][0], e['BMEQ5_joint'][0], e['Theme_bonf'][0], S2[f'{dgp}_{sc}']['M2_FDR'][0]]
        num['level'][f'{dgp}_{sc}'] = vals
        L.append(f"{nm if i == 0 else ''} & {sc} {dict(rows=0) and ''}{[r[1] for r in rows if r[0] == sc][0]} & " + ' & '.join(pct(v) for v in vals) + r' \\')
    L.append(r'\midrule' if dgp == 'A' else '')
L += [r'\bottomrule\end{tabular}\end{table}']
open(OUT + 'tab_sim_level_v7.tex', 'w').write('\n'.join(x for x in L if x) + '\n')

_rest = []
for _k, _k1 in [('A_S1','BMEQ1g_joint'),('A_S2','BMEQ1g_joint'),('A_S3','BMEQ1g_joint'),('A_S4','BMEQ1g_joint'),('B2_S1','BMEQ_joint')]:
    _e = S2[_k]['err']; _rest += [_e[_k1][0], _e['BMEQ3_joint'][0], _e['BMEQ5_joint'][0]]
K0_REST = f'{100*max(_rest):.1f}'
_se0 = []
for _k, _k1 in [('A_S0','BMEQ1g_joint'),('A_S5','BMEQ1g_joint'),('A_S6','BMEQ1g_joint'),('A_S7','BMEQ1g_joint'),('B2_S0','BMEQ_joint'),('B2_S5','BMEQ_joint'),('B2_S6','BMEQ_joint')]:
    _e = S2[_k]['err']; _se0 += [_e[_k1][1], _e['BMEQ3_joint'][1], _e['BMEQ5_joint'][1]]
MCSE_K0 = f'{100*max(_se0)+1e-9:.1f}'
# ---------------- Supplementary table: joint error rate of FLOOR for k0 = 1, 3, 5 (same replications) ----------------
L = [r'\begin{table}[t]\centering\small', r'\caption{Error rates (\%) of FLOOR for different smallest ranks $k_0$, on the same replications. In the $t$-statistic design all three use thresholds calibrated from the known correlation; in the resampled design each replication recalibrates. The last row repeats the global null of the resampled design with a new seed (500 replications) that played no part in the choice of $k_0$. In the scenarios not shown (S1--S4, and S1 with resampled returns) the error rate is at most ' + K0_REST + r'\% for all three choices. Monte Carlo standard errors are at most ' + MCSE_K0 + r' points.}\label{tab:simk0}',
     r'\begin{tabular}{@{}llrrr@{}}\toprule', r'Design & Scenario & $k_0=1$ & $k_0=3$ & $k_0=5$ \\ \midrule']
num['k0'] = {}
for dgp, scs, nm, k1 in [('A', ['S0', 'S5', 'S6', 'S7'], '$t$-statistics', 'BMEQ1g_joint'), ('B2', ['S0', 'S5', 'S6'], 'Resampled', 'BMEQ_joint')]:
    for i, sc in enumerate(scs):
        e = S2[f'{dgp}_{sc}']['err']; vals = [e[k1][0], e['BMEQ3_joint'][0], e['BMEQ5_joint'][0]]; num['k0'][f'{dgp}_{sc}'] = vals
        L.append(f"{nm if i == 0 else ''} & {sc} {[r[1] for r in rows if r[0] == sc][0]} & " + ' & '.join(pct(v) for v in vals) + r' \\')
    if dgp == 'A': L.append(r'\midrule')
_fr = json.load(open(RES + 'sim/fresh_seed_summary.json'))['fresh']
_fv = [_fr['BMEQ_joint'][0], _fr['BMEQ3_joint'][0], _fr['BMEQ5_joint'][0]]; num['k0']['B2_S0_newseed'] = _fv
L.append(r'\midrule')
L.append(r'Resampled, new seed & S0 global null & ' + ' & '.join(pct(v) for v in _fv) + r' \\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(OUT + 'tab_sim_k0_v7.tex', 'w').write('\n'.join(L) + '\n')

# ---------------- Real data: cell p-values and thresholds (k >= 5) ----------------
D = Data(); cal_all = json.load(open(RES + 'real/v7_calibration.json'))
bb = pd.read_csv(RES + 'real/bme_bounds_v7.csv'); cb = pd.read_csv(RES + 'real/cell_bounds_v4.csv')
tb = pd.read_csv(RES + 'real/theme_breadth_v7.csv'); bw = pd.read_csv(RES + 'real/bw_robust_v7.csv')


def setup(per):
    cells, xs = D.cells(per); cells = cells.reset_index(drop=True)
    keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]
    X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
    ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2)
    return cells, mean, se_e, ewc.nu, T


def bounds(p, tQ, KQ):
    ps = np.sort(p); m = len(p); h = 0
    for i in range(m, 0, -1):
        if not (ps[m - i:] <= A * np.arange(1, i + 1) / i).any(): h = i; break
    order = np.argsort(p); holm = np.zeros(m, bool)
    for i, c in enumerate(order):
        if p[c] <= A / (m - i): holm[c] = True
        else: break
    def env(mk):
        sp = np.sort(p[mk]); return int(max(0, (np.searchsorted(sp, tQ, side='right') - KQ + 1).max())) if mk.any() else 0
    def sim(mk):
        sp = np.sort(p[mk]); k = len(sp)
        if k == 0: return 0
        u = np.arange(1, k + 1); return int(max(0, (1 - u + np.searchsorted(sp, u * A / h, side='right')).max()))
    return env, sim, holm


# ---------------- Table: regions and certified counts (post-publication, kappa = 0) ----------------
cells, mean, se_e, nu, T = setup('post_pub'); p0 = tdist.sf(mean / se_e, nu); t0 = mean / se_e
c5 = cal_all['post_pub']['5']; env, sim, holm = bounds(p0, np.array(c5['tQ']), np.array(c5['K']))
U = cells.unit.to_numpy()
grp = [('United States', U == 'usa'), ('Developed (ex US)', U == 'developed'), ('Emerging', U == 'emerging'), ('Frontier', U == 'frontier'),
       ('Outside the US', U != 'usa'), ('All cells', np.ones(len(U), bool))]
L = [r'\begin{table}[t]\centering\small', r'\caption{Post-publication cells by region. Windows start in January of the year after publication, or in the first month with returns if that is later, and end in December 2025; cells with at least 60 months are kept. The last three columns are lower bounds on the number of cells with a positive premium, computed at the 5\% level; FLOOR bounds hold simultaneously for all rows, and the Simes bounds rely on positive regression dependence of the $p$-values (Section~\ref{sec:theory}).}\label{tab:regions}',
     r'\begin{tabular}{@{}lrrrrrrrr@{}}\toprule', r' & Cells & \makecell{Median\\window} & \makecell{Median\\$t$} & \makecell{$t>0$\\(\%)} & \makecell{$p\le0.05$} & Holm & Simes & FLOOR \\ \midrule']
num['regions'] = {}
for nm, mk in grp:
    row = [int(mk.sum()), int(np.median(T[mk])), float(np.median(t0[mk])), float((t0[mk] > 0).mean()), int((p0[mk] <= 0.05).sum()), int(holm[mk].sum()), sim(mk), env(mk)]
    num['regions'][nm] = row
    if nm == 'Outside the US': L.append(r'\midrule')
    L.append(f'{nm} & {row[0]} & {row[1]} & {row[2]:.2f} & {100 * row[3]:.0f} & {row[4]} & {row[5]} & {row[6]} & \\textbf{{{row[7]}}} \\\\')
L += [r'\bottomrule\end{tabular}\end{table}']
open(OUT + 'tab_data_regions_v7.tex', 'w').write('\n'.join(L) + '\n')
# consistency checks against the result files
bbk = bb[(bb.period == 'post_pub') & (bb.kappa == 0) & (bb.kmin == 5) & (bb.layer == 'cell')].set_index('set').bound
assert num['regions']['All cells'][7] == bbk['all'] and num['regions']['United States'][7] == bbk['u_usa'] and num['regions']['Emerging'][7] == bbk['u_emerging']
cbk = cb[(cb.period == 'post_pub') & (cb.kappa == 0)].set_index('set')
assert num['regions']['All cells'][6] == cbk.loc['all', 'simes'] and num['regions']['All cells'][5] == cbk.loc['all', 'holm'] and num['regions']['Emerging'][6] == cbk.loc['emerging', 'simes']

# ---------------- Table: robustness ----------------
def frow(per, kap, km):
    x = bb[(bb.period == per) & np.isclose(bb.kappa, kap) & (bb.kmin == km) & (bb.layer == 'factor') & (bb.set == 'all')].set_index('r').bound
    return int(x[1]), int(x[2])


def th2(per, kap):
    x = tb[(tb.period == per) & np.isclose(tb.kappa, kap)]; return int((x.L_bonf >= 2).sum())


R = []
for per, lab_per in [('post_pub', None), ('post_sample', 'After the original sample')]:
    cells_, mean_, se_, nu_, T_ = setup(per); Uu = cells_.unit.to_numpy()
    for kap in KAPPAS:
        if per == 'post_sample' and kap != 0: continue
        p = tdist.sf((mean_ - kap) / se_, nu_)
        for km in ([5, 1, 3, 10] if (per == 'post_pub' and kap == 0) else [5]):
            c = cal_all[per][str(km)]; env_, sim_, holm_ = bounds(p, np.array(c['tQ']), np.array(c['K']))
            allm = np.ones(len(p), bool); e_all = env_(allm); e_out = env_(Uu != 'usa'); f1, f2 = frow(per, kap, km)
            chk = int(bb[(bb.period == per) & np.isclose(bb.kappa, kap) & (bb.kmin == km) & (bb.layer == 'cell') & (bb.set == 'all')].bound.iloc[0]); assert chk == e_all
            if per == 'post_pub' and kap == 0 and km == 5: lab = 'Main specification'
            elif per == 'post_pub' and kap == 0: lab = f'$k_0={km}$'
            elif per == 'post_pub': lab = f'Threshold {100 * kap:.2f}\\% per month'
            else: lab = lab_per
            R.append((lab, e_all, e_out, f1, f2, sim_(allm) if km == 5 else None, int(holm_.sum()) if km == 5 else None, th2(per, kap) if km == 5 else None))
for ell in (6, 24):
    x = bw[(bw.period == 'post_pub') & (bw.ell == ell) & (bw.kmin == 5)].iloc[0]
    R.append((f'Bandwidth $\\ell={ell}$', int(x.cell_all), int(x.cell_non_usa), int(x.factor_r1), int(x.factor_r2), None, None, None))
x12 = bw[(bw.period == 'post_pub') & (bw.ell == 12) & (bw.kmin == 5)].iloc[0]; assert PSEUDO or (int(x12.cell_all) == 63 and int(x12.factor_r2) == 1)   # real-data values
order_lab = ['Main specification', 'Threshold 0.05\\% per month', 'Threshold 0.10\\% per month', 'Threshold 0.20\\% per month', 'After the original sample', '$k_0=1$', '$k_0=3$', '$k_0=10$', 'Bandwidth $\\ell=6$', 'Bandwidth $\\ell=24$']
R.sort(key=lambda r: order_lab.index(r[0]))
L = [r'\begin{table}[t]\centering\small', r'\caption{Robustness of the post-publication bounds. FLOOR columns: lower bounds on cells with a positive premium (all cells and outside the US) and on factors with a positive premium in at least one and at least two regions. Simes and Holm: cells. Themes: themes certified in at least two regions. A dot means the column does not depend on the change.}\label{tab:robust}',
     r'\begin{tabular}{@{}lrrrrrrr@{}}\toprule', r' & \multicolumn{4}{c}{FLOOR} & & & \\ \cmidrule(lr){2-5}', r' & Cells & \makecell{Outside\\the US} & \makecell{Factors\\$r\ge1$} & \makecell{Factors\\$r\ge2$} & Simes & Holm & Themes \\ \midrule']
f = lambda v: '$\\cdot$' if v is None else str(v)
for r in R:
    L.append(f'{r[0]} & ' + ' & '.join(f(v) for v in r[1:]) + r' \\')
    if r[0] in ('After the original sample', '$k_0=10$'): L.append(r'\midrule')
L += [r'\bottomrule\end{tabular}\end{table}']
open(OUT + 'tab_robust_v7.tex', 'w').write('\n'.join(L) + '\n')
num['robust'] = R
json.dump(num, open(OUT + 'table_numbers_v7.json', 'w'), indent=1, default=str)
print(json.dumps(num, default=str)[:2500])
