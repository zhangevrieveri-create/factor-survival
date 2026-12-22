"""Paper figures (Figures 1-7). Numbers are read from the result files, or recomputed with the same functions (data, methods.bme, pvariants)
and checked against the result files. Colours (misty sea rose): FLOOR = dark misty blue; themes = dark blue-grey; Simes = light blue; Holm = light rose;
regions-independent rule = rose; Newey-West variants hatched. Output: output/figures/ (PDF, SVG, PNG, TIFF) and fig_numbers_v7.json."""
import sys, json, csv
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy.stats import t as tdist
from paths import RES as _RES, FIG as _FIG, PSEUDO
from data import Data
from methods.bme import Struct, nw_stats, make_panel
from pvariants import EWC

RES = str(_RES) + '/'; OUT = str(_FIG) + '/'
BLUE, LBLUE, PBLUE, ROSE, LROSE, PROSE = '#527F94', '#9DBCC7', '#D7E5E6', '#C289AC', '#E2B9C7', '#F1DDE6'
SAGE, PSAGE, DARK, GREY, INK = '#A5B59A', '#E3E9DD', '#35596B', '#B9BEC2', '#333333'
C_ENV, C_THEME, C_SIMES, C_HOLM, C_M2 = BLUE, DARK, LBLUE, LROSE, ROSE
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7.5,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'legend.frameon': False,
                     'hatch.linewidth': 0.6, 'savefig.dpi': 300})
A = 0.05; log = {}


def save(fig, name, axes=None, ids=None, exemptions=()):
    fig.savefig(OUT + name + '.pdf', bbox_inches='tight'); fig.savefig(OUT + name + '.svg', bbox_inches='tight'); fig.savefig(OUT + name + '.png', bbox_inches='tight')
    fig.savefig(OUT + name + '.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)   # the random numbers of the scatter only jitter the points horizontally; they are not simulated data


def plabel(ax, s):
    ax.set_title(s, fontsize=8, loc='left', pad=4)


S2 = json.load(open(RES + 'sim/full2_summary.json'))
from null0_overlay import overlay; S2 = overlay(S2, RES)   # error rates over all sets (reported sets and the least favourable set)
# ============ Figure 1: false-certification rates on global-null panels ============
J = lambda f: json.load(open(RES + f'sim/scale_diag_{f}.json'))
s240, s600, real, realV5, realV6 = J('synth240'), J('synth600'), J('real'), J('realV5'), J('realV6')
runs = [(real['rates']['V4'], real['reps']), (realV5['rates']['V5'], realV5['reps']), (realV6['rates']['V6'], realV6['reps'])]
nP = sum(n for _, n in runs); pooled = {m: sum(round(r[m] * n) for r, n in runs) / nP for m in ('Holm', 'Simes')}
groups_a = [('40 cells\n$T$ = 240', s240['rates']['V1'], s240['rates']['V4'], s240['reps'], s240['reps']),
            ('40 cells\n$T$ = 600', s600['rates']['V1'], s600['rates']['V4'], s600['reps'], s600['reps']),
            ('559 cells\nlike the data', real['rates']['V1'], pooled, real['reps'], nP)]
b2 = S2['B2_S0']; v1 = S2['B2_S0_V1']
bars_b = [('Holm, Newey–West', v1['err']['Holm_cell'], C_HOLM, True), ('Simes, Newey–West', v1['err']['Simes_cell'], C_SIMES, True),
          ('Holm, EWC', b2['err']['Holm_cell'], C_HOLM, False), ('Simes, EWC', b2['err']['Simes_cell'], C_SIMES, False),
          ('FLOOR (this paper)', b2['err']['BMEQ5_joint'], C_ENV, False)]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={'width_ratios': [1.45, 1], 'wspace': 0.28})
ax = axs[0]; w = 0.19; log['fig1a'] = {}
ser = [('Holm, Newey–West', 'V1', 'Holm', C_HOLM, True), ('Simes, Newey–West', 'V1', 'Simes', C_SIMES, True),
       ('Holm, EWC', 'V4', 'Holm', C_HOLM, False), ('Simes, EWC', 'V4', 'Simes', C_SIMES, False)]
for i, (lab, r1, r4, n1, n4) in enumerate(groups_a):
    for k, (sl, vv, m, col, hat) in enumerate(ser):
        val = (r1 if vv == 'V1' else r4)[m]; n = n1 if vv == 'V1' else n4; se = np.sqrt(val * (1 - val) / n); x = i + (k - 1.5) * w
        ax.bar(x, val, w * 0.9, color=col, edgecolor=(INK if hat else 'white'), linewidth=0.4, hatch=('////' if hat else None), label=sl if i == 0 else None)
        ax.errorbar(x, val, yerr=se, color=INK, lw=0.6, capsize=1.2)
        if i == 2: ax.text(x, val + se + 0.005, f'{val * 100:.1f}', ha='center', va='bottom', fontsize=6.3)
        log['fig1a'][f"{lab.replace(chr(10), ' ')}|{sl}"] = [round(val, 4), n]
ax.axhline(A, color=INK, lw=0.8, ls=(0, (4, 3)))
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups_a]); ax.set_ylim(0, 0.24); ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2]); ax.set_yticklabels(['0', '5', '10', '15', '20'])
ax.set_ylabel('False certification, global null (%)'); ax.legend(loc='upper left', fontsize=6.3, ncol=2, handlelength=1.3, columnspacing=0.8)
plabel(ax, '(a) Simulated panels')
ax = axs[1]; log['fig1b'] = {}
for k, (sl, r, col, hat) in enumerate(bars_b):
    ax.bar(k, r[0], 0.72, color=col, edgecolor=(INK if hat else 'white'), linewidth=0.4, hatch=('////' if hat else None))
    ax.errorbar(k, r[0], yerr=r[1], color=INK, lw=0.6, capsize=1.5)
    ax.text(k, r[0] + r[1] + 0.008, f'{r[0] * 100:.1f}', ha='center', va='bottom', fontsize=6.5, fontweight=('bold' if col == C_ENV else 'normal'))
    log['fig1b'][sl] = r
ax.axhline(A, color=INK, lw=0.8, ls=(0, (4, 3)))
ax.set_xticks(range(5)); ax.set_xticklabels(['Holm\nNW', 'Simes\nNW', 'Holm\nEWC', 'Simes\nEWC', 'FLOOR'], fontsize=6.6)
ax.set_ylim(0, 0.42); ax.set_yticks([0, 0.05, 0.1, 0.2, 0.3, 0.4]); ax.set_yticklabels(['0', '5', '10', '20', '30', '40'])
plabel(ax, f"(b) Returns resampled from the data ({v1['n']} reps)")
save(fig, 'fig1_level_global_null', axes=list(axs), ids=['a', 'b'],
     exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width'], 'reason': 'panel (a) has three groups of four bars, panel (b) one group of five; widths follow the bar count'}])

# ============ Figure 2: FDR of the regions-independent rule against the joint error rate of FLOOR and the theme layer ============
LAB = {'S0': 'global\nnull', 'S1': 'like the\ndata', 'S2': 'sparse\nstrong', 'S3': 'dense\nweak', 'S4': 'with\nreversals',
       'S5': 'one per\nfactor', 'S6': 'one per\ntheme', 'S7': 'mixed\nbreadth'}   # one per factor / theme: every factor (theme) has a premium in exactly one region; spelled out in the caption
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={'width_ratios': [2.2, 1.1], 'wspace': 0.08}, sharey=True)
for ax, dgp, scs, ttl in [(axs[0], 'A', ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'], '(a) $t$-statistics with the estimated correlation (1,000 reps)'),
                          (axs[1], 'B2', ['S0', 'S1', 'S5', 'S6'], '(b) Resampled returns (500 reps)')]:
    w = 0.27; log[f'fig2_{dgp}'] = {}
    for k, (key, lab, col) in enumerate([('M2', 'Partial conjunction assuming independent regions: false discovery rate', C_M2),
                                          ('BMEQ5_joint', 'FLOOR (this paper): probability that any bound is too high', C_ENV),
                                          ('Theme_bonf', 'Theme layer (this paper): probability that any theme is over-certified', C_THEME)]):
        vals = [S2[f'{dgp}_{sc}']['M2_FDR'][0] if key == 'M2' else S2[f'{dgp}_{sc}']['err'][key][0] for sc in scs]
        xs = np.arange(len(scs)) + (k - 1) * w
        ax.bar(xs, vals, w * 0.92, color=col, edgecolor='white', linewidth=0.4, label=lab)
        if key == 'M2':
            for x, v in zip(xs, vals):
                if v >= 0.07: ax.text(x, v + 0.006, f'{v * 100:.0f}', ha='center', va='bottom', fontsize=6.3)
        log[f'fig2_{dgp}'][key] = dict(zip(scs, vals))
    ax.axhline(A, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(range(len(scs))); ax.set_xticklabels([LAB[s] for s in scs], fontsize=6.2); plabel(ax, ttl)
axs[0].set_ylim(0, 0.42); axs[0].set_yticks([0, 0.05, 0.1, 0.2, 0.3, 0.4]); axs[0].set_yticklabels(['0', '5', '10', '20', '30', '40']); axs[0].set_ylabel('Error rate, each against its 5% target (%)')
axs[0].legend(loc='upper left', fontsize=6.3, handlelength=1.2)
save(fig, 'fig2_independence_assumption', axes=list(axs), ids=['a', 'b'],
     exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width'], 'reason': 'panel (a) shows eight scenarios, panel (b) four; widths follow the scenario count'}])

# ============ Figure 3: true signals certified at the same level (cell and factor layers) ============
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={'width_ratios': [3, 1.25, 2], 'wspace': 0.14}, sharey=True)
for ax, dgp, scs, names, ttl in [(axs[0], 'A', ['S1', 'S3', 'S2'], ['Like the data', 'Dense weak', 'Sparse strong'], '(a) Cells, $t$-statistics'),
                                 (axs[1], 'B2', ['S1'], ['Like the data'], '(b) Cells, resampled')]:
    w = 0.26; log[f'fig3_{dgp}'] = {}
    for k, (key, lab, col) in enumerate([('Holm', 'Holm', C_HOLM), ('Simes', 'Simes closed testing', C_SIMES), ('BMEQ5', 'FLOOR (this paper)', C_ENV)]):
        tru = [S2[f'{dgp}_{sc}']['true']['cell_all'] for sc in scs]; vals = [S2[f'{dgp}_{sc}']['bound']['cell_all'][key] for sc in scs]
        xs = np.arange(len(scs)) + (k - 1) * w
        ax.bar(xs, [v / t for v, t in zip(vals, tru)], w * 0.92, color=col, edgecolor='white', linewidth=0.4, label=lab)
        for x, v, t in zip(xs, vals, tru): ax.text(x, v / t + 0.008, f'{v:.0f}', ha='center', va='bottom', fontsize=6.4, fontweight=('bold' if key == 'BMEQ5' else 'normal'))
        log[f'fig3_{dgp}'][lab] = {sc: [v, t] for sc, v, t in zip(scs, vals, tru)}
    ax.set_xticks(range(len(scs))); ax.set_xticklabels([f'{nm}\n({S2[f"{dgp}_{sc}"]["true"]["cell_all"]:.0f} true)' for nm, sc in zip(names, scs)], fontsize=6.4)
    ax.set_xlim(-0.6, len(scs) - 0.4); plabel(ax, ttl)
ax = axs[2]; w = 0.26; log['fig3_factor'] = {}
for k, (key, lab, col) in enumerate([('M1', 'Holm, factor by factor', C_HOLM), ('M5', 'Simes, factor by factor', C_SIMES), ('BMEQ5', 'FLOOR (this paper)', C_ENV)]):
    pts = [('A', 'S1'), ('B2', 'S1')]; tru = [S2[f'{d}_{sc}']['true']['f1_all'] for d, sc in pts]; vals = [S2[f'{d}_{sc}']['bound']['f1_all'][key] for d, sc in pts]
    xs = np.arange(2) + (k - 1) * w
    ax.bar(xs, [v / t for v, t in zip(vals, tru)], w * 0.92, color=col, edgecolor='white', linewidth=0.4)
    for x, v, t in zip(xs, vals, tru): ax.text(x, v / t + 0.008, f'{v:.0f}', ha='center', va='bottom', fontsize=6.4, fontweight=('bold' if key == 'BMEQ5' else 'normal'))
    log['fig3_factor'][lab] = {f'{d}_{sc}': [v, t] for (d, sc), v, t in zip(pts, vals, tru)}
ax.set_xticks(range(2)); ax.set_xticklabels([f'$t$-statistics\n({S2["A_S1"]["true"]["f1_all"]:.0f} true)', f'Resampled\n({S2["B2_S1"]["true"]["f1_all"]:.0f} true)'], fontsize=6.4)
ax.set_xlim(-0.6, 1.6); plabel(ax, '(c) Factors in $\\geq$1 region, like the data')
axs[0].set_ylim(0, 0.68); axs[0].set_yticks([0, 0.2, 0.4, 0.6]); axs[0].set_yticklabels(['0', '20', '40', '60']); axs[0].set_ylabel('True signals certified (%)')
axs[0].legend(loc='upper left', fontsize=6.4, handlelength=1.2)
save(fig, 'fig3_power', axes=list(axs), ids=['a', 'b', 'c'],
     exemptions=[{'panels': ['a', 'b', 'c'], 'checks': ['panel-width', 'horizontal-gutter'], 'reason': 'panels hold three, one and two groups of bars; widths follow the group count'}])

# ============ Real data: cell p-values (same functions as real_v7.py), thresholds (v7_calibration.json, k >= 5) ============
D = Data(); cells, xs = D.cells('post_pub'); cells = cells.reset_index(drop=True)
keys = [(f, u) for f, u in zip(cells.factor, cells.unit)]; st = Struct(cells); m = st.m
X = make_panel(xs, keys, D.M0, D.M1); mean, se, T, E, valid = nw_stats(X)
ewc = EWC(valid); se_e = ewc.se_from_lambda(ewc.G(E).sum(0) ** 2); tt = mean / se_e; p = tdist.sf(tt, ewc.nu)
cal = json.load(open(RES + 'real/v7_calibration.json'))['post_pub']['5']; tQ = np.array(cal['tQ']); KQ = np.array(cal['K'])
ps = np.sort(p); order = np.argsort(p)
h = 0
for i in range(m, 0, -1):
    if not (ps[m - i:] <= A * np.arange(1, i + 1) / i).any(): h = i; break
holm = np.zeros(m, bool)
for i, c in enumerate(order):
    if p[c] <= A / (m - i): holm[c] = True
    else: break


def d_env(mask):
    sp = np.sort(p[mask]); return int(max(0, (np.searchsorted(sp, tQ, side='right') - KQ + 1).max())) if mask.any() else 0


def d_simes(mask):
    sp = np.sort(p[mask]); k = len(sp)
    if k == 0: return 0
    u = np.arange(1, k + 1); return int(max(0, (1 - u + np.searchsorted(sp, u * A / h, side='right')).max()))


UNIT = cells.unit.to_numpy(); allm = np.ones(m, bool)
bb = pd.read_csv(RES + 'real/bme_bounds_v7.csv'); bb = bb[(bb.period == 'post_pub') & (bb.kappa == 0) & (bb.kmin == 5) & (bb.layer == 'cell')].set_index('set').bound
assert d_env(allm) == bb['all'] and all(d_env(UNIT == u) == bb['u_' + u] for u in ['usa', 'developed', 'emerging', 'frontier']), 'envelope recompute mismatch'
if not PSEUDO: assert bb['all'] == 63 and d_simes(allm) == 11 and int(holm.sum()) == 6 and int((tt > 3).sum()) == 44, 'baseline recompute mismatch'   # real-data values
log['check'] = dict(env_all=d_env(allm), simes_all=d_simes(allm), holm=int(holm.sum()), h=h, n_cells=m)

# ============ Figure 4: post-publication t-statistics by region and certified counts ============
UN = ['usa', 'developed', 'emerging', 'frontier']; UL = ['United\nStates', 'Developed\n(ex US)', 'Emerging', 'Frontier']
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.3}); ax = axs[0]; rng = np.random.default_rng(3); log['fig4a'] = {}
for i, u in enumerate(UN):
    mk = UNIT == u; v = tt[mk]
    vp = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
    for b in vp['bodies']: b.set_facecolor(PSAGE if u == 'usa' else PBLUE); b.set_edgecolor('none'); b.set_alpha(0.95)
    ax.scatter(i + rng.uniform(-0.16, 0.16, mk.sum()), v, s=4, color=(SAGE if u == 'usa' else LBLUE), alpha=0.9, linewidths=0, rasterized=True)
    ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, lw=1.0)
    log['fig4a'][u] = dict(n=int(mk.sum()), median_t=round(float(np.median(v)), 2), share_pos=round(float((v > 0).mean()), 3), n_p05=int((p[mk] <= 0.05).sum()))
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(UL); ax.set_ylabel('Post-publication $t$-statistic (EWC)')
plabel(ax, f'(a) {m} factor–region cells')
ax = axs[1]; grp = [('All cells', allm), ('Outside\nthe US', UNIT != 'usa'), ('United\nStates', UNIT == 'usa')]; x = np.arange(3); log['fig4b'] = {}
for off, f_, col, lab in [(-0.26, lambda mk: int(holm[mk].sum()), C_HOLM, 'Holm'), (0, d_simes, C_SIMES, 'Simes closed testing'), (0.26, d_env, C_ENV, 'FLOOR (this paper)')]:
    vals = [f_(mk) for _, mk in grp]
    ax.bar(x + off, vals, 0.25, color=col, edgecolor='white', linewidth=0.4, label=lab)
    for xi, v_ in zip(x, vals): ax.text(xi + off, v_ + 0.9, str(v_), ha='center', fontsize=6.6, fontweight=('bold' if col == C_ENV else 'normal'))
    log['fig4b'][lab] = {g.replace('\n', ' '): v_ for (g, _), v_ in zip(grp, vals)}
ax.set_xticks(x); ax.set_xticklabels([f'{g}\n({int(mk.sum())})' for g, mk in grp], fontsize=6.6); ax.set_ylim(0, 72); ax.set_ylabel('Certified positive cells')
ax.legend(loc='upper right', fontsize=6.4, handlelength=1.2); plabel(ax, '(b) Lower bounds, 95% simultaneous')
save(fig, 'fig4_cells_by_region', axes=list(axs), ids=['a', 'b'],
     exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width'], 'reason': 'distribution panel is wider than the bar panel by design'}])

# ============ Figure 5: ordered p-values and the three threshold curves ============
K2 = min(320, m); i = np.arange(1, K2 + 1); fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.scatter(i, ps[:K2], s=7, color=GREY, linewidths=0, zorder=2, label='Sorted $p$-values of the cells')
ax.plot(i, A / (m - i + 1), color=ROSE, lw=1.3, label='Holm')
ax.plot(i, i * A / h, color=C_SIMES, lw=1.5, label='Simes closed testing')
ax.plot(KQ, tQ, color=C_ENV, lw=2.0, marker='o', ms=3.0, mfc=C_ENV, mec='white', mew=0.4, label='FLOOR (this paper), $k\\geq5$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.9, 340); ax.set_ylim(5e-6, 0.5); ax.set_xlabel('Rank $k$'); ax.set_ylabel('Threshold for the $k$th smallest $p$-value')
ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 300]); ax.set_xticklabels(['1', '2', '5', '10', '20', '50', '100', '200', '300'])
below = np.array([int((ps <= v).sum()) for v in tQ]); dk_ = below - KQ + 1; ks_ = int(KQ[np.argmax(dk_)]); ts_ = float(tQ[np.argmax(dk_)]); nb_ = int(below[np.argmax(dk_)])
ax.plot([ks_], [ts_], marker='o', ms=6.5, mfc='none', mec=DARK, mew=1.1, zorder=5); ax.axhline(ts_, color=DARK, lw=0.7, ls=(0, (2, 2)), zorder=1)
ax.annotate(f'$k={ks_}$: {nb_} $p$-values lie below the\ndashed line, so at least\n{nb_} $-$ {ks_} + 1 = {nb_ - ks_ + 1} cells are positive', xy=(ks_, ts_), xytext=(1.15, 1.6e-2), fontsize=6.4, color=DARK,
            arrowprops=dict(arrowstyle='-', color=DARK, lw=0.6))
ax.legend(loc='lower right', fontsize=6.4, handlelength=1.4)
log['fig5_kstar'] = dict(k=ks_, threshold=ts_, below=nb_, bound=nb_ - ks_ + 1)
log['fig5'] = dict(tQ={int(k): float(f'{v:.4g}') for k, v in zip(KQ, tQ)}, simes_h=h, holm_first=A / m, below_env={int(k): int((ps <= v).sum()) for k, v in zip(KQ, tQ)})
save(fig, 'fig5_threshold_curves')

# ============ Figure 6: bounds hold however the reader selects cells after the fact ============
tk = pd.read_csv(RES + 'real/topk_v7.csv'); tk = tk[(tk.period == 'post_pub') & (tk.kappa == 0) & (tk.kmin == 5)].sort_values('k')
ks = tk.k.to_numpy(); env = tk.bound.to_numpy(); sim = tk.simes.to_numpy(); hol = tk.holm.to_numpy()
for k_ in (20, 50, 100):
    mk = np.zeros(m, bool); mk[order[:k_]] = True; assert d_env(mk) == env[k_ - 1], 'top-k mismatch'
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={'width_ratios': [1, 1.0], 'wspace': 0.78}); ax = axs[0]
ax.plot(ks[:62], ks[:62], color=GREY, lw=0.8, ls=(0, (2, 2)), label='All selected cells')
ax.step(ks, hol, where='mid', color=C_HOLM, lw=1.6, label='Holm')
ax.step(ks, sim, where='mid', color=C_SIMES, lw=1.6, label='Simes closed testing')
ax.step(ks, env, where='mid', color=C_ENV, lw=2.1, label='FLOOR (this paper)')
for k0 in (50, 100):
    ax.annotate(f'top {k0}: at least {env[k0 - 1]}', xy=(k0, env[k0 - 1]), xytext=(k0 + 8, env[k0 - 1] - 13), fontsize=6.6, color=DARK, arrowprops=dict(arrowstyle='-', color=DARK, lw=0.6))
ax.set_xlim(1, 200); ax.set_ylim(0, 62); ax.set_xlabel('Cells selected (largest $t$ first)'); ax.set_ylabel('Certified positive among them')
ax.legend(loc='upper left', fontsize=6.3, handlelength=1.3); plabel(ax, '(a) Any top-$k$ selection')
log['fig6a'] = {int(k): dict(envelope=int(e), simes=int(s), holm=int(hh)) for k, e, s, hh in zip(ks, env, sim, hol) if k in (6, 10, 20, 30, 50, 75, 100, 150, 200)}
TH = cells.theme; pub = cells.factor.map(D.det.pub_year).astype(int)
sets = [('All cells', allm), ('Outside the US', UNIT != 'usa'), ('United States', UNIT == 'usa'),
        ('Cells with $t > 2$', tt > 2), ('Cells with $t > 3$', tt > 3), ('Published 2000–2009', ((pub >= 2000) & (pub <= 2009)).to_numpy()),
        ('Three themes,\noutside the US', (TH.isin(['Value', 'Momentum', 'Profit Growth']) & (cells.unit != 'usa')).to_numpy())]
ph = pd.read_csv(RES + 'real/posthoc_v7.csv'); ph = ph[(ph.kmin == 5)].set_index('set').bound
for nm_, key in [('All cells', 'all'), ('Outside the US', 'non_usa'), ('United States', 'usa'), ('Cells with $t > 3$', 't_gt_3'), ('Cells with $t > 2$', 't_gt_2'), ('Published 2000–2009', 'pub_2000_2009')]:
    assert d_env(dict(sets)[nm_]) == int(ph[key]), f'posthoc mismatch {key}'
ax = axs[1]; y = np.arange(len(sets))[::-1]; ve = [d_env(mk) for _, mk in sets]; vs = [d_simes(mk) for _, mk in sets]; ns = [int(mk.sum()) for _, mk in sets]
ax.hlines(y, 0, ve, color=LBLUE, lw=2.0); ax.scatter(ve, y, s=34, color=C_ENV, zorder=3, label='FLOOR (this paper)')
ax.scatter(vs, y, s=22, facecolors='white', edgecolors=C_SIMES, linewidths=1.0, zorder=4, label='Simes closed testing')
for yi, v, v2, n in zip(y, ve, vs, ns): ax.text(max(v, v2) + 2.5, yi, f'≥ {v} of {n}' if v else f'none of {n}', va='center', fontsize=6.5, color=DARK)
ax.set_yticks(y); ax.set_yticklabels([s for s, _ in sets], fontsize=6.6); ax.set_xlim(-2.5, 92); ax.set_xticks([0, 20, 40, 60]); ax.set_xlabel('Certified positive cells')
ax.tick_params(axis='y', length=0); ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6.3, handletextpad=0.2); plabel(ax, '(b) Groups chosen after seeing the data')
log['fig6b'] = {s_.replace('\n', ' '): dict(envelope=v, simes=v2, n=n) for (s_, _), v, v2, n in zip(sets, ve, vs, ns)}
save(fig, 'fig6_posthoc', axes=list(axs), ids=['a', 'b'],
     exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width', 'horizontal-gutter'], 'reason': 'panel (b) needs room for long group labels on the left'}])

# ============ Figure 7: breadth of themes and factors ============
tb = pd.read_csv(RES + 'real/theme_breadth_v7.csv'); tb = tb[(tb.period == 'post_pub') & (tb.kappa == 0)].set_index('theme')
th_list = sorted(tb.index, key=lambda g: (-int(tb.loc[g, 'L_bonf']), -np.nanmean([tb.loc[g, f't_{u}'] for u in UN])))
M = np.array([[tb.loc[g, f't_{u}'] for u in UN] for g in th_list], float); Lb = [int(tb.loc[g, 'L_bonf']) for g in th_list]
fb = pd.read_csv(RES + 'real/bme_bounds_v7.csv'); fb = fb[(fb.period == 'post_pub') & (fb.kappa == 0) & (fb.kmin == 5) & (fb.layer == 'factor') & (fb.set == 'all')].set_index('r').bound
nF = cells.factor.nunique(); nT = len(th_list)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw={'width_ratios': [1.55, 1], 'wspace': 0.42})
ax = axs[0]; cmap = LinearSegmentedColormap.from_list('rb', ['#9E5F86', ROSE, LROSE, '#FBFBFA', PBLUE, LBLUE, BLUE, DARK])
im = ax.imshow(M, cmap=cmap, vmin=-5, vmax=5, aspect='auto')
for r_ in range(nT):
    for c_ in range(4): ax.text(c_, r_, f'{M[r_, c_]:.1f}', ha='center', va='center', fontsize=6.4, color='white' if abs(M[r_, c_]) > 3.3 else INK)
    ax.text(4.05, r_, '–' if Lb[r_] == 0 else f'≥ {Lb[r_]}', ha='center', va='center', fontsize=7, fontweight=('bold' if Lb[r_] else 'normal'), color=(C_THEME if Lb[r_] else '#888888'))
ax.text(4.05, -0.95, 'Certified\nregions', ha='center', va='center', fontsize=6.4)
ax.set_xticks(range(4)); ax.set_xticklabels(['US', 'Dev.', 'Emer.', 'Front.'], fontsize=6.6); ax.xaxis.tick_top(); ax.set_yticks(range(nT)); ax.set_yticklabels(th_list, fontsize=6.8)
ax.set_xlim(-0.5, 4.55); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cax = ax.inset_axes([0.0, -0.1, 0.78, 0.03]); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.set_label('Post-publication $t$-statistic of the theme portfolio (EWC)', fontsize=6.4); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.2)
plabel(ax, '(a) Thirteen themes in four regions')
ax = axs[1]; rr = [1, 2, 3]; w = 0.36
fv = [int(fb[r]) for r in rr]; tv = [sum(L >= r for L in Lb) for r in rr]
ax.bar(np.arange(3) - w / 2, [v / nF for v in fv], w * 0.92, color=C_ENV, edgecolor='white', label=f'Single factors ({nF})')
ax.bar(np.arange(3) + w / 2, [v / nT for v in tv], w * 0.92, color=C_THEME, edgecolor='white', label=f'Themes ({nT})')
for k_, (a_, b_) in enumerate(zip(fv, tv)):
    ax.text(k_ - w / 2, a_ / nF + 0.012, f'{a_}', ha='center', va='bottom', fontsize=6.6)
    ax.text(k_ + w / 2, b_ / nT + 0.012, f'{b_}', ha='center', va='bottom', fontsize=6.6)
ax.set_xticks(range(3)); ax.set_xticklabels(['≥ 1', '≥ 2', '≥ 3']); ax.set_xlabel('Regions with a positive premium')
ax.set_ylim(0, 0.5); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]); ax.set_yticklabels(['0', '10', '20', '30', '40', '50']); ax.set_ylabel('Share certified (%)')
ax.legend(loc='upper right', fontsize=6.4, handlelength=1.2); plabel(ax, '(b) Breadth: factors versus themes')
log['fig7'] = dict(themes={g: [round(float(v), 2) for v in M[i_]] + [Lb[i_]] for i_, g in enumerate(th_list)}, factors={r: fv[k_] for k_, r in enumerate(rr)}, themes_count={r: tv[k_] for k_, r in enumerate(rr)}, nF=nF, nT=nT)
save(fig, 'fig7_breadth', axes=list(axs), ids=['a', 'b'],
     exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width'], 'reason': 'the heatmap needs more width than the bar panel'}])

json.dump(log, open(OUT + 'fig_numbers_v7.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in log.items() if k in ('check', 'fig1b', 'fig4b', 'fig6b', 'fig7')}, ensure_ascii=False, default=str)[:3000])
