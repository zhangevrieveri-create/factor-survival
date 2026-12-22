"""Replaces the error rates by the "all sets" convention (reported sets plus the least favourable set, see null0_summary.py).
Only Holm_cell, Simes_cell, BMEQ5_joint, BMEQ3_joint and the k0 = 1 joint error rate (BMEQ1g_joint for DGP A, BMEQ_joint for DGP B) are replaced;
FDR and the theme layer are unchanged. The numbers in null0_summary.json are percentages; here they become proportions."""
import json
def overlay(S2, res_dir):
    N = json.load(open(res_dir + 'sim/null0_summary.json'))
    mp = {'Holm': 'Holm_cell', 'Simes': 'Simes_cell', 'Envelope(BMEQ5)': 'BMEQ5_joint', 'BMEQ3': 'BMEQ3_joint'}
    for key, d in N.items():
        if key not in S2: continue
        e = S2[key]['err']
        for src, dst in mp.items():
            old = e[dst][0]
            assert abs(100 * old - d[src]['old'][0]) < 0.051, (key, src, old, d[src]['old'])   # old convention agrees with the full2 summary
            e[dst] = [d[src]['new'][0] / 100, d[src]['new'][1] / 100]
        k1 = 'BMEQ1g_joint' if key.startswith('A_') else 'BMEQ_joint'
        assert abs(100 * e[k1][0] - d['BMEQ1g']['old'][0]) < 0.051, (key, 'k1', e[k1], d['BMEQ1g']['old'])
        e[k1] = [d['BMEQ1g']['new'][0] / 100, d['BMEQ1g']['new'][1] / 100]
    return S2
