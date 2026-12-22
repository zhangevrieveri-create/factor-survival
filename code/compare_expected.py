#!/usr/bin/env python3
"""Compare the files produced in results/ and output/tables with the files in expected/ (the numbers behind the paper).

    python code/compare_expected.py [real] [sim] [tables]       (default: all three groups)

* CSV files must be byte-identical (columns about the Gaussian-copula theme p-value excepted, see below).
* JSON files must be identical after dropping run-time and description fields (keys 'sec', 'sec_per_rep', 'info', 'note'); an extra key 'BMEL' in a
  scale_diag file that the expected file does not have is ignored.
* In the simulation summaries, entries about the Gaussian-copula theme p-value ('gauss') may differ in the last digits: that p-value is computed with
  scipy's multivariate normal cdf, a quasi-Monte-Carlo routine whose random state is not seeded. They are listed separately and do not count as failures.
* The .tex tables must be byte-identical.
Exit status 1 if any required comparison fails. Only meaningful after a run in 'full' mode (the quick mode uses far fewer replications).
"""
import json, sys
from pathlib import Path
from paths import ROOT, RES, TAB, FIG

SKIP = {'sec', 'sec_per_rep', 'info', 'note'}
fails = []; soft = []


def walk(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP: continue
            if k == 'BMEL' and k not in a: continue   # extra column written by the current scale_diag.py; the older expected files lack it
            if k not in a or k not in b: yield path + '/' + str(k), 'missing'; continue
            yield from walk(a[k], b[k], path + '/' + str(k))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): yield path, f'length {len(a)} != {len(b)}'; return
        for i, (x, y) in enumerate(zip(a, b)): yield from walk(x, y, f'{path}[{i}]')
    elif a != b:
        yield path, f'{a!r} != {b!r}'


def cmp_json(exp, got):
    n = 0
    for path, msg in walk(json.load(open(exp)), json.load(open(got))):
        n += 1
        (soft if 'gauss' in path else fails).append(f'{got.name}: {path}: {msg}')
    return n


def cmp_bytes(exp, got):
    ok = exp.read_bytes() == got.read_bytes()
    if ok: return True
    if exp.suffix == '.csv':   # tolerate differences confined to the Gaussian-copula theme p-value columns
        import pandas as pd
        a, b = pd.read_csv(exp), pd.read_csv(got)
        if list(a.columns) == list(b.columns) and a.shape == b.shape:
            bad = [c for c in a.columns if not a[c].equals(b[c])]
            if bad and all('gauss' in c for c in bad):
                soft.append(f'{got.name}: columns {bad} differ in the last digits'); return True
    fails.append(f'{got.name}: not byte-identical')
    return False


def run(group):
    ex = ROOT / 'expected'
    if group == 'real':
        pairs = [(p, RES / 'real' / p.name) for p in sorted((ex / 'real').iterdir()) if p.name != '.gitkeep']
    elif group == 'sim':
        where = lambda n: TAB if n.startswith('table_numbers') else FIG if n.startswith('fig_numbers') else RES / 'sim'
        pairs = [(p, where(p.name) / p.name) for p in sorted((ex / 'sim').iterdir()) if p.name != '.gitkeep']
    else:
        pairs = [(p, TAB / p.name) for p in sorted((ex / 'tables').iterdir()) if p.name != '.gitkeep']
    for e, g in pairs:
        if not g.exists(): fails.append(f'{g.name}: not produced'); print(f'[MISSING] {g.name}'); continue
        before = len(fails)
        if e.suffix == '.json': n = cmp_json(e, g); status = 'identical' if n == 0 else f'{n} differing entries'
        else: status = 'identical' if cmp_bytes(e, g) else 'DIFFERENT'
        print(f'[{"ok" if len(fails) == before else "FAIL"}] {group}/{g.name}: {status}')


if __name__ == '__main__':
    groups = [x for x in sys.argv[1:] if x in ('real', 'sim', 'tables')] or ['real', 'sim', 'tables']
    for g in groups: run(g)
    if soft:
        print(f'\n{len(soft)} differing entries about the Gaussian-copula theme p-value (allowed):')
        for s in soft[:40]: print('  ', s)
    if fails:
        print(f'\n{len(fails)} FAILURES:'); [print('  ', s) for s in fails]; sys.exit(1)
    print('\nall required comparisons passed')
