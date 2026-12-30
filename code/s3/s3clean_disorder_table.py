"""Writer of the rows of the table tab:s3disorder of the note (OUT_DIR/s3c_tables/tab_disorder.tex), from the stored
DATA_DIR/s3/results/disorder_L{8..11}.json and the entropies S of DATA_DIR/s3/results/s3_paper_numbers.json.
Compares the file byte for byte with supplementary/note/s3c_tables/tab_disorder.tex and prints the strength ratios
I_(a->b) / I_(a'->b) = mean_sq ratio * exp((S_a - S_a')/2) of the note (section on the disorder operators).
Usage (repository root): python code/s3/s3clean_disorder_table.py   (seconds)"""
import json, os, numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "s3")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = os.path.join(str(DATA_DIR), 's3')
REPO_ROOT = CODE.parent
OUT = str(OUT_DIR / 's3c_tables'); os.makedirs(OUT, exist_ok=True)
P = json.load(open(f'{DATA}/results/s3_paper_numbers.json'))['S']
name = {'IT': r'I_{\sT}', 'ITA': r'I_{\sT}A', 'IC': r'I_{\sC}', 'ICZ': r'I_{\sC}Z^\dagger'}
lab = {'e1': r'(e,\mathbf 1)', 'esgn': r'(e,\mathrm{sgn})', 'e2': r'(e,\mathbf 2)', 'e2b': r"(e,\mathbf 2')", 'tp': '(t,+)', 'tm': '(t,-)', 'c1': '(c,1)', 'cxi': r'(c,\xi)', 'cxi2': r'(c,\xi^2)'}
rows = []; RAT = {}
for L in (8, 9, 10, 11):
    d = json.load(open(f'{DATA}/results/disorder_L{L}.json')); ch = d['channels']
    S = lambda s: P[f'{L}|{s if s not in ("e2b",) else "e2"}']['S'] if f'{L}|{s if s!="e2b" else "e2"}' in P else P[f'{L}|{"cxi" if s=="cxi2" else s}']['S']
    I = {k: np.exp((S(k.split('|')[1].split('>')[0]) + S(k.split('|')[1].split('>')[1])) / 2) * v['mean_sq'] for k, v in ch.items()}
    r = lambda a, b: I[a] / I[b] if a in I and b in I else np.nan
    pairs = {'IT  e2>tp / e1>tp   (expect 1/sqrt2=0.707)': ('IT|e2>tp', 'IT|e1>tp'),
             'ITA e2>tm / e1>tm   (expect 0.707)': ('ITA|e2>tm', 'ITA|e1>tm'),
             'IT  esgn>tm / e2>tm (expect sqrt2=1.414)': ('IT|esgn>tm', 'IT|e2>tm'),
             'ITA esgn>tp / e2>tp (expect 1.414)': ('ITA|esgn>tp', 'ITA|e2>tp'),
             'IC  esgn>c1 / e1>c1 (expect 1)': ('IC|esgn>c1', 'IC|e1>c1'),
             '[other, different targets] IC e2>cxi / e1>c1': ('IC|e2>cxi', 'IC|e1>c1')}
    for kk, (a, b) in pairs.items(): RAT.setdefault(kk, {})[L] = float(r(a, b))
    for k, v in ch.items():
        op, c = k.split('|'); a, b = c.split('>')
        if a == 'e2b': continue
        rows.append(f"${L}$ & ${name[op]}$ & ${lab[a]}\\to{lab[b]}$ & ${v['kappa']:.3e}".replace('e-0', r'\times10^{-').replace('e-', r'\times10^{-') + '}$' + f" & ${v['Gamma']:.3f}$ & ${v['Q']:.3f}$ \\\\")
txt = '% columns: L, operator, channel, kappa (exact infinite-temperature mean square, momentum-pooled), Gamma (central-50% window, |omega|<6 mean spacings), Q = (<|M|^2>/kappa) relative to the reference channel (first listed for each operator); channels from the U(C)=xi^2 copy (e,2'"'"') equal those from (e,2) by U(T) and are omitted\n' + '\n'.join(rows) + '\n'
open(OUT + '/tab_disorder.tex', 'w').write(txt)
old = open(REPO_ROOT / 'supplementary' / 'note' / 's3c_tables' / 'tab_disorder.tex').read()
print('tab_disorder.tex byte for byte identical:', txt.encode() == old.encode(), ' rows:', len(rows))
if txt != old:
    import difflib
    for l in list(difflib.unified_diff(old.splitlines(), txt.splitlines(), lineterm=''))[:20]: print(l)
print('\n=== S45 strength ratios I_{a->b}/I_{a\'->b} = mean_sq ratio * exp((S_a-S_a\')/2), per L')
for kk, v in RAT.items():
    vals = list(v.values())
    print(f'{kk:55s}', ' '.join(f'L={L}:{x:.3f}' for L, x in v.items()), f'  range {min(vals):.3f}-{max(vals):.3f}')
print('printed in note: 0.73-0.81 (I_T, 1/sqrt2), 0.70-0.73 (I_T A), 1.29-1.43 (I_T, sqrt2), 1.28-1.44 (I_T A), 0.98-1.05 (I_C, 1)')
