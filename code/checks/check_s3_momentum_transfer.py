"""Momentum-transfer scan of the disorder operators I_T and I_T A at L=10 (and L=9). Note, S3 section, subsection "Disorder operators", paragraph "Sector blindness and momentum
transfer": relative to q=0 the weight below omega ~ 0.1 is 0.80 at q=pi/L into (t,-) and 0.62--0.64 at q=2pi/L into (t,+), at L=10.
Operator D_T[o](q) = (1/L) sum_j e^{iqj} T_T^j o_0 T_e^{-j}, maps (a,k) -> (b,k-q) (s3clean_disorder.py).  The pipeline uses
q_b = -arg(theta_b)/L: q=0 into (t,+), q=-pi/L into (t,-).  The 'next allowed transfer' into (t,+) is q = +-2pi/L (e^{iqL}theta=1).
Everything is the pipeline's own code (Sources, target_blocks, run_target, same bins/windows/cutoff 6 spacings); only q_of is overridden.
Weight definitions (variants, all computed): V1 = binned <|M|^2>/kappa_nz in the three bins below omega=0.1 (omega ~ 0.005,0.02,0.1 as in
the stored table), V2 = count-weighted mean of <|M|^2>/kappa_nz over those bins, V3 = fraction of the total windowed sum|M|^2 lying below
omega = 0.11 (bin edge 0.1104).  Each is quoted as a ratio to the q=0 channel with the same source into (t,+), and
(for q=-pi/L, into (t,-)) also relative to the q=0 channel from the partner source (e1 <-> esgn, A-charge exchanges the source pair).
Usage (repository root): python code/checks/check_s3_momentum_transfer.py L [L ...]   (L=9: ~20 s, L=10: ~4 min, 2 to 3 GB, no stored data needed except disorder_L*.json for the comparison)"""
import time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "s3")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = str(DATA_DIR / 's3')
import json
import numpy as np
import s3clean_disorder as D
from s3clean import EDGES, NBIN

OPSUSED = ['IT', 'ITA']
QSHIFT = {}   # (sector) -> override of q

def q_override(sector, L):
    return QS[sector]
D.q_of = q_override

def run(L):
    global QS
    setup = D.Setup(L)
    t0 = time.time()
    srcs = D.Sources(setup, D.FRAC, None)
    print(f'L={L} sources built {time.time()-t0:.0f}s', flush=True)
    configs = {'q=0 (tp)': ('tp', 0.0), 'q=-pi/L (tm)': ('tm', -np.pi / L),
               'q=+2pi/L (tp)': ('tp', 2 * np.pi / L), 'q=-2pi/L (tp)': ('tp', -2 * np.pi / L)}
    acc = {c: {} for c in configs}
    for sector, ns in (('tp', range(L // 2 + 1)), ('tm', range(0, (L - 1) // 2 + 1))):
        for n in ns:
            tblks, info = D.target_blocks(setup, sector, n, D.FRAC)
            psec, pn = D.partner(sector, n, L)
            pb = D.derive_target(setup, tblks, psec, pn) if (psec, pn) != (sector, n) else None
            for cname, (sec, q) in configs.items():
                if sec != sector: continue
                QS = {sector: q}
                D.run_target(setup, srcs, tblks, sector, n, acc[cname], ops=OPSUSED)
                if pb is not None:
                    QS = {psec: q}
                    D.run_target(setup, srcs, pb, psec, pn, acc[cname], ops=OPSUSED)
            print(f'  target {sector} n={n} done ({time.time()-t0:.0f}s)', flush=True)
    # summarise
    ibins = [int(np.digitize(w, D.EDGES) - 1) for w in (0.005, 0.02, 0.1)]
    below = [i for i in range(NBIN) if EDGES[i + 1] <= 0.1105]
    res = {}
    for cname in configs:
        for (op, a, b), ch in acc[cname].items():
            if (a, b) not in D.EXPECTED[op]: continue
            P = np.array(ch.pairs).reshape(-1, 7)
            fro2 = P[:, 2].sum(); ddnz = P[:, 5].sum(); kn = fro2 / ddnz
            cnt, s2 = ch.cnt, ch.s2
            v1 = [s2[i] / cnt[i] / kn for i in ibins]
            v2 = s2[below].sum() / cnt[below].sum() / kn
            v3 = s2[below].sum() / s2.sum()
            res[(cname, op, a, b)] = dict(kn=kn, v1=v1, v2=v2, v3=v3, cnt=[int(cnt[i]) for i in ibins],
                                         prof=[float(s2[i] / cnt[i] / kn) if cnt[i] else None for i in range(NBIN)])
    return res, time.time() - t0

def report(L, res, el):
    below = [i for i in range(NBIN) if EDGES[i + 1] <= 0.1105]
    print(f'\n##### L={L}  ({el:.0f}s)')
    # check q=0 and q=-pi/L against stored json
    try:
        S = json.load(open(f'{DATA}/results/disorder_L{L}.json'))['channels']
        mx = 0.0
        for (c, op, a, b), r in res.items():
            if c in ('q=0 (tp)', 'q=-pi/L (tm)'):
                st = S[f'{op}|{a}>{b}']['bin_msq_over_kappa_nz']; om = S[f'{op}|{a}>{b}']['bin_cnt']
                mine = [r['prof'][i] for i in [int(np.digitize(w, D.EDGES) - 1) for w in D.OMEGAS]]
                mx = max(mx, max(abs(x / y - 1) for x, y in zip(mine, st) if y))
        print(f'check: pipeline reproduction of stored bin_msq_over_kappa_nz (q=0 and q=-pi/L channels): max rel diff {mx:.2e}')
    except Exception as e:
        print('stored comparison unavailable', e)
    for op in OPSUSED:
        print(f'\n--- operator {op}')
        keys = sorted(k for k in res if k[1] == op)
        for k in keys:
            r = res[k]
            print(f'  {k[0]:15s} {k[2]:5s}>{k[3]:3s} kappa_nz={r["kn"]:.4e} V1(bins 0.005,0.02,0.1)=' + ' '.join(f'{x:.3f}' for x in r['v1']) + f'  V2={r["v2"]:.3f} V3={r["v3"]:.4f}')
        def ratio(num, den):
            a, b = res[num], res[den]
            return [x / y for x, y in zip(a['v1'], b['v1'])], a['v2'] / b['v2'], a['v3'] / b['v3']
        print('  ratios relative to q=0 (same source unless stated):')
        pairs = []
        for a in ('e1', 'esgn', 'e2'):
            for tgt, c in (('tm', 'q=-pi/L (tm)'), ('tp', 'q=+2pi/L (tp)'), ('tp', 'q=-2pi/L (tp)')):
                num = (c, op, a, tgt)
                if num in res:
                    # same-source q=0 reference, else partner source
                    den = ('q=0 (tp)', op, a, 'tp')
                    if den in res: pairs.append((num, den, 'same source'))
        # partner-source reference for sources that have no q=0 channel (e1 for ITA, esgn for IT is tm only)
        for num in [k for k in res if k[1] == op and k[0] != 'q=0 (tp)']:
            if (num, ('q=0 (tp)', op, num[2], 'tp'), 'same source') in pairs: continue
            alt = {'e1': 'esgn', 'esgn': 'e1'}.get(num[2])
            if alt and ('q=0 (tp)', op, alt, 'tp') in res:
                pairs.append((num, ('q=0 (tp)', op, alt, 'tp'), f'partner source {alt}'))
        for num, den, tag in pairs:
            v1, v2, v3 = ratio(num, den)
            print(f'    {num[0]:15s} {num[2]}>{num[3]} / q=0 {den[2]}>{den[3]} [{tag}]: V1 ' + ' '.join(f'{x:.3f}' for x in v1) + f'  V2 {v2:.3f}  V3 {v3:.3f}')
        # summary ranges
        for lab, sel in (('q=-pi/L (tm)', lambda c: c == 'q=-pi/L (tm)'), ('q=+2pi/L (tp)', lambda c: c == 'q=+2pi/L (tp)'), ('q=-2pi/L (tp)', lambda c: c == 'q=-2pi/L (tp)')):
            rows = [(num, den) for num, den, tag in pairs if sel(num[0])]
            if not rows: continue
            v1s = [x for num, den in rows for x in ratio(num, den)[0]]
            v2s = [ratio(num, den)[1] for num, den in rows]; v3s = [ratio(num, den)[2] for num, den in rows]
            print(f'  SUMMARY {lab}: V1 range {min(v1s):.3f}-{max(v1s):.3f}   V2 range {min(v2s):.3f}-{max(v2s):.3f}   V3 range {min(v3s):.3f}-{max(v3s):.3f}')
        for lab in ('q=-pi/L (tm)', 'q=+2pi/L (tp)'):
            fine = []
            for num, den, tag in pairs:
                if num[0] != lab: continue
                pn, pd = res[num]['prof'], res[den]['prof']
                rr = [pn[i] / pd[i] for i in below if pn[i] and pd[i]]
                fine.append((min(rr), max(rr)))
                print(f'    fine bins (all {len(rr)} log bins with omega<0.11) {lab} {num[2]}>{num[3]} / q=0 {den[2]}>{den[3]}: {min(rr):.3f}-{max(rr):.3f}')
            if fine: print(f'  SUMMARY fine bins {lab}: {min(a for a,b in fine):.3f}-{max(b for a,b in fine):.3f}')
        # weight moving to omega~0.5-1: profile of q=0 vs 2pi/L for e2
    k0 = ('q=0 (tp)', 'ITA', 'e2', 'tp'); k2 = ('q=+2pi/L (tp)', 'ITA', 'e2', 'tp'); k1 = ('q=-pi/L (tm)', 'ITA', 'e2', 'tm')
    if k0 in res and k2 in res:
        print('\n  ITA e2 profile <|M|^2>/kappa_nz vs omega bin centre (q=0, -pi/L, +2pi/L) and ratios to q=0:')
        for i in range(NBIN):
            if None in (res[k0]['prof'][i], res[k2]['prof'][i], res[k1]['prof'][i]): continue
            w = np.sqrt(EDGES[i] * EDGES[i + 1])
            if w < 0.01 or w > 3: continue
            print(f'    omega={w:7.4f}  {res[k0]["prof"][i]:.3f} {res[k1]["prof"][i]:.3f} {res[k2]["prof"][i]:.3f}   ratios {res[k1]["prof"][i]/res[k0]["prof"][i]:.3f} {res[k2]["prof"][i]/res[k0]["prof"][i]:.3f}')

for L in map(int, sys.argv[1:]):
    res, el = run(L)
    report(L, res, el)
