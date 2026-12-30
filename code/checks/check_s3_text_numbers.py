"""Numbers behind the sentences of the S3 section of the note and the S3 column of Letter Table II (tab:checks), from stored result
and data files only (no diagonalization). Each section prints the statement of the paper it refers to, the numbers recomputed from
the data, and a comparison. The sections are: kappa law of the charged channels, ratios of the charged channels against omega,
entropy-exponent ranges, compensated RMS, scatter of the mean gap ratio, spread of the central averages, running means of the
seven sectors, dressed ratio, smallest gap, and the S3 column of Table II.
Reads DATA_DIR/s3/results/ and the block files DATA_DIR/s3/blocks/L8..L12/ (archive `reduced`).
Usage (repository root): python code/checks/check_s3_text_numbers.py     (about 1 s)"""
import json, os, numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "s3")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = str(DATA_DIR / 's3')
SEC = ['e1', 'esgn', 'e2', 'tp', 'tm', 'c1', 'cxi']; OBS = ['bond', 'field', 'three']; LS = [8, 9, 10, 11, 12]
NBIN = 40; EDGES = np.logspace(-3, np.log10(20.0), NBIN + 1); CEN = np.sqrt(EDGES[1:] * EDGES[:-1])
P = json.load(open(f'{DATA}/results/s3_paper_numbers.json'))
CH = {L: json.load(open(f'{DATA}/results/charged_L{L}.json')) for L in (8, 9, 10, 11, 12)}
def H(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
def rng(v, f='%.4f'): return (f + ' - ' + f) % (min(v), max(v))

# ---------------------------------------------------------------- kappa
H('kappa of the charged channels (charged_L*.json channels[*].kappa)')
print('Paper text: note, S3 section, subsection "Charged operators", paragraph "Normalization": "Here and in tables tab:s3charged and tab:s3disorder kappa divides by the number of pairs of states in the momentum blocks that the operator connects ... and not by dim W_a dim W_b as in the Letter", so the stored kappa are block-matched. The three values for Zbar differ by "1.4% at L=8, 1.2e-3 at L=9, 2.9e-4 at L=10, 1.6e-4 at L=11 and 8e-4 at L=12", and the ratio of the two channels of iA differs from 2 by "1.0%, 4e-3, 1.2e-3, 2e-4 and 5e-4". The normalization of the Letter (smaller deviations, closed forms) is checked in check_s3_kappa_closed_form.py.')
DEV = {}
for L in LS:
    k = {n: v['kappa'] for n, v in CH[L]['channels'].items()}
    z3 = [k['Zbar|e2>e1'], k['Zbar|e2>esgn'], k['Zbar|e2b>e2']]
    z5 = z3 + [k['Zbar|e1>e2b'], k['Zbar|esgn>e2b']]
    m = np.mean(z3)
    ia1 = k['iA|e1>esgn'] / k['iA|e2>e2']; ia2 = k['iA|e1>esgn'] / k['iA|e2b>e2b']; ia3 = k['iA|esgn>e1'] / k['iA|e2>e2']
    DEV[L] = max((max(z3) - min(z3)) / m, abs(ia1 - 2), abs(ia2 - 2), abs(ia3 - 2))
    print(f'L={L:2d}  Zbar 3 channels: (max-min)/mean {(max(z3)-min(z3))/m:.3e}  (max-min)/min {(max(z3)-min(z3))/min(z3):.3e}  max|k/mean-1| {max(abs(x/m-1) for x in z3):.3e} | 5 channels (max-min)/mean {(max(z5)-min(z5))/np.mean(z5):.3e}'
          f' | iA ratio e1>esgn / e2>e2 = {ia1:.6f}  dev from 2: {ia1-2:+.3e} (rel {(ia1-2)/2:+.2e}); vs e2b>e2b {ia2-2:+.3e}; esgn>e1/e2>e2 {ia3-2:+.3e}')
STATED_Z = {8: 1.4e-2, 9: 1.2e-3, 10: 2.9e-4, 11: 1.6e-4, 12: 8e-4}; STATED_IA = {8: 1.0e-2, 9: 4e-3, 10: 1.2e-3, 11: 2e-4, 12: 5e-4}
def _spr(L):
    k = {n: v['kappa'] for n, v in CH[L]['channels'].items()}; z3 = [k['Zbar|e2>e1'], k['Zbar|e2>esgn'], k['Zbar|e2b>e2']]
    return (max(z3) - min(z3)) / np.mean(z3), abs(k['iA|e1>esgn'] / k['iA|e2>e2'] - 2)
_ok = True
for L in LS:
    zs, ia = _spr(L); good = abs(zs / STATED_Z[L] - 1) < 0.05 and abs(ia / STATED_IA[L] - 1) < 0.06   # stated to one or two digits
    _ok &= good; print(f'Comparison L={L}: Zbar spread {zs:.2e} (stated {STATED_Z[L]:.1e}), iA |ratio-2| {ia:.2e} (stated {STATED_IA[L]:.1e})  ' + ('PASS' if good else 'FAIL'))
print('block-matched kappa numbers of the note:', 'PASS' if _ok else 'FAIL')

# ---------------------------------------------------------------- ratios of the charged channels
def curve(L, num, den, merge=2, nmin=2000):
    a, b = CH[L]['channels'][num], CH[L]['channels'][den]
    ca, cb = np.array(a['bins_cnt']), np.array(b['bins_cnt']); sa, sb = np.array(a['bins_s2']), np.array(b['bins_s2'])
    xs, ys, es, ns = [], [], [], []
    for i in range(0, NBIN - merge + 1, merge):
        sl = slice(i, i + merge)
        if ca[sl].sum() < nmin or cb[sl].sum() < nmin: continue
        q = (sa[sl].sum() / ca[sl].sum() / a['kappa']) / (sb[sl].sum() / cb[sl].sum() / b['kappa'])
        xs.append(np.exp(np.log(CEN[sl]).mean())); ys.append(q); es.append(q * np.sqrt(2.0 / ca[sl].sum() + 2.0 / cb[sl].sum())); ns.append(min(ca[sl].sum(), cb[sl].sum()))
    return np.array(xs), np.array(ys), np.array(es), np.array(ns)
H('ratios of the charged channels against omega at L=12')
print('Paper text: note, S3 section, subsection "Charged operators", paragraph "Sector blindness": at L=12 the Zbar channels (e,2)->(e,1) and (e,2)->(e,sgn) "agree to 1.5% at these frequencies and to 3% at every frequency", and the two channels of iA "to 4%". Letter, same subsection and paragraph: Zbar "to 3% at every frequency", iA "to 4%".')
Q = P['charged_q_table']
for lab, num, den, op in (('Zbar e2>esgn / e2>e1', 'Zbar|e2>esgn', 'Zbar|e2>e1', 'Zbar'), ('iA e1>esgn / e2>e2', 'iA|e1>esgn', 'iA|e2>e2', 'iA')):
    if op == 'Zbar': row = [Q[f'12|Zbar|e2>esgn|{w}']['Q'] for w in ('0.01', '0.05', '0.2', '1')]
    else: row = [Q[f'12|iA|e1>esgn|{w}']['Q'] for w in ('0.01', '0.05', '0.2', '1')]
    print(f'-- {lab}: table frequencies omega=0.01,0.05,0.2,1 (3 merged bins, stored charged_q_table): ' + ' '.join(f'{x:.3f}' for x in row) + f'   max |Q-1| = {max(abs(x-1) for x in row)*100:.2f}%')
    for merge, nmin in ((2, 2000), (1, 2000), (3, 2000), (2, 200)):
        x, y, e, n = curve(12, num, den, merge, nmin)
        i = np.argmax(abs(y - 1))
        tag = '  <- figure function (merge 2, nmin 2000)' if (merge, nmin) == (2, 2000) else ''
        print(f'   binning merge={merge} nmin={nmin}: {len(x)} points, omega {x.min():.4f}-{x.max():.3f}, max |ratio-1| = {abs(y[i]-1)*100:.2f}% at omega={x[i]:.3f} (ratio {y[i]:.4f} +- {e[i]:.4f}, {abs(y[i]-1)/e[i]:.1f} sigma){tag}')
        if (merge, nmin) == (2, 2000):
            print('      omega   ratio    err(stat)  npairs(min)  (ratio-1)/err')
            for xx, yy, ee, nn in zip(x, y, e, n): print(f'      {xx:7.4f} {yy:.4f}  {ee:.4f}   {int(nn):9d}   {(yy-1)/ee:+.2f}')
            print(f'      max err {e.max():.4f}; frequency range where |ratio-1|<=1.5%: ' + ('all' if np.all(abs(y - 1) <= 0.015) else 'bins failing: ' + ', '.join(f'{a:.3f}({(b-1)*100:+.1f}%)' for a, b in zip(x, y) if abs(b - 1) > 0.015)))

# ---------------------------------------------------------------- entropy exponents
H('entropy-exponent ranges (s3_paper_numbers.json exponent_fit[obs|sector][window][range].p)')
print('Paper text: Letter, section "Group symmetry: an S_3 chain", subsection "Neutral and dressed observables", paragraph "Off-diagonal elements": primary window "0.48--0.51" over L=10--12 "for the three observables in all sectors" and "0.45--0.53 over L=8--12". Note, S3 section, subsection "Off-diagonal matrix elements", paragraph "Exponents": the primary window takes the values quoted in the Letter, control windows "0.47--0.50 and 0.49--0.51 over L=10--12" (low and high window). Subsection "Diagonal matrix elements", paragraph "Three invariant observables": the entropy of a single block "would raise the fitted exponents by about 10%".')
EF = P['exponent_fit']
for win in ('primary', 'low', 'high'):
    for lr in ('10-12', '8-12'):
        v = {(o, s): EF[f'{o}|{s}'][win][lr]['p'] for o in OBS for s in SEC}
        vb = {(o, s): EF[f'{o}|{s}'][win][lr]['p_blk'] for o in OBS for s in SEC}
        lo = min(v, key=v.get); hi = max(v, key=v.get)
        print(f'{win:8s} L={lr:6s}: p range {min(v.values()):.4f} - {max(v.values()):.4f}  (min {lo}, max {hi})   per observable: ' + '  '.join(f'{o} {rng([v[(o,s)] for s in SEC],"%.3f")}' for o in OBS) +
              f'   | p_blk range {min(vb.values()):.4f} - {max(vb.values()):.4f} | p_blk/p: {min(vb[k]/v[k] for k in v):.3f} - {max(vb[k]/v[k] for k in v):.3f} (mean {np.mean([vb[k]/v[k] for k in v]):.3f}), (p_blk-p)={min(vb[k]-v[k] for k in v):.3f}-{max(vb[k]-v[k] for k in v):.3f}')
def pr(win, lr): v = [EF[f'{o}|{s}'][win][lr]['p'] for o in OBS for s in SEC]; return '%.2f--%.2f' % (min(v), max(v))
print(f'Comparison (two decimals): primary L=10-12 {pr("primary", "10-12")} (stated 0.48--0.51), primary L=8-12 {pr("primary", "8-12")} (stated 0.45--0.53), low window L=10-12 {pr("low", "10-12")} (stated 0.47--0.50), high window L=10-12 {pr("high", "10-12")} (stated 0.49--0.51).')
print('table-precision (3 decimals) extremes primary 8-12:', min(round(EF[f"{o}|{s}"]["primary"]["8-12"]["p"], 3) for o in OBS for s in SEC), max(round(EF[f"{o}|{s}"]["primary"]["8-12"]["p"], 3) for o in OBS for s in SEC))
print('e1 bond primary 8-12: p=%.4f p_blk=%.4f ratio %.3f' % (EF['bond|e1']['primary']['8-12']['p'], EF['bond|e1']['primary']['8-12']['p_blk'], EF['bond|e1']['primary']['8-12']['p_blk'] / EF['bond|e1']['primary']['8-12']['p']))

# ---------------------------------------------------------------- compensated RMS
H('compensated e^{S/2} RMS (primary window), s3_paper_numbers.json compensated[obs|sector][L]')
print('Paper text: Letter, S3 section, subsection "Neutral and dressed observables", paragraph "Off-diagonal elements": the compensated quantity "is constant within a few percent from L=10 on, and the same in all sectors to 3--5% at L=11 and 12". The note, subsection "Off-diagonal matrix elements", paragraph "Exponents", says the same.')
C = P['compensated']
for o in OBS:
    for L in LS:
        v = [C[f'{o}|{s}'][str(L)] for s in SEC]
        print(f'{o:6s} L={L:2d}: sector values {" ".join("%.4f" % x for x in v)}   (max-min)/mean {(max(v)-min(v))/np.mean(v)*100:.2f}%   stored comp_rel_spread {P["sector_blindness"][f"{o}|L{L}"]["comp_rel_spread"]*100:.2f}%   (max-min)/(2 mean) {(max(v)-min(v))/np.mean(v)/2*100:.2f}%   rms spread/mean {np.std(v)/np.mean(v)*100:.2f}%')
print('-- variation with L within a sector, (max-min)/mean over L=9..12 and L=10..12, per observable (min..max over sectors)')
for o in OBS:
    for Lset in ([9, 10, 11, 12], [10, 11, 12]):
        r = [(max(C[f'{o}|{s}'][str(L)] for L in Lset) - min(C[f'{o}|{s}'][str(L)] for L in Lset)) / np.mean([C[f'{o}|{s}'][str(L)] for L in Lset]) for s in SEC]
        print(f'{o:6s} L={Lset[0]}..12: {min(r)*100:.1f}% - {max(r)*100:.1f}%   values (bond e1): ' + ' '.join('%.4f' % C[f'{o}|e1'][str(L)] for L in LS))

_sp = [(max(v) - min(v)) / np.mean(v) * 100 for v in ([C[f'{o}|{s}'][str(L)] for s in SEC] for o in OBS for L in (11, 12))]
print(f'Comparison: spread over the sectors, (max-min)/mean, over the three observables at L=11 and 12: {min(_sp):.1f}% to {max(_sp):.1f}% (stated 3--5%).')
# ---------------------------------------------------------------- scatter of <r>
H('scatter of <r> (s3_paper_numbers.json r[L|sector].r)')
print('Paper text: note, S3 section, subsection "Level statistics": at L=8 and 9 "the values scatter by about 0.01 around the GOE value" (0.5307), and at L=12 every sector lies within 0.003 of it.')
for L in LS:
    v = np.array([P['r'][f'{L}|{s}']['r'] for s in SEC]); err = [P['r'][f'{L}|{s}']['err'] for s in SEC]
    print(f'L={L:2d}: r = ' + ' '.join('%.4f' % x for x in v) + f'  | std(ddof0) {v.std():.4f} std(ddof1) {v.std(ddof=1):.4f} max-min {v.max()-v.min():.4f} max|r-0.5307| {abs(v-0.5307).max():.4f} rms dev from GOE {np.sqrt(np.mean((v-0.5307)**2)):.4f}  mean stat err {np.mean(err):.4f}')

# ---------------------------------------------------------------- spread, running means, smallest gap (block files)
data = {}
for L in LS:
    for s in SEC:
        z = np.load(f'{DATA}/blocks/L{L}/{s}.npz', allow_pickle=True); meta = json.loads(str(z['__meta']))
        data[(L, s)] = [(m, z[m['id'] + '__evals'], {o: z[m['id'] + '__diag_' + o] for o in OBS if m['id'] + '__diag_' + o in z.files}) for m in meta]
H('spread of the central averages of O(E) between the seven sectors, L=12')
print('Paper text: Letter Table II (tab:checks), S3 column, last row (spread of O(E)): "<= 6e-4".')
for o in OBS:
    st = [P['diag'][f'12|{s}'][o]['mean'] for s in SEC]
    # recompute central 20% mean per sector (mult-weighted) from the npz
    rc = []
    for s in SEC:
        num = den = 0.0
        for m, ev, dg in data[(12, s)]:
            d = m['dim']; a = int(d * 0.4); e = int(d * 0.6)
            if e - a < 3 or o not in dg: continue
            x = dg[o][a:e]; num += m['mult'] * x.sum(); den += m['mult'] * len(x)
        rc.append(num / den)
    print(f'{o:6s} stored means {" ".join("%.6f" % x for x in st)}   spread (max-min) stored {max(st)-min(st):.3e}   recomputed from npz {max(rc)-min(rc):.3e}  (max dev from mean: {max(abs(np.array(rc)-np.mean(rc))):.3e})   other windows from stored: ' +
          f'diag stored {P["sector_blindness"][f"{o}|L12"]["diag_mean_min"]:.6f}-{P["sector_blindness"][f"{o}|L12"]["diag_mean_max"]:.6f}')

H('running means of the seven sectors at L=12 (figure code s3clean_paper.fig_diag: 59 bins between the 1% and 99% quantiles of E/L of sector e2, weighted mean per sector, bins with weight<=30 blank)')
print('Paper text: note, S3 section, subsection "Diagonal matrix elements", paragraph "Thermalization of the diagonal elements": the running means of the seven sectors "coincide to a few times 1e-3 in the bulk of the spectrum".')
rep = 'e2'
means_all = {}
for o in OBS:
    E = np.concatenate([ev for m, ev, dg in data[(12, rep)]]) / 12
    q = np.quantile(E, [0.01, 0.99]); edges = np.linspace(q[0], q[1], 60); cc = 0.5 * (edges[1:] + edges[:-1]); means = {}
    for s in SEC:
        E_ = np.concatenate([ev for m, ev, dg in data[(12, s)]]) / 12
        w_ = np.concatenate([np.full(m['dim'], float(m['mult'])) for m, ev, dg in data[(12, s)]])
        v_ = np.concatenate([dg[o] for m, ev, dg in data[(12, s)]])
        ib = np.digitize(E_, edges) - 1; ok = (ib >= 0) & (ib < len(cc))
        sw = np.bincount(ib[ok], weights=w_[ok], minlength=len(cc)); sv = np.bincount(ib[ok], weights=(w_ * v_)[ok], minlength=len(cc))
        means[s] = np.where(sw > 30, sv / np.maximum(sw, 1), np.nan)
    stack = np.array([means[s] for s in SEC]); rngb = np.nanmax(stack, 0) - np.nanmin(stack, 0)
    avg = np.nanmean(stack, axis=0)
    print(f'{o:6s}: max over bins of (max-min over sectors) = {np.nanmax(rngb):.3e} at E/L={cc[np.nanargmax(rngb)]:.3f}; median over bins {np.nanmedian(rngb):.3e}; max |mean_s - sector-average| = {np.nanmax(abs(stack-avg)):.3e}; central 50% of bins max range {np.nanmax(rngb[15:45]):.3e}')
    if o == 'bond':
        print('   bond range over sectors per bin (E/L, spread):', ' '.join(f'{c:.2f}:{r:.1e}' for c, r in zip(cc[::4], rngb[::4])))

H('dressed observable ratio (charged_L*.json diagonal_terms["DT|e2>e2b"].mean_abs_over_offdiag_rms)')
print('Paper text: note, S3 section, subsection "Charged operators", paragraph "The dressed observable": the ratio "grows from 23 to 80, by a factor that reaches 1.6 per site at the largest sizes". The values at the intermediate sizes are printed below and are not quoted in the text.')
r = {L: CH[L]['diagonal_terms']['DT|e2>e2b']['mean_abs_over_offdiag_rms'] for L in LS}
print('ratio per L:', ' '.join(f'L={L}:{r[L]:.2f}' for L in LS))
for a in LS[:-1]: print(f'   L={a}->{a+1}: factor {r[a+1]/r[a]:.3f}')
print(f'Comparison: largest factor per site {r[12]/r[11]:.3f} (L=11 to 12), stated "reaches 1.6 per site at the largest sizes".')
for La, Lb in ((8, 12), (9, 12), (10, 12), (11, 12)):
    print(f'   geometric mean per site L={La}-{Lb}: {(r[Lb]/r[La])**(1/(Lb-La)):.3f}')
print('   from table: dressed_ratio_vs_S slope 8-12 =', P['charged']['dressed_ratio_vs_S_slope_8_12'], ' 10-12 =', P.get('charged', {}).get('dressed_ratio_vs_S_slope_10_12'))

H('smallest gap in any block (union of stored eigenvalues per block, sorted)')
print('Paper text: note, S3 section, subsection "Symmetry sectors", paragraph "Checks of the construction": "at L=8--11 no gap in any block is below 1e-9, and the smallest at L=11 is 3.6e-6".')
for L in LS:
    best = (np.inf, None); below = 0; per = {}
    for s in SEC:
        mg = np.inf
        for m, ev, dg in data[(L, s)]:
            g = np.diff(np.sort(ev)); gm = g.min(); mg = min(mg, gm)
            below += int((g < 1e-9).sum())
            if gm < best[0]: best = (gm, m['id'])
        per[s] = mg
    print(f'L={L:2d}: smallest gap {best[0]:.3e} in block {best[1]}; gaps < 1e-9: {below}; per sector ' + ' '.join(f'{s}:{x:.2e}' for s, x in per.items()))

# ---------------------------------------------------------------- Letter Table II
H('Letter Table II (tab:checks), S3 column')
print('Paper text: Letter Table II, S3 column: largest L 12 | largest block 2.2e4 | <r> 0.529--0.534 | Sigma_d exponent 0.50--0.56 | variance ratio 1.94--2.07 | Gamma 1.62--1.77 | max|z|-sqrt(2 ln N) <= 1.2 | spread of O(E) <= 6e-4.')
lb = max(P['dims'][f'12|{s}']['largest'] for s in SEC)
print('largest block at L=12:', lb, ' (per sector: ' + ' '.join(f'{s}:{P["dims"][f"12|{s}"]["largest"]}' for s in SEC) + ')')
rv = [P['r'][f'12|{s}']['r'] for s in SEC]; print('gap ratio L=12:', rng(rv), ' per sector', ' '.join('%.4f' % x for x in rv), '(r_range stored:', P['r_range']['12'], ')')
for lr in ('10-12', '8-12'):
    print(f'Sigma_d exponent (minus slope vs S, L={lr}):', '  '.join(f'{o} {rng([P["sigmad_fit"][f"{o}|{s}"][lr]["minus_slope_vs_S"] for s in SEC], "%.4f")}' for o in OBS), ' all:', rng([P['sigmad_fit'][f'{o}|{s}'][lr]['minus_slope_vs_S'] for o in OBS for s in SEC]))
print('variance ratio Sigma_d^2/Sigma_od^2 L=12:', '  '.join(f'{o} {rng([P["narrow"][f"12|{s}"][o]["ratio"] for s in SEC], "%.3f")}' for o in OBS), ' all:', rng([P['narrow'][f'12|{s}'][o]['ratio'] for o in OBS for s in SEC], '%.3f'))
print('Gamma L=12:', '  '.join(f'{o} {rng([P["narrow"][f"12|{s}"][o]["gamma"] for s in SEC], "%.3f")}' for o in OBS), ' all:', rng([P['narrow'][f'12|{s}'][o]['gamma'] for o in OBS for s in SEC], '%.3f'))
R = json.load(open(f'{DATA}/results/rare_eigenstates_scan.json'))
ex = {s: max(R[f'12_{s}']['maxz'].values()) - R[f'12_{s}']['env'] for s in SEC}
print('largest excess of max|z| over sqrt(2 ln N), L=12:', f'{max(ex.values()):.3f} ({max(ex, key=ex.get)})', ' per sector', ' '.join(f'{s}:{x:.2f}' for s, x in ex.items()),
      '| per observable max:', ' '.join(f'{o} {max(R[f"12_{s}"]["maxz"][o]-R[f"12_{s}"]["env"] for s in SEC):.3f}' for o in OBS))
print('spread of central averages at L=12 (max-min over seven sectors), per observable:', '  '.join(f'{o} {max(P["diag"][f"12|{s}"][o]["mean"] for s in SEC)-min(P["diag"][f"12|{s}"][o]["mean"] for s in SEC):.3e}' for o in OBS))
