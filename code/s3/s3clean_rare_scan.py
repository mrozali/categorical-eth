"""Writer of the strong-ETH outlier scan of the clean S3 chain: rare_eigenstates_scan.json and .txt (OUT_DIR) and the rows of
the table tab:s3rare of the note (OUT_DIR/s3c_tables/tab_rare.tex).
Definitions: running mean and sd by np.convolve(..., 'same') over W = 51 states (zero padded at the ends, sd floor 1e-30,
taken over the full block, not over the window), blocks with fewer than 3W = 153 states in the window skipped, window = central 50%
[int(.25 d), int(.75 d)), N = sum of the window sizes, pooled z per (L, sector), CV from rows around the window centre.
Reads DATA_DIR/s3/blocks/L{8..12}/{sector}.npz. Writes to OUT_DIR (never into the data tree), compares with the stored
DATA_DIR/s3/results/rare_eigenstates_scan.json key by key and the table byte by byte with supplementary/note/s3c_tables/tab_rare.tex,
then prints the correlation coefficients of the per-eigenstate off-diagonal scale with the diagonal deviation and the
CV values of the off-diagonal scale.
Usage (repository root): python code/s3/s3clean_rare_scan.py       (about 10 s with the block data, see code/checks/README.md)"""
import numpy as np, json, os
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "s3")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = os.path.join(str(DATA_DIR), 's3')
REPO_ROOT = CODE.parent
(OUT_DIR / 's3c_tables').mkdir(parents=True, exist_ok=True)
OUT = str(OUT_DIR)
SEC = ['e1', 'esgn', 'e2', 'tp', 'tm', 'c1', 'cxi']; W = 51

def run_mean(x):
    k = np.ones(W) / W; m = np.convolve(x, k, 'same')
    s = np.sqrt(np.maximum(np.convolve(x * x, k, 'same') - m * m, 1e-30)); return m, s

out = {}; corr = {}
lines = ['L sector N  sqrt(2lnN)  max|z| (bond, field, three)  n(|z|>5)  max|O_nn - running mean| (bond)   off-diag scale CV (field; Gaussian ~0.22)']
for L in (8, 9, 10, 11, 12):
    for sec in SEC:
        z = np.load(f'{DATA}/blocks/L{L}/{sec}.npz', allow_pickle=True); meta = json.loads(str(z['__meta']))
        zs = {o: [] for o in ('bond', 'field', 'three')}; absdev = []; cvs = []; N = 0
        pairs = {o: {'dev': [], 'z': []} for o in zs}; msall = []; blk_pairs = []
        for m in meta:
            b = m['id']; ev = z[b + '__evals']; od = np.argsort(ev); d = len(ev); lo, hi = int(0.25 * d), int(0.75 * d)
            if hi - lo < 3 * W: continue
            dev_blk = {}
            for o in zs:
                dg = z[b + '__diag_' + o][od]; mu, sd = run_mean(dg); zz = (dg - mu) / sd
                zs[o].append(zz[lo:hi])
                if o == 'bond': absdev.append(np.abs(dg - mu)[lo:hi])
                dev_blk[o] = (dg - mu, zz)
            N += hi - lo
            O = z[b + '__off_field']; nwin = O.shape[0]; c = nwin // 2; h = max(10, int(0.1 * d))
            rows = np.arange(max(20, c - h), min(nwin - 21, c + h))
            if len(rows) > 20:
                ms = np.array([np.nanmean(np.concatenate([O[n, :], [O[n - dd, dd - 1] for dd in range(1, 21)]]) ** 2) for n in rows])
                cvs.append(np.std(ms / ms.mean())); msall.append(ms / ms.mean())
                for o in zs:
                    pairs[o]['dev'].append(np.abs(dev_blk[o][0][lo + rows])); pairs[o]['z'].append(np.abs(dev_blk[o][1][lo + rows]))
                blk_pairs.append((ms, {o: (np.abs(dev_blk[o][0][lo + rows]), np.abs(dev_blk[o][1][lo + rows])) for o in zs}))
        if N == 0: continue
        mz = {o: float(np.max(np.abs(np.concatenate(v)))) for o, v in zs.items()}
        n5 = int(sum(np.sum(np.abs(np.concatenate(v)) > 5) for v in zs.values()))
        out[f'{L}_{sec}'] = dict(N=N, env=float(np.sqrt(2 * np.log(N))), maxz=mz, n_gt5=n5, maxabsdev_bond=float(np.max(np.concatenate(absdev))), cv_field=float(np.mean(cvs)) if cvs else None)
        r = out[f'{L}_{sec}']
        lines.append(f'{L:2d} {sec:4s} {N:6d} {r["env"]:.2f}  {mz["bond"]:.1f} {mz["field"]:.1f} {mz["three"]:.1f}  {n5:3d}  {r["maxabsdev_bond"]:.4f}  {r["cv_field"] if r["cv_field"] is None else round(r["cv_field"],2)}')
        if msall:
            from scipy.stats import spearmanr
            ms_all = np.concatenate(msall)
            cc = {}
            for o in zs:
                for kind in ('dev', 'z'):
                    x = np.concatenate(pairs[o][kind])
                    cc[f'{o}_{kind}_pearson_pooled'] = float(np.corrcoef(ms_all, x)[0, 1])
                    cc[f'{o}_{kind}_spearman_pooled'] = float(spearmanr(ms_all, x)[0])
                    # mean of per-block Pearson
                    pb = [np.corrcoef(a, b2[o][0 if kind == 'dev' else 1])[0, 1] for a, b2 in blk_pairs]
                    cc[f'{o}_{kind}_pearson_blockmean'] = float(np.mean(pb)); cc[f'{o}_{kind}_pearson_blockrange'] = [float(min(pb)), float(max(pb))]
                    cc[f'{o}_{kind}_n'] = int(len(x))
            corr[f'{L}_{sec}'] = cc

open(OUT + '/rare_eigenstates_scan.txt', 'w').write('\n'.join(lines) + '\n')
json.dump(out, open(OUT + '/rare_eigenstates_scan.json', 'w'), indent=1)

# table (writer 110427)
d = out
lab = {'e1': r'(e,\mathbf 1)', 'esgn': r'(e,\mathrm{sgn})', 'e2': r'(e,\mathbf 2)', 'tp': '(t,+)', 'tm': '(t,-)', 'c1': '(c,1)', 'cxi': r'(c,\xi)'}
rows = []
for L in (9, 10, 11, 12):
    for s in ('e1', 'esgn', 'e2', 'tp', 'tm', 'c1', 'cxi'):
        r = d.get(f'{L}_{s}')
        if not r: continue
        rows.append(f"${L}$ & ${lab[s]}$ & ${r['N']}$ & ${r['env']:.2f}$ & ${r['maxz']['bond']:.1f}$ & ${r['maxz']['field']:.1f}$ & ${r['maxz']['three']:.1f}$ & ${r['maxabsdev_bond']:.3f}$ & ${r['cv_field']:.2f}$ \\\\")
hdr = '% columns: L, sector, N (states pooled: central 50% of every block with at least 153 states), sqrt(2 ln N), max|z| for bond, field, three (z against a running mean and running sd over 51 states), largest |O_nn - running mean| for bond, CV of the per-eigenstate mean square of the off-diagonal field elements (|n-m|<=20, central 20%; Gaussian sampling ~0.22)\n'
open(OUT + '/s3c_tables/tab_rare.tex', 'w').write(hdr + '\n'.join(rows) + '\n')

print('=== comparison with stored json (key by key)')
S = json.load(open(f'{DATA}/results/rare_eigenstates_scan.json'))
print('keys equal:', sorted(S) == sorted(out), len(S), len(out))
mx = {}
for k in S:
    for f in ('N', 'env', 'n_gt5', 'maxabsdev_bond', 'cv_field'):
        dd = abs(S[k][f] - out[k][f]); mx[f] = max(mx.get(f, 0), dd)
    for o in S[k]['maxz']:
        dd = abs(S[k]['maxz'][o] - out[k]['maxz'][o]); mx['maxz'] = max(mx.get('maxz', 0), dd)
print('largest abs difference per field:', mx)
print('stored txt vs recomputed txt identical:', open(f'{DATA}/results/rare_eigenstates_scan.txt').read() == open(OUT + '/rare_eigenstates_scan.txt').read())
print('tab_rare.tex byte for byte:', open(REPO_ROOT / 'supplementary' / 'note' / 's3c_tables' / 'tab_rare.tex', 'rb').read() == open(OUT + '/s3c_tables/tab_rare.tex', 'rb').read())

print('\n=== S15/S16: excess of max|z| over sqrt(2 ln N), per L: max over sectors/observables (and which)')
for L in (8, 9, 10, 11, 12):
    ex = [(max(S[f'{L}_{s}']['maxz'].values()) - S[f'{L}_{s}']['env'], s) for s in SEC if f'{L}_{s}' in S]
    print(f'L={L}: max excess {max(ex)[0]:.3f} ({max(ex)[1]}), per sector:', ' '.join(f'{s}:{e:.2f}' for e, s in sorted(ex, key=lambda t: SEC.index(t[1]))))
    # table-precision version
    ex2 = [(max(round(v, 1) for v in S[f'{L}_{s}']['maxz'].values()) - round(S[f'{L}_{s}']['env'], 2)) for s in SEC if f'{L}_{s}' in S]
print('\n=== S17: maxabsdev_bond range per L')
for L in (8, 9, 10, 11, 12):
    v = [S[f'{L}_{s}']['maxabsdev_bond'] for s in SEC if f'{L}_{s}' in S]; print(f'L={L}: {min(v):.3f}-{max(v):.3f}')
print('\n=== S18: CV of per-eigenstate off-diagonal scale (field), per L, per sector')
for L in (8, 9, 10, 11, 12):
    v = {s: out[f'{L}_{s}']['cv_field'] for s in SEC if f'{L}_{s}' in out}
    print(f'L={L}: range {min(v.values()):.3f}-{max(v.values()):.3f}  ', ' '.join(f'{s}:{x:.3f}' for s, x in v.items()))
print('Gaussian reference sqrt(2/40) =', np.sqrt(2 / 40))
print('\n=== S19: correlation of per-eigenstate off-diagonal scale ms (field; rows = central 20% of window) with the diagonal deviation of the same eigenstate; L=12 (and 9,10,11)')
for L in (12, 11, 10, 9):
    print(f'-- L={L}')
    for key in ('field_dev_pearson_pooled', 'field_z_pearson_pooled', 'field_dev_spearman_pooled', 'field_z_spearman_pooled',
                'bond_dev_pearson_pooled', 'bond_z_pearson_pooled', 'three_dev_pearson_pooled', 'three_z_pearson_pooled',
                'field_dev_pearson_blockmean', 'field_z_pearson_blockmean'):
        v = [corr[f'{L}_{s}'][key] for s in SEC if f'{L}_{s}' in corr]
        print(f'   {key:30s} range over sectors {min(v):.3f} - {max(v):.3f}   ', ' '.join(f'{x:.2f}' for x in v))
    v = [corr[f'{L}_{s}']['field_dev_pearson_blockrange'] for s in SEC if f'{L}_{s}' in corr]
    print('   field |dev| per-block Pearson min/max over all blocks:', f'{min(a for a,b in v):.3f} {max(b for a,b in v):.3f}')
