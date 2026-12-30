"""Partner-sector spectra (eigenvalues only) for the S3 chain: e2b (U(C)=xi^2) and cxi2 (C-twisted, xi^2).

Usage: python s3clean_partners.py L [--outdir DIR] [--resdir DIR] [--parts DIR] [--cxi-all]
Runs lib.process_task(do_obs=False) for e2b n=0..6 and cxi2 n=0..5 (n=6..L-1 only with --cxi-all or when
the first six took under 20 minutes).  Part files are saved per task and finished tasks are skipped on restart.
Reads e2, cxi from DATA_DIR/s3/blocks/L{L}.  Writes <outdir>/e2b.npz, <outdir>/cxi2.npz and <resdir>/partners_L{L}.json
(isospectrality against e2, cxi), by default below WORK_DIR/s3_regen/.
"""
import os
import sys
import json
import time
import glob
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = str(WORK_DIR / 's3_regen')
import s3clean as lib  # noqa: E402


def part_path(parts, sector, n):
    return os.path.join(parts, '%s_n%d.npz' % (sector, n))


def run_task(ctx, parts, sector, n):
    p = part_path(parts, sector, n)
    if os.path.exists(p):
        print('skip', sector, n, flush=True)
        return
    t0 = time.time()
    out = lib.process_task(ctx, sector, n, do_obs=False, log=lambda s: print(s, flush=True))
    arr, metas = {}, []
    for bid, meta, res in out:
        arr[bid + '__evals'] = res['evals']
        metas.append(meta)
    arr['__meta'] = np.array(json.dumps(metas, default=float))
    tmp = p + '.tmp.npz'
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, p)
    print('done %s n=%d in %.1fs' % (sector, n, time.time() - t0), flush=True)


def merge(parts, sector, outdir):
    arr, metas = {}, []
    for p in sorted(glob.glob(os.path.join(parts, sector + '_n*.npz')), key=lambda s: int(s.rsplit('_n', 1)[1][:-4])):
        z = np.load(p)
        for k in z.files:
            if k == '__meta':
                metas += json.loads(str(z[k]))
            else:
                arr[k] = z[k]
    arr['__meta'] = np.array(json.dumps(metas, default=float))
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, sector + '.npz'), **arr)
    return arr, metas


def isospectral(new, old_sector, datadir):
    z = np.load(os.path.join(datadir, old_sector + '.npz'))
    old = {k[:-7]: z[k] for k in z.files if k.endswith('__evals')}
    rep = {}
    for k in new:
        if not k.endswith('__evals'):
            continue
        b = k[:-7]
        ev = np.sort(new[k])
        best = None
        for ob, eo in old.items():
            if len(eo) != len(ev):
                continue
            d = float(np.max(np.abs(ev - np.sort(eo))))
            if best is None or d < best[1]:
                best = (ob, d)
        rep[b] = dict(dim=int(len(ev)), partner=best[0] if best else None,
                      max_dE=best[1] if best else None)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('L', type=int)
    ap.add_argument('--outdir')
    ap.add_argument('--resdir')
    ap.add_argument('--parts')
    ap.add_argument('--cxi-all', action='store_true')
    a = ap.parse_args()
    L = a.L
    datadir = os.path.join(DATA_DIR, 's3', 'blocks', 'L%d' % L)
    outdir = a.outdir or os.path.join(ROOT, 'data', 'L%d' % L)
    resdir = a.resdir or os.path.join(ROOT, 'results')
    parts = a.parts or os.path.join(ROOT, 'parts', 'L%d_partners' % L)
    os.makedirs(parts, exist_ok=True)
    os.makedirs(resdir, exist_ok=True)
    t0 = time.time()
    ctx = lib.Ctx(L, 'e')
    for n in range(L // 2 + 1):
        run_task(ctx, parts, 'e2b', n)
    del ctx
    ctx = lib.Ctx(L, 'C')
    t1 = time.time()
    first = L // 2
    for n in range(first):
        run_task(ctx, parts, 'cxi2', n)
    if a.cxi_all or (time.time() - t1) < 1200:
        for n in range(first, L):
            run_task(ctx, parts, 'cxi2', n)
    rep = {}
    for sec, old in (('e2b', 'e2'), ('cxi2', 'cxi')):
        arr, _ = merge(parts, sec, outdir)
        rep.update(isospectral(arr, old, datadir))
    with open(os.path.join(resdir, 'partners_L%d.json' % L), 'w') as f:
        json.dump(rep, f, indent=1)
    print('all done, wall %.1fs' % (time.time() - t0))
    for b, r in rep.items():
        print(b, r)


if __name__ == '__main__':
    main()
