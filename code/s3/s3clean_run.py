"""Run / merge the production ED.

  python s3clean_run.py L                  run all independent (sector,k) tasks, then merge
  python s3clean_run.py L --task-id i      run only task i (Slurm array), no merge
  python s3clean_run.py L --count          print number of tasks
  python s3clean_run.py L --merge-only     merge parts into data/L{L}/{sector}.npz + results/L{L}_summary.json
All outputs go to WORK_DIR/s3_regen/ (WORK_DIR of code/repo_paths.py), never into the data tree.
Options: --partdir DIR (default WORK_DIR/s3_regen/parts), --sectors a,b, --save-vecs (L<=9), --no-obs
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s3clean as lib  # noqa: E402

import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = str(WORK_DIR / 's3_regen')


def part_path(partdir, L, sector, n):
    return os.path.join(partdir, 'L%d' % L, '%s_n%d.npz' % (sector, n))


def save_part(path, blocks):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = {}
    metas = []
    for bid, meta, res in blocks:
        metas.append(meta)
        for k, v in res.items():
            arr['%s__%s' % (bid, k)] = np.asarray(v)
    arr['__meta'] = np.array(json.dumps(metas, default=float))
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, path)


def summarize(L, metas):
    out = dict(L=L, blocks=metas, sectors={})
    for s in lib.PRODUCTION_SECTORS:
        ms = [m for m in metas if m['sector'] == s]
        if not ms:
            continue
        def wr(sel):
            w = np.array([m['n_ratios'] * m['mult'] for m in sel], float)
            r = np.array([m['mean_r'] for m in sel], float)
            ok = (w > 0) & np.isfinite(r)
            return (float((w[ok] * r[ok]).sum() / w[ok].sum()) if ok.any() else None, int(w[ok].sum()))
        r_all, n_all = wr(ms)
        r_ns, n_ns = wr([m for m in ms if not m['self_conj']])
        out['sectors'][s] = dict(
            sector_dim=int(sum(m['mult'] * m['dim'] for m in ms)),
            n_final_blocks=len(ms), largest_block=max(m['dim'] for m in ms),
            r_all=r_all, n_ratios_all=n_all, r_noselfconj=r_ns, n_ratios_noselfconj=n_ns,
            wall_s=float(sum(m['t_total'] for m in ms)))
    out['n_final_blocks'] = len(metas)
    out['largest_block'] = max(m['dim'] for m in metas) if metas else 0
    out['peak_rss_gb'] = max(m['rss_gb'] for m in metas) if metas else 0
    out['total_block_wall_s'] = float(sum(m['t_total'] for m in metas))
    return out


def merge(L, partdir, sectors=None):
    sectors = sectors or lib.PRODUCTION_SECTORS
    metas = []
    datadir = os.path.join(ROOT, 'data', 'L%d' % L)
    os.makedirs(datadir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    tl = lib.task_list(L)
    for s in sectors:
        arrs = {}
        smeta = []
        for (sec, n, mult) in tl:
            if sec != s:
                continue
            p = part_path(partdir, L, sec, n)
            if not os.path.exists(p):
                print('missing part', p)
                continue
            z = np.load(p)
            for k in z.files:
                if k == '__meta':
                    smeta += json.loads(str(z[k]))
                else:
                    arrs[k] = z[k]
        if not smeta:
            continue
        arrs['__meta'] = np.array(json.dumps(smeta, default=float))
        arrs['__edges'] = lib.EDGES
        np.savez_compressed(os.path.join(datadir, '%s.npz' % s), **arrs)
        metas += smeta
    summ = summarize(L, metas)
    with open(os.path.join(ROOT, 'results', 'L%d_summary.json' % L), 'w') as f:
        json.dump(summ, f, indent=1, default=float)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('L', type=int)
    ap.add_argument('--task-id', type=int, default=None)
    ap.add_argument('--count', action='store_true')
    ap.add_argument('--merge-only', action='store_true')
    ap.add_argument('--partdir', default=os.path.join(ROOT, 'parts'))
    ap.add_argument('--sectors', default=None)
    ap.add_argument('--save-vecs', action='store_true')
    ap.add_argument('--no-obs', action='store_true')
    a = ap.parse_args()
    L = a.L
    tl = lib.task_list(L)
    if a.sectors:
        keep = a.sectors.split(',')
        tl = [t for t in tl if t[0] in keep]
    if a.count:
        print(len(tl))
        return
    if a.save_vecs and L > 9:
        sys.exit('--save-vecs only for L <= 9')
    if a.merge_only:
        merge(L, a.partdir, a.sectors.split(',') if a.sectors else None)
        return
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    logf = open(os.path.join(ROOT, 'logs', 'L%d%s.log' % (L, '' if a.task_id is None else '_task%d' % a.task_id)), 'a')

    def log(msg):
        line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    if a.task_id is not None:
        tl = [tl[a.task_id]]
    log('start L=%d tasks=%d' % (L, len(tl)))
    t0 = time.time()
    space = None
    ctxs = {}
    for (sec, n, mult) in tl:
        p = part_path(a.partdir, L, sec, n)
        if os.path.exists(p):
            log('skip existing %s n=%d' % (sec, n))
            continue
        x = lib.SECTORS[sec][0]
        if x not in ctxs:
            ctxs.clear()
            ctxs[x] = lib.Ctx(L, x, space)
            space = ctxs[x].S
        ctx = ctxs[x]
        blocks = lib.process_task(ctx, sec, n, mult, do_obs=not a.no_obs, keep_vecs=a.save_vecs, log=log)
        save_part(p, blocks)
        log('saved %s (rss %.2f GB, elapsed %.0fs)' % (p, lib.maxrss_gb(), time.time() - t0))
    if a.task_id is None:
        summ = merge(L, a.partdir, a.sectors.split(',') if a.sectors else None)
        log('merged; blocks=%d largest=%d total %.0fs' % (summ['n_final_blocks'], summ['largest_block'], time.time() - t0))


if __name__ == '__main__':
    main()
