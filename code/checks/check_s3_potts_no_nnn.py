"""Potts chain without the next-nearest-neighbour term vs the full model, L=10. Letter, section "Group symmetry: an S_3 chain", subsection "The model": without the term the level statistics stay below the GOE value, with mean gap ratios 0.495--0.509 at L=10 (over the blocks with
k != -k), and with it every sector has mean gap ratios 0.529--0.534 at L=12.
Definition: H = J1 sum d(s_i,s_{i+1}) + J2 sum d(s_i,s_{i+2}) + J4 sum (X+X^T) (pipeline convention, J3=0),
Potts-only = (J1,J2,J4)=(1,0,1), full = (1,1,1).  Per (sector,k) block with k != -k (no reflection partner, so no parity
split), mean adjacent-gap ratio over the central 80% of the block spectrum (s3clean.mean_r, frac=0.8).
The script runs the seven sectors of the pipeline (code/s3/s3clean.py) and also prints the range of the six sectors without (e,2).
Usage (repository root): python code/checks/check_s3_potts_no_nnn.py [L ...]   (default 10, about 3 min, no stored data needed)"""
import time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "s3")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
import numpy as np
import s3clean as C
from s3chain import hamiltonian, couplings

def make_ctx(L, x, J2):
    ctx = C.Ctx(L, x)
    J = couplings(L, clean=True)
    J['J1'][:] = 1; J['J2'][:] = J2; J['J3'][:] = 0; J['J4'][:] = 1
    ctx.H = hamiltonian(ctx.S, J, ctx.g, clean=True).tocsr()
    return ctx

def run(L, J2):
    res = {}
    ctxs = {}
    for sec in C.PRODUCTION_SECTORS:
        x = C.SECTORS[sec][0]
        if x not in ctxs: ctxs[x] = make_ctx(L, x, J2)
        ctx = ctxs[x]
        rs = []
        for n in range(L):
            k = C.momentum(sec, n, L)
            if C.is_selfconj(k): continue
            out = C.process_task(ctx, sec, n, 1, do_obs=False)
            for bid, meta, r in out:
                rs.append((n, meta['dim'], meta['mean_r'], meta['n_ratios']))
        res[sec] = rs
    return res

for L in map(int, sys.argv[1:] or [10]):
    for J2, name in ((0.0, 'Potts only J1=J4=1, J2=0, J3=0'), (1.0, 'full model J1=J2=J4=1, J3=0 (control)')):
        t0 = time.time(); res = run(L, J2)
        print(f'\n=== L={L}  {name}  ({time.time()-t0:.0f}s)')
        allb, secm = [], []
        for sec, rs in res.items():
            r = np.array([x[2] for x in rs]); w = np.array([x[3] for x in rs]); nn = [x[0] for x in rs]
            m = float((r * w).sum() / w.sum()); secm.append(m); allb += list(r)
            print(f'  {sec:5s} nblocks={len(rs):2d} dims={[x[1] for x in rs]}  block r: min {r.min():.4f} max {r.max():.4f}  sector mean (weighted by #ratios) {m:.4f}  unweighted {r.mean():.4f}')
        print(f'  range of sector means (seven sectors): {min(secm):.4f} - {max(secm):.4f}   range of all block r: {min(allb):.4f} - {max(allb):.4f}   n_blocks={len(allb)}')
        sm6 = [m for s_, m in zip(res, secm) if s_ != 'e2']
        print(f'  variant, six sectors without e2 (the first version of this comparison had e1,esgn,t+,t-,c1,cw only): sector means {min(sm6):.4f} - {max(sm6):.4f}')
