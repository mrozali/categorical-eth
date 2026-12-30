"""
Degeneracy at the fine-tuned point h=J=K=1 of the type-III chain (twisted sector), against the production point (1,1,0.5). Note, type-III section, subsection "The model and its
symmetry", footnote: at h=J=K=1 the twisted chain has an exactly degenerate level at E=-4 inside single blocks of fixed momentum (found at L=12).
Implemented with the pipeline Hamiltonian
(typeIII_clean.H_block_dense, Basis) in every block (eps, q=eta_o, k, parity p where k=0,pi).
Output: per block, number of levels within TOL_E of E=-4, and number of gaps below TOL_G (degenerate pairs).
Usage (repository root): python code/checks/check_typeIII_finetuned_point.py [L ...]    (default 12 14, no stored data needed)
"""
import time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "typeIII")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
import numpy as np
from typeIII_clean import Basis, H_block_dense, eigh_dense
from typeIII_clean_analysis import all_blocks, block_name

TOL_E = 1e-9; TOL_G = 1e-9


def cluster_mult(E, tol):
    """sizes of clusters of consecutive levels whose gaps are < tol (only sizes >= 2)"""
    g = np.diff(E); out = []; run = 1
    for x in g:
        if x < tol: run += 1
        else:
            if run > 1: out.append(run)
            run = 1
    if run > 1: out.append(run)
    return out


def scan(L, hJK):
    rows = []
    for (eps, q, m, p) in all_blocks(L, (1, -1)):
        B = Basis(L, eps, q, m, p)
        if B.D == 0:
            continue
        E, _ = eigh_dense(H_block_dense(L, B, hJK), False)
        E = np.sort(E)
        n4 = int((np.abs(E - (-4.0)) < TOL_E).sum())
        ng = int((np.diff(E) < TOL_G).sum())
        # other degenerate gaps = gaps below TOL_G that are not between two levels at -4
        at4 = np.abs(E - (-4.0)) < TOL_E
        ng_other = int(((np.diff(E) < TOL_G) & ~(at4[1:] & at4[:-1])).sum())
        rows.append(dict(eps=eps, q=q, m=m, p=p, k=B.k, D=B.D, n4=n4, ng=ng, ng_other=ng_other, E=E,
                         clusters=cluster_mult(E, TOL_G), minE_dist=float(np.abs(E + 4).min())))
    return rows


def report(L, hJK):
    t0 = time.time(); rows = scan(L, hJK)
    print(f"\n=== L={L}  (h,J,K)={hJK}   tol_E={TOL_E} tol_gap={TOL_G}")
    print(f"{'eps':>3} {'q':>2} {'m':>2} {'k/pi':>6} {'p':>2} {'D':>6} {'#E=-4':>6} {'#gaps<tol':>9} {'#other':>7} {'cluster sizes':<18} min|E+4|")
    for r in rows:
        print(f"{r['eps']:>3} {r['q']:>2} {r['m']:>2} {r['k']/np.pi:6.3f} {str(r['p']):>2} {r['D']:6d} {r['n4']:6d} {r['ng']:9d} {r['ng_other']:7d} {str(r['clusters']):<18} {r['minE_dist']:.1e}")
    # momentum-only aggregation (parity merged): fixed (eps, q, m)
    print("  -- merged over parity at fixed (eps, q, k):")
    agg = {}
    for r in rows:
        a = agg.setdefault((r['eps'], r['q'], r['m']), [0, 0, 0, []])
        a[0] += r['D']; a[1] += r['n4']; a[2] += r['ng_other']; a[3].append(r['p'])
    for (eps, q, m), a in sorted(agg.items()):
        print(f"     eps={eps:+d} q={q:+d} m={m}: D={a[0]} #E=-4 {a[1]} #other-degenerate-gaps {a[2]}")
    tot4 = sum(r['n4'] for r in rows); nb = sum(1 for r in rows if r['n4'] > 0)
    nbq = {q: sum(r['n4'] for r in rows if r['q'] == q) for q in (1, -1)}
    print(f"  SUMMARY L={L} {hJK}: blocks {len(rows)}, blocks with levels at E=-4: {nb}, total levels at -4: {tot4} (q=+1: {nbq[1]}, q=-1: {nbq[-1]}),"
          f" total degenerate gaps outside -4: {sum(r['ng_other'] for r in rows)}, blocks with any degenerate gap: {sum(1 for r in rows if r['ng']>0)}")
    for eps in (1, -1):
        sel = [r['n4'] for r in rows if r['eps'] == eps and r['q'] == 1]
        print(f"     eps={eps:+d}, q=+1 blocks: levels at -4 per block {sel}")
    print(f"  ({time.time()-t0:.1f} s)")


if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or [12, 14]
    for L in Ls:
        for hJK in ((1.0, 1.0, 1.0), (1.0, 1.0, 0.5)):
            report(L, hJK)
