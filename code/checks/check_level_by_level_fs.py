"""Level-by-level g_n comparison W_- (untwisted, k) vs W_1 (twisted, m=5k mod 5L).
Uses the project's own code path: eth_fidelity_susceptibility.{nnn_untwisted,nnn_twisted,block_fs},
eth_boundary_ops.{untwisted_blocks_full,twisted_blocks_vec} (LAMBDA set at call time, as eth_fs_integrable.py does).
Usage: python code/checks/check_level_by_level_fs.py L [L...]"""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_boundary_ops as EBO
import eth_fidelity_susceptibility as F
for L in [int(a) for a in sys.argv[1:]]:
    Vu, Vt = F.nnn_untwisted(L), F.nnn_twisted(L)
    for lam in (1.25, 0.0):
        EBO.LAMBDA = lam
        _, _, ub = EBO.untwisted_blocks_full(L); _, _, tb = EBO.twisted_blocks_vec(L)
        print(f"=== L={L} lam={lam}: untw blocks {len(ub)}, tw blocks {len(tb)}", flush=True)
        worst = 0; worst_g = 0; worst_E = 0; npair = 0
        for k, b in sorted(ub.items()):
            key = (1, (5 * k) % (5 * L))
            if key not in tb or len(b["Em"]) < 12: print(f"  k={k}: no match / small"); continue
            gu, _, Eu, (lo, hi) = F.block_fs(b["Bm"], b["Em"], Vu)
            tt = tb[key]; gt, _, Et, (lo2, hi2) = F.block_fs(tt["B"], tt["E"], Vt)
            if len(Eu) != len(Et): print(f"  k={k}: dims differ {len(Eu)} vs {len(Et)}"); continue
            dE = np.abs(Eu - Et).max()
            fin = np.isfinite(gt) & np.isfinite(gu)
            rel = np.abs(gu - gt)[fin] / gu[fin]
            relmax_over_mean = np.abs(gu - gt)[fin].max() / gu[fin].mean()
            print(f"  k={k:2d} m={key[1]:3d} dimW-={len(Eu)} dimW1={len(Et)} maxdE={dE:.1e} levels={len(gu)} nonfinite(W1)={int((~np.isfinite(gt)).sum())} nonfinite(W-)={int((~np.isfinite(gu)).sum())} "
                  f"max|dg|/g={rel.max():.2e}  max|dg|/<g>={relmax_over_mean:.2e}  n_levels_dE>1e-9: {int((np.abs(Eu-Et)[lo:hi]>1e-9).sum())}", flush=True)
            worst = max(worst, rel.max()); worst_g = max(worst_g, relmax_over_mean); worst_E = max(worst_E, dE); npair += 1
        print(f"  SUMMARY L={L} lam={lam}: pairs={npair}  max over pairs of max|dg|/g = {worst:.2e}   (code metric max|dg|/<g> = {worst_g:.2e})   max|dE| = {worst_E:.1e}", flush=True)
