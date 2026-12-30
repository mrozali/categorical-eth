"""Complex conjugation and reflection on the twisted Fibonacci chain.
Letter, section "Non-invertible symmetry: the Fibonacci chain", subsection "The twisted sector" (about the reflection and complex conjugation of the twisted chain): "On the twisted chain the
reflection and complex conjugation each reverse the crossing convention at the seam ..., so neither is a symmetry, but their product is."
Checked here on the twisted chain H_tw(lambda = 1.25) with L = 6 and 8 physical anyons (marked-defect chain of L+1 links, built by twisted_sparse_stats.build_sparse):
  (1) bare complex conjugation is not a symmetry: ||H* - H|| / ||H|| (about 0.25 at L = 6 and 0.19 at L = 8);
  (2) no bare link reflection j -> (c - j) mod (L+1) is a symmetry, for any of the L+1 centers c: min over c of ||R_c H R_c^T - H|| / ||H||;
  (3) the product R_c K (reflection times complex conjugation, R Theta in the Letter) with the center c = L (the reflection R_tw that eth_gamma_lock_derivation.py uses as P_t(center 16) K at L = 16) is a symmetry:
      R_tw H* R_tw^-1 = H to 1e-12. The scan over all centers shows which centers give an antiunitary symmetry.
Everything is built from the Hamiltonian, no data are read.  Usage (repository root): python code/checks/check_fib_twisted_antiunitary.py     (about 5 s)"""
import sys
import numpy as np
import scipy.sparse as sp
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from twisted_sparse_stats import build_sparse  # noqa: E402
from impurity_braided_stats import reflection_perm  # noqa: E402
FAIL = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
nrm = lambda A: sp.linalg.norm(A)
for L in (6, 8):
    ch, T, H = build_sparse(L, 1.25); H = H.tocsr(); D = ch.D; n0 = nrm(H)
    print(f"\n=== L = {L}: twisted chain of {L+1} links, dim {D}, hermitian {nrm(H - H.getH())/n0:.1e} ===")
    dK = nrm(H.conj() - H) / n0
    print(f"bare conjugation: ||H* - H||/||H|| = {dK:.3f}")
    check(f"L={L}: bare complex conjugation is not a symmetry (> 0.1)", dK > 0.1)
    uni, anti = {}, {}
    for c in range(L + 1):
        p = reflection_perm(ch, c); R = sp.csr_matrix((np.ones(D), (p, np.arange(D))), shape=(D, D))
        uni[c] = nrm(R @ H @ R.T - H) / n0; anti[c] = nrm(R @ H.conj() @ R.T - H) / n0
        print(f"  center c = {c}: reflection alone ||R H R^T - H||/||H|| = {uni[c]:.3e},  R H* R^T = H residual {anti[c]:.3e}")
    check(f"L={L}: no bare reflection is a symmetry (min over centers > 1e-2)", min(uni.values()) > 1e-2)
    check(f"L={L}: R_tw = reflection about c = L, times K, is a symmetry (residual < 1e-12)", anti[L] < 1e-12)
    print(f"antiunitary symmetric centers (< 1e-12): {[c for c in anti if anti[c] < 1e-12]}")
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
