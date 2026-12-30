"""Channel weights of one tau string at a fixed position: the corrections to the golden ratio are exponentially small in L.
Letter, main text, paragraph "Locality and sector blindness": "for equal-time quantities, such as the thermal values and the channel weights kappa of an operator at a
fixed position, we expect that these corrections are exponentially small in L", and paragraph "Checks of the ansatz: Clebsch-Gordan weights": for the strings of definite
momentum the corrections are consistent with L^-2 at large L (check_fib_trace_ratio.py, check_fib_trace_ratio_momentum.py).
Quantity: kappa(W_+ -> W_-)/kappa(W_2 -> W_3), where kappa is the squared Frobenius norm divided by the dimensions of the two sectors, for the open tau string of length
r = 2 (a) at one fixed position, away from the defect in the twisted chain, so that all momentum transfers contribute, and (b) of momentum 0 in the periodic chain and
2 pi/5L in the twisted chain, the operator of check_fib_trace_ratio.py.
Method: dense sector projections, from the eigenvectors of W_tau in the periodic chain and of the twisted translation T_tw in the twisted chain (P_1, P_2, P_3 = m mod 5 = 0, 2, 3).
Checks: for (a) the deviation from phi falls by a factor within 2% of phi^4 = 6.854 between successive sizes L >= 10, that is as phi^(-2L), and is below 1e-4 at L = 14,
for (b) it falls by less than a factor 2.1 from L = 10 to 12 and from 12 to 14, and is above 1e-3 at L = 14.
No data are read. Usage (repository root): python code/checks/check_fib_kappa_fixed_position.py     (about 3 s)"""
import sys
import numpy as np
import scipy.linalg as sl
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir  # noqa: E402
workdir()                                       # scratch files go to WORK_DIR
from twisted_sparse_stats import build_sparse  # noqa: E402
from eth_charged_string import string_arc  # noqa: E402
from fib_chain_L22 import build_Wtau, fib_states_int  # noqa: E402
from ov_stage1_untw import F2_transfer  # noqa: E402
phi = (1 + 5 ** 0.5) / 2
FAIL = []
def chk(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
def string(L, states, index):
    A = string_arc(L, states, index, 1, 2).toarray(); return (A + A.T) / 2
fix, mom = {}, {}
for L in (6, 8, 10, 12, 14):
    st = fib_states_int(L); index = {int(s): i for i, s in enumerate(st)}
    W = build_Wtau(L, st, verbose=False).toarray()
    w, V = np.linalg.eigh((W + W.T) / 2); plus = w > 0
    M2 = (V.T @ string(L, st, index) @ V) ** 2
    dp, dm = int(plus.sum()), int((~plus).sum())
    ch, T, H = build_sparse(L, 1.25)            # H is not used
    t, Z = sl.schur(T.toarray().astype(complex), output="complex")
    m = np.rint(np.angle(np.diag(t)) * 5 * L / (2 * np.pi)).astype(int) % (5 * L)
    N2 = np.abs(Z.conj().T @ string(L + 1, ch.states, ch.index) @ Z) ** 2
    s2, s3 = m % 5 == 2, m % 5 == 3; d2, d3 = int(s2.sum()), int(s3.sum())
    dims = d2 * d3 / (dp * dm)
    one = s2[None, :] & ((m[None, :] + 1) % (5 * L) == m[:, None])
    fix[L] = M2[np.ix_(~plus, plus)].sum() / N2[np.ix_(s3, s2)].sum() * dims - phi
    mom[L] = F2_transfer(L, 2) / N2[one].sum() * dims - phi
    print(f"L={L:2d}: dimensions of (W_+, W_-, W_2, W_3) = ({dp}, {dm}, {d2}, {d3}), kappa ratio minus phi: fixed position {fix[L]:+.4e}, definite momentum {mom[L]:+.4e}")
for a, b in ((8, 10), (10, 12), (12, 14)):
    print(f"L={a} to {b}: the deviation falls by {fix[a] / fix[b]:.3f} at fixed position (phi^4 = {phi ** 4:.3f}), by {mom[a] / mom[b]:.3f} at definite momentum ((L'/L)^2 = {(b / a) ** 2:.3f})")
chk("fixed position: falls as phi^(-2L), factor within 2% of phi^4 for L >= 10", all(abs(fix[a] / fix[a + 2] / phi ** 4 - 1) < 0.02 for a in (10, 12)))
chk("fixed position: below 1e-4 at L=14", abs(fix[14]) < 1e-4)
chk("definite momentum: falls slowly, by less than 2.1 per step for L >= 10, and is above 1e-3 at L=14", all(mom[a] / mom[a + 2] < 2.1 for a in (10, 12)) and mom[14] > 1e-3)
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
