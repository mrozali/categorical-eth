"""Momentum dependence of the trace ratio in Letter S5.4.
For the periodic string of momentum zero and the twisted string of momentum 2 pi/(5L)
the corrections are consistent with L^-2 at large L. They grow approximately as the
square of the momentum difference.
Quantity: ratio(s) = Tr[P_+ O P_- O] / Tr[P_3 O_s P_2 O_s^dagger] for the open tau string of length r = 2, where O_s carries momentum 2 pi s/5L in the twisted chain
(eq. twstring). The channel W_2 -> W_3 needs s = 1 mod 5, and s = 1 is the ratio of check_fib_trace_ratio.py.
Method: dense twisted translation T_tw (Schur form, orthonormal eigenvectors labeled by m with eigenvalue exp(2 pi i m/5L)), sum of |<m+s|O|m>|^2 over m = 2 mod 5.
The numerator is computed by transfer matrices (ov_stage1_untw.F2_transfer).
Checks: s = 1 reproduces 1.6222 (L = 12), 1.6207 (L = 14), 1.6200 (L = 16), and at L = 16 the deviation from phi divided by the one at s = 1 is within 10% of s^2 for
s = -4, 6, -9, 11, and closer to s^2 at L = 16 than at L = 12.
No data are read. Usage (repository root): python code/checks/check_fib_trace_ratio_momentum.py     (about 25 s)"""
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
from ov_stage1_untw import F2_transfer  # noqa: E402
phi = (1 + 5 ** 0.5) / 2
KNOWN = {12: 1.6222, 14: 1.6207, 16: 1.6200}
SS = (1, -4, 6, -9, 11)
FAIL = []
def chk(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
rel = {}
for L in (12, 14, 16):
    ch, T, H = build_sparse(L, 1.25)            # H is not used
    A = string_arc(L + 1, ch.states, ch.index, 1, 2); A = ((A + A.T) * 0.5).toarray()
    t, Z = sl.schur(T.toarray().astype(complex), output="complex"); ev = np.diag(t)
    m = np.rint(np.angle(ev) * 5 * L / (2 * np.pi)).astype(int) % (5 * L)
    M2 = np.abs(Z.conj().T @ A @ Z) ** 2
    num = F2_transfer(L, 2)
    print(f"L={L}: dimension {ch.D}, ranks of (P_1, P_2, P_3) = {tuple(int(np.sum(m % 5 == k)) for k in (0, 2, 3))}")
    chk(f"L={L}: T_tw is normal with eigenvalues exp(2 pi i m/5L), to 1e-10", max(np.abs(t - np.diag(ev)).max(), np.abs(ev - np.exp(2j * np.pi * m / (5 * L))).max()) < 1e-10)
    dev = {}
    for s in SS:
        sel = (m[None, :] % 5 == 2) & ((m[None, :] + s) % (5 * L) == m[:, None])
        r = num / M2[sel].sum(); dev[s] = r - phi
        rel[L, s] = dev[s] / dev[1]
        print(f"   s={s:3d}: ratio {r:.6f}, minus phi {dev[s]:+.6f}, relative to s=1 {rel[L, s]:8.2f}, s^2 = {s * s}")
        if s == 1: chk(f"L={L}: s=1 gives {KNOWN[L]:.4f}", abs(round(r, 4) - KNOWN[L]) < 1e-9)
chk("L=16: deviation relative to s=1 within 10% of s^2", all(abs(rel[16, s] / s ** 2 - 1) < 0.10 for s in SS))
chk("closer to s^2 at L=16 than at L=12, for |s| = 4, 6, 9", all(abs(rel[16, s] / s ** 2 - 1) < abs(rel[12, s] / s ** 2 - 1) for s in (-4, 6, -9)))
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
