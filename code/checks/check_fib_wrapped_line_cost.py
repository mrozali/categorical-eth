"""Weight of a wrapped tau line at infinite temperature in the Fibonacci chain: phi^(-2) per site.
Letter, "Locality and sector blindness" and S5.4. The sector averages in W_- and W_+ differ
by a term of order phi^(-2(L-l)) for fixed string length l. The W_- and W_1 difference in
eq. (diagwrap) isolates the charged diagonal. The two differences have distinct coefficients.
The lasso W_tau of the periodic chain of L sites (dim H_1 = F_(L-1) + F_(L+1), the Lucas number) satisfies W^2 = 1 + W, so its eigenvalues are phi (multiplicity F_(L-1)) and
-1/phi (multiplicity F_(L+1)). Hence Tr W / dim H_1 = (phi F_(L-1) - F_(L+1)/phi) / (F_(L-1) + F_(L+1)), which falls as phi^(-2L) (times (-1)^L): the weight of a wrapped
line in the trace is phi^(-2) per site. Here: (a) the multiplicities, W^2 = 1 + W and the trace from the staged W_tau (fib_chain_L22.build_Wtau) at L = 8 and 10, (b) the ratio
|ratio(L+2)/ratio(L)| from exact integer Fibonacci numbers (mpmath, 400 digits) tends to phi^(-4) as L grows, i.e. the decay is phi^(-2L).
Usage (repository root): python code/checks/check_fib_wrapped_line_cost.py     (about 5 s)"""
import sys
import numpy as np
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
import mpmath as mp
from fib_chain_L22 import build_Wtau, fib_states_int  # noqa: E402
from fib_syk_lib import fib  # noqa: E402
mp.mp.dps = 400
phi = (1 + mp.sqrt(5)) / 2
FAIL = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
def tr_ratio(L):
    a, b = fib(L - 1), fib(L + 1)
    return (phi * a - b / phi) / (a + b)
print("(a) staged lasso W_tau of the periodic chain")
for L in (8, 10):
    st = fib_states_int(L); W = build_Wtau(L, st, verbose=False).toarray(); N = len(st)
    ev = np.linalg.eigvals(W); p = float(phi)
    n_p = int(np.sum(abs(ev - p) < 1e-8)); n_m = int(np.sum(abs(ev + 1 / p) < 1e-8))
    print(f"L={L}: dim {N} = F_{L-1} + F_{L+1} = {fib(L-1)} + {fib(L+1)}; eigenvalue phi x{n_p}, -1/phi x{n_m}; ||W^2 - 1 - W|| = {np.linalg.norm(W @ W - np.eye(N) - W):.1e}; Tr W/dim = {np.trace(W)/N:.6e} (formula {float(tr_ratio(L)):.6e})")
    check(f"L={L}: multiplicities F_(L-1) of phi and F_(L+1) of -1/phi", N == fib(L - 1) + fib(L + 1) and n_p == fib(L - 1) and n_m == fib(L + 1))
    check(f"L={L}: W^2 = 1 + W", np.linalg.norm(W @ W - np.eye(N) - W) < 1e-10)
    check(f"L={L}: Tr W/dim = formula", abs(np.trace(W) / N - float(tr_ratio(L))) < 1e-12)
print("\n(b) Tr W / dim H_1 from the multiplicities, and the ratio |ratio(L+2)/ratio(L)| against phi^-4 = %.10f" % float(phi ** -4))
for L in (8, 10, 12, 16, 20, 30, 40, 60, 100, 200):
    r0, r2 = tr_ratio(L), tr_ratio(L + 2)
    print(f"L={L:3d}: Tr W/dim = {mp.nstr(r0, 8):>16}   |ratio(L+2)/ratio(L)| = {mp.nstr(abs(r2 / r0), 10)}   relative to phi^-4: {mp.nstr(abs(r2 / r0) * phi ** 4 - 1, 3)}")
x = abs(tr_ratio(102) / tr_ratio(100)) * phi ** 4 - 1
check("|ratio(L+2)/ratio(L)| -> phi^-4 (within 1e-12 at L = 100)", abs(x) < 1e-12)
check("ratio(L) phi^(2L) tends to a constant: |ratio(102) phi^204 / (ratio(100) phi^200)| = 1 within 1e-12", abs(abs(tr_ratio(102) * phi ** 204 / (tr_ratio(100) * phi ** 200)) - 1) < 1e-12)
check("ratio(L) is O(phi^-2L) from L = 8: |ratio| phi^(2L) within (0.3, 3) for L = 8..40", all(0.3 < abs(tr_ratio(L)) * phi ** (2 * L) < 3 for L in range(8, 41)))
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
