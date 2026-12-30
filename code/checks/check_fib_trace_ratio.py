"""Cross-Hilbert trace ratio ratio_a(L) = Tr[P_+ O P_- O] / Tr[P_3 O P_2 O] at r=2.
Letter, section "Charged operators in the Fibonacci chain", subsection "Clebsch--Gordan structure", paragraph "Normalization": the ratio "decreases monotonically
from 1.6222 at L=12 to 1.6193 at L=20, toward the golden ratio phi = 1.61803.... The corrections are consistent with L^-2 at large L" (their momentum dependence is in check_fib_trace_ratio_momentum.py). Letter, main text, paragraph "Checks of the ansatz: Clebsch-Gordan weights": the
ratio of the weights kappa of the (tau,tau) channels of the periodic and twisted chains approaches "the ratio of their squared CG coefficients, the golden ratio".
Stored data used:  DATA_DIR/fibonacci/overnight/data/stage0.json (dense twisted F2_full, L=8..16), overnight/data/stage0_L18.json (L=18),
overnight/b8_t1_result.json (L=20: F2_t, F2_u from the randomized range-finder run of code/fibonacci/b8_t1_ratio20.py, and the stored extrapolation).
Usage (repository root): python code/checks/check_fib_trace_ratio.py     (about 5 s)
The untwisted numerator F2_u is recomputed here exactly by transfer matrices (ov_stage1_untw.F2_transfer, cheap at any L) for L<=18.
Claims checked: monotone decrease, the two quoted values, the local exponent -d ln(r-phi)/d ln L between L=16,18,20 in [1.8, 2.3], and a least-squares fit
r = phi + a/L^2 + b/L^3 on L>=14 with maximal residual below 5e-5. (No extrapolation is claimed.)  L=20 is NOT recomputed here (needs the 25 GB-class run, stored value used).
"""
import json
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
DATA = FIB + "overnight"       # folder with data/stage0*.json and b8_t1_result.json
from ov_stage1_untw import F2_transfer
phi = (1 + np.sqrt(5)) / 2

d0 = json.load(open(f"{DATA}/data/stage0.json")); d18 = json.load(open(f"{DATA}/data/stage0_L18.json"))
b8 = json.load(open(f"{DATA}/b8_t1_result.json"))
KNOWN = {8: 1.644706, 10: 1.626919, 12: 1.622230, 14: 1.620705, 16: 1.620000, 18: 1.619573}   # RATIO_A_KNOWN in b8_t1_ratio20.py
Ls, ratio = [], []
print("L    F2_u (transfer)    F2_t (stored)     ratio_a(L, r=2)   stored 6-digit RATIO_A_KNOWN")
for L in (8, 10, 12, 14, 16, 18):
    ft = (d0["tw"][str(L)]["r"]["2"]["F2_full"] if L <= 16 else d18["tw"]["r"]["2"]["F2_full"])
    fu = F2_transfer(L, 2)
    Ls.append(L); ratio.append(fu / ft)
    print(f"{L:<3d} {fu:16.9f} {ft:16.9f}   {fu/ft:.6f}          {KNOWN[L]:.6f}   (diff {fu/ft-KNOWN[L]:+.1e})", flush=True)
r20 = b8["L20"]["F2_u"] / b8["L20"]["F2_t"]
Ls.append(20); ratio.append(r20)
print(f"20  {b8['L20']['F2_u']:16.9f} {b8['L20']['F2_t']:16.9f}   {r20:.6f}          (stored L20 ratio_a {b8['L20']['ratio_a']:.6f}; from b8_t1_result.json, not recomputed)")
print("\nSequence (r=2):", "  ".join(f"L={L}: {x:.4f}" for L, x in zip(Ls, ratio)))
print("monotonically decreasing over L=8..20:", all(np.diff(ratio) < 0), "; over L=12..20:", all(np.diff(ratio[2:]) < 0))
print(f"Paper text: 1.6222 at L=12, here {ratio[2]:.4f}   |  1.6193 at L=20, here {ratio[-1]:.4f}")
ok = True
def chk(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name); ok &= bool(cond)
chk("monotone decrease over L=12..20", all(np.diff(ratio[2:]) < 0))
chk("1.6222 at L=12 (4 digits)", round(ratio[2], 4) == 1.6222)
chk("1.6193 at L=20 (4 digits)", round(ratio[-1], 4) == 1.6193)
chk("all values above the golden ratio", all(x > phi for x in ratio))
x = np.array(Ls, float); r = np.array(ratio)
ex = [-(np.log(r[i+1]-phi) - np.log(r[i]-phi)) / (np.log(x[i+1]) - np.log(x[i])) for i in range(len(x)-1)]
print("local exponents -dln(r-phi)/dlnL between consecutive L:", "  ".join(f"{a:.0f}-{b:.0f}: {e:.2f}" for a, b, e in zip(Ls[:-1], Ls[1:], ex)))
e3 = -(np.log(r[-1]-phi) - np.log(r[-3]-phi)) / (np.log(x[-1]) - np.log(x[-3]))
print(f"local exponent between L=16 and 20 (three points L=16,18,20): {e3:.2f}; consecutive 16-18 {ex[-2]:.2f}, 18-20 {ex[-1]:.2f}")
chk("local exponents at L=16,18,20 in [1.8, 2.3]", all(1.8 <= e <= 2.3 for e in (e3, ex[-2], ex[-1])))
m = x >= 14
A = np.vstack([np.ones(m.sum()), 1/x[m]**2, 1/x[m]**3]).T
coef, *_ = np.linalg.lstsq(A, r[m], rcond=None); res = r[m] - A @ coef
print(f"fit r = c + a/L^2 + b/L^3 on L>=14 (c free): c = {coef[0]:.6f}, a = {coef[1]:.3f}, b = {coef[2]:.3f}, max residual {abs(res).max():.1e}")
A2 = np.vstack([1/x[m]**2, 1/x[m]**3]).T
c2, *_ = np.linalg.lstsq(A2, r[m] - phi, rcond=None); res2 = r[m] - phi - A2 @ c2
print(f"fit r = phi + a/L^2 + b/L^3 on L>=14 (phi fixed): a = {c2[0]:.3f}, b = {c2[1]:.3f}, residuals " + " ".join(f"{v:+.1e}" for v in res2) + f", max {abs(res2).max():.1e}")
chk("fit r = phi + a/L^2 + b/L^3 on L>=14: max residual < 5e-5", abs(res2).max() < 5e-5)
print("\n" + ("ALL PASS" if ok else "FAIL"))
