"""Exponent of the diagonal fluctuation, Sigma_d vs D_b.  Letter Table II, Fibonacci column, gives 0.47--0.51 for the exponent of
Sigma_d (caption: ranges run over the sectors and the observables), and the Letter, section "Neutral operators in the Fibonacci chain",
subsection "Diagonal and off-diagonal ETH", gives "a fitted exponent of -0.48 for O_c". The note, subsection "Diagonal ETH", gives -0.48 for O_c as well.

DEFINITION (identical to the fit of eth_plots.py, function `sl_ch`, behind the figure on the diagonal fluctuations):
  * data: the banked chaotic runs, lambda = 1.25, every size L that has blocks:  untwisted W_- and W_+ (L = 14..30, `eth_untw` npz + Fir lowmem),
    twisted sector 1 (W_1) and sector 2 (W_2, = W_3 by the exact P_D K copy) (L = 14..28 as banked).  Loaded exactly as eth_plots.main().
  * per (family, L) one point: D_b = mean block dimension, Sigma_d = sqrt(mean over blocks of sigma2_diag(E, O_nn, lo, hi)) with the quartile window
    lo = n/4, hi = 3n/4 stored in the npz (`eth_plots.pooled`, `eth_lib.sigma2_diag`), blocks with finite sigma2_d and sigma2_od only.
    W_1 uses the selector that drops the self-conjugate blocks m = 0, 5L/2 and keeps m < 5L/2.
  * exponent = slope of the least-squares line  log Sigma_d = a + s log D_b  (np.polyfit degree 1), over the points listed.  Quoted error = standard
    error of the slope from the residual scatter (not in the original script, added here).
  * 'pooled' = all points of the four families (W_-, W_+, W_1, W_2) in ONE fit (as the original sl_ch); 'per sector' = the points of that family alone.
    'all observables' = the 3 x 4 families in one fit (an additional, unweighted pooling, shown because the caption of Table II says "sectors and observables").
  * integrable (lambda = 0) W_-: same definition, L = 14..24.
The 12 slopes of the table give the range of Table II, and the pooled O_c value is the fitted exponent quoted for O_c.
Reads only banked data (archive `fibonacci_bank`), no recomputation of spectra.
Usage (repository root): python code/checks/check_fib_diag_exponent.py     (about 15 s, 3.4 GB)
"""
import time
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
t0 = time.time()
import eth_plots as P                      # only its data-access functions are used, main() is not run
from eth_fir_load import fir_untw_runs, fir_tw_runs

untw = P.runs("eth_untw_L*_lam*.npz"); tw = P.runs("eth_tw_L*_lam*.npz")
untw.update(fir_untw_runs()); tw.update(fir_tw_runs())
untw_ch = {L: r for (L, lam), r in untw.items() if lam == 1.25}
untw_in = {L: r for (L, lam), r in untw.items() if lam == 0.0}
tw_ch = {L: r for (L, lam), r in tw.items() if lam == 1.25}
FAM = [("W-", P.SEL["untw W-"], None, untw_ch), ("W+", P.SEL["untw W+"], None, untw_ch),
       ("W1", None, lambda L: P.selector("tw s1", L), tw_ch), ("W2", None, lambda L: P.selector("tw s2", L), tw_ch)]
OBSN = {"eps": "O_eps", "c2": "O_c", "j": "O_j"}

def points(rd, name, sel, perL):
    out = []
    for L in sorted(rd):
        p = P.pooled(rd[L], perL(L) if perL else sel, name)
        if p: out.append((L, p["Db"], p["sigma_d"]))
    return out

def fit(pts):
    L, D, S = (np.array(x) for x in zip(*pts))
    x, y = np.log(D), np.log(S)
    (s, a), cov = np.polyfit(x, y, 1, cov=True) if len(x) > 3 else (np.polyfit(x, y, 1), np.full((2, 2), np.nan))
    return s, np.sqrt(cov[0, 0]), len(x)

pts = {(f[0], n): points(f[3], n, f[1], f[2]) for f in FAM for n in OBSN}
print("Points per family (L values):")
for f in FAM:
    print(f"  {f[0]:3s}: L = {[p[0] for p in pts[(f[0], 'c2')]]}")
print("\nSigma_d vs D_b exponent s (Sigma_d ~ D_b^s), slope of the log-log least-squares line, 'slope (stderr) [n points]'\n")
hdr = f"{'':26s}" + "".join(f"{OBSN[n]:>26s}" for n in OBSN)
print(hdr)
res = {}
for f in FAM:
    row = f"{'sector ' + f[0]:26s}"
    for n in OBSN:
        s, e, k = fit(pts[(f[0], n)]); res[(f[0], n)] = s
        row += f"{s:+.4f} ({e:.4f}) [{k}]".rjust(26)
    print(row)
row = f"{'POOLED four sectors':26s}"
for n in OBSN:
    allp = [p for f in FAM for p in pts[(f[0], n)]]
    s, e, k = fit(allp); res[("pool", n)] = s
    row += f"{s:+.4f} ({e:.4f}) [{k}]".rjust(26)
print(row)
allp = [p for f in FAM for n in OBSN for p in pts[(f[0], n)]]
s_all, e_all, k_all = fit(allp)
print(f"\nPOOLED over four sectors AND three observables (one fit): {s_all:+.4f} ({e_all:.4f}) [{k_all} points]")
print("Mean of the per-observable pooled slopes:", f"{np.mean([res[('pool', n)] for n in OBSN]):+.4f}")
sl = [res[(f[0], n)] for f in FAM for n in OBSN]
print(f"Range of all 12 (sector, observable) slopes: {min(sl):+.4f} .. {max(sl):+.4f};  range of the three pooled-sector slopes: {min(res[('pool', n)] for n in OBSN):+.4f} .. {max(res[('pool', n)] for n in OBSN):+.4f}")
print("\nIntegrable point (lambda = 0), untwisted W_-:")
for n in OBSN:
    q = points(untw_in, n, P.SEL["untw W-"], None); s, e, k = fit(q)
    print(f"  {OBSN[n]:6s}: {s:+.4f} ({e:.4f}) [{k} points, L = {[p[0] for p in q]}]")
print(f"\nComparison with the paper. Table II, Fibonacci column: 0.47--0.51. The 12 slopes above give {-max(sl):.2f}--{-min(sl):.2f} (as magnitudes). "
      f"Letter and note: fitted exponent -0.48 for O_c. The pooled chaotic O_c fit gives {res[('pool','c2')]:+.4f} with {len(pts[('W-','c2')])+len(pts[('W+','c2')])+len(pts[('W1','c2')])+len(pts[('W2','c2')])} points, "
      f"and O_c in W_- alone {res[('W-','c2')]:+.4f}.")
print(f"({time.time()-t0:.0f} s)")
