"""the exponent of Sigma_d against D_b at the integrable point lambda=0
(note, section "Neutral operators in the Fibonacci chain", subsection "Diagonal ETH": Sigma_d ~ D_b^-1.04 for O_eps and D_b^-0.14 for O_c at the integrable
point. The Letter gives D_b^-0.14 for O_c).
Uses the project's own pooled statistics (eth_plots.pooled / SEL['untw W-']) on the stored lambda=0 banks
eth_untw_L{14..24}_lam0.0.npz: Sigma_d = sqrt(mean over blocks of sigma2_d), D_b = mean block dimension of
the W- blocks k=1..L/2-1.  Least-squares line in log-log, with its standard error, for several L ranges.
Also the exact analytic expectation for O_eps = -H/L: Sigma_d = detrended spacing ~ 1/D_b (exponent -1).
Usage: python check_fib_integrable_exponent.py
"""
import os, time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
import numpy as np
import eth_plots as P

LS = [14, 16, 18, 20, 22, 24]

def fit(D, S):
    x, y = np.log(D), np.log(S)
    (a, b), cov = np.polyfit(x, y, 1, cov=True) if len(x) > 2 else (np.polyfit(x, y, 1), np.full((2, 2), np.nan))
    return a, np.sqrt(cov[0, 0])

if __name__ == "__main__":
    t0 = time.time(); pts = {o: {} for o in P.OBS}
    for L in LS:
        run = P.load_run(os.path.join(DATA, f"eth_untw_L{L}_lam0.0.npz"))
        for o in P.OBS:
            p = P.pooled(run, P.SEL["untw W-"], o)
            pts[o][L] = (p["Db"], p["sigma_d"], p["nblocks"])
        del run
    print("lambda = 0, W- blocks k=1..L/2-1, pooled as in eth_plots.pooled")
    for o in P.OBS:
        print(f"\nobservable {o}")
        print(f"{'L':>3} {'blocks':>6} {'D_b (mean)':>11} {'Sigma_d':>12} {'Sigma_d*D_b':>12} {'Sigma_d*sqrt(D_b)':>18}")
        for L in LS:
            D, S, nb = pts[o][L]
            print(f"{L:3d} {nb:6d} {D:11.2f} {S:12.4e} {S*D:12.4f} {S*np.sqrt(D):18.4f}")
        print("  least-squares exponent of Sigma_d vs D_b (value +- standard error of the slope):")
        for Lset in ([14, 16, 18, 20, 22, 24], [16, 18, 20, 22, 24], [18, 20, 22, 24], [14, 16, 18, 20, 22], [20, 22, 24], [22, 24]):
            D = np.array([pts[o][L][0] for L in Lset]); S = np.array([pts[o][L][1] for L in Lset])
            a, e = fit(D, S)
            print(f"    L = {Lset[0]}..{Lset[-1]} ({len(Lset)} points): {a:+.3f} +- {e:.3f}")
    print("\nPaper text (note): exponent -1.04 for O_eps and -0.14 for O_c at the integrable point (Letter: -0.14 for O_c).")
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
