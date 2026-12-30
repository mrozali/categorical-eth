"""Gamma = <x^2>/<x>^2 from the stored moduli histograms of the charged-string figure data.
Letter, section "Charged operators in the Fibonacci chain", subsection "Sector-changing ETH": "Gamma = 1.570 for O_1 at L=26", and for the
cross-sector string at L=28 and l=6 "Gamma_{+-} ~ 1.57".
Formula as eth_fig_string.py: x = bin centres of the histogram of |O_mn|/rms, m1 = sum(dens*x*dx), m2 = sum(dens*x^2*dx), Gamma = m2/m1^2.
Usage (repository root): python code/checks/check_fib_twstr_histogram_gamma.py     (about 1 s)
Data: DATA_DIR/fibonacci/eth_twstr_figdata_L{22,24,26}.npz (hist_dens_o1, hist_edges_o1: charged operator O_1; hist_*_n2: neutral twisted 2->2 channel)
and eth_string_figdata_L{24,28}_r6.npz (cross-sector W_+ <-> W_-, l=6).  pi/2 = 1.5708 (real Gaussian), 4/pi = 1.2732.
"""
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
DATA = FIB.rstrip("/")
def gam(he, hd):
    hc = 0.5 * (he[:-1] + he[1:]); dx = np.diff(he)
    m1 = np.sum(hd * hc * dx); m2 = np.sum(hd * hc**2 * dx)
    return m2 / m1**2, float(np.sum(hd * dx))
print(f"pi/2 = {np.pi/2:.4f}")
for L in (22, 24, 26):
    z = np.load(f"{DATA}/eth_twstr_figdata_L{L}.npz")
    for ch in ("o1", "n2"):
        g, norm = gam(z[f"hist_edges_{ch}"], z[f"hist_dens_{ch}"])
        print(f"eth_twstr_figdata_L{L}: {ch}  Gamma(histogram) = {g:.4f}   (histogram norm {norm:.4f}, {z[f'hist_n_{ch}']} entries in hist_n)")
g26 = gam(np.load(f"{DATA}/eth_twstr_figdata_L26.npz")["hist_edges_o1"], np.load(f"{DATA}/eth_twstr_figdata_L26.npz")["hist_dens_o1"])[0]
print(f"\nO_1 at L=26: Gamma = {g26:.4f}, rounded {g26:.3f}. Letter: 1.570 ({'agree' if round(g26,3)==1.570 else 'differ'} at the quoted precision)")
print("\nCross-sector W_+ <-> W_-, l=6 (Letter: Gamma_{+-} ~ 1.57 at L=28):")
for L in (24, 28):
    z = np.load(f"{DATA}/eth_string_figdata_L{L}_r6.npz")
    g, norm = gam(z["hist_edges"], z["hist_dens"])
    print(f"eth_string_figdata_L{L}_r6: Gamma_+-(histogram) = {g:.4f}   (histogram norm {norm:.4f})")
print("\nNote: the histogram estimate is binned (50 bins to ~4.8 rms). The value from the raw pairs at L=26 was 1.5725 (not recomputable from the tree), 0.002 above the histogram value.")
