"""Numbers quoted for Fig. 2 of the Letter (fig:ratio), from the two stored data files of its L = 24 curve.
Letter, section "Charged operators in the Fibonacci chain", subsection "Clebsch--Gordan structure", paragraph "Normalization": the ratio I_{+-}/I_{23} of the (tau,tau) string channels of the
periodic and the twisted chain "is flat in omega to 1% below omega ~ 0.07. There it lies about 3% above phi at L = 24, and it falls to about 1% below phi at omega = 0.2." Main text,
paragraph "Locality and sector blindness": the ratio is nearly constant for omega below 0.07, about 3% above the golden ratio.
Method: exactly as code/fibonacci/eth_fig_main_ratio.py (which draws the figure): the profiles prof_pm of eth_string_figdata_L24_r6.npz and prof_o1 of
eth_twstr_figdata_L24.npz (centers cen_*), log-log interpolated onto the 32-point logarithmic grid in omega in [5e-3, 0.2], ratio of the two. Reported: for the points
with omega < 0.07 the spread (max-min)/mean and mean/phi - 1, and the deviation from phi at omega = 0.2. Claims: spread < 1%, mean/phi - 1 in [2.5%, 3.5%], value at
omega = 0.2 between -1.5% and -0.5% from phi.
Reads DATA_DIR/fibonacci/eth_string_figdata_L24_r6.npz and eth_twstr_figdata_L24.npz (archive git, family DT13/DT14).
Usage (repository root): python code/checks/check_fib_fig_main_ratio_numbers.py     (about 1 s)"""
import sys
import numpy as np
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE)]
from repo_paths import DATA_DIR  # noqa: E402
FIB = DATA_DIR / "fibonacci"
phi = (1 + 5 ** 0.5) / 2
us24 = dict(np.load(FIB / "eth_string_figdata_L24_r6.npz")); tw24 = dict(np.load(FIB / "eth_twstr_figdata_L24.npz"))
WLO, WHI = 5e-3, 2e-1
def il(xq, x, y):
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return np.exp(np.interp(np.log(xq), np.log(x[m]), np.log(y[m])))
g = np.exp(np.linspace(np.log(WLO), np.log(WHI), 32))
r = il(g, us24["cen_pm"], us24["prof_pm"]) / il(g, tw24["cen_o1"], tw24["prof_o1"])
print("omega, ratio W+->W- / W2->W3 at L=24, ratio/phi - 1:")
for w, x in zip(g, r): print(f"  {w:.4f}  {x:.4f}  {100*(x/phi-1):+.2f}%")
sel = g < 0.07
sp_ = (r[sel].max() - r[sel].min()) / r[sel].mean(); off = r[sel].mean() / phi - 1; end = r[-1] / phi - 1
print(f"\npoints with omega < 0.07: {sel.sum()} (omega {g[sel].min():.4f} to {g[sel].max():.4f}), spread (max-min)/mean = {100*sp_:.2f}%, mean/phi - 1 = {100*off:+.2f}%")
print(f"omega = {g[-1]:.3f}: ratio {r[-1]:.4f}, ratio/phi - 1 = {100*end:+.2f}%")
FAIL = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
check("flat to 1% below omega ~ 0.07 (spread < 1%)", sp_ < 0.01)
check("about 3% above phi below 0.07 (2.5% to 3.5%)", 0.025 <= off <= 0.035)
check("falls to about 1% below phi at omega = 0.2 (-1.5% to -0.5%)", -0.015 <= end <= -0.005)
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
