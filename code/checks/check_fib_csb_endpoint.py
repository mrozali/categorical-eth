"""Endpoint of the interval-charge splitting. Note, section "Neutral operators in the Fibonacci chain", subsection "Diagonal ETH", paragraph "Sector
blindness", caption of the figure on the wrapping: the two sizes collapse onto a single function of L-ell "with endpoint Delta_{L-1} = 1/phi^3 to within 1e-3".  Prints the stored interval-charge splitting Delta_ell (W+ minus W- ETH-curve splitting,
first entry of DATA/csb_dials_L*.json[interval][ell]) near the endpoint ell = L-1 against 1/phi^3, with the stored
per-sector fluctuation (second entry) and conservation gates.
Usage: python check_fib_csb_endpoint.py
"""
import os, json, glob, re
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
phi = (1 + 5 ** 0.5) / 2
target = phi ** -3
print(f"1/phi^3 = {target:.10f}   (phi^-3 = sqrt5 - 2)")
for f in sorted(glob.glob(os.path.join(DATA, "csb_dials_L*.json"))):
    R = json.load(open(f)); L = R["L"]
    print(f"\n=== {os.path.basename(f)}: L={L} lambda={R['lam']}; entries per ell: [Delta, Sigma_d*sqrt(D_b) (stored fluct.), gate W, gate P]")
    for fam in ("interval", "braid"):
        print(f"  family {fam}: ell, L-ell, Delta_ell, Delta/(1/phi^3)")
        for ell in sorted(int(x) for x in R[fam])[-4:]:
            v = R[fam][str(ell)]
            print(f"    ell={ell:2d}  L-ell={L-ell:2d}  Delta={v[0]:.6f}   ratio {v[0]/target:.5f}   stored[1]={v[1]:.5f}  gates {v[2]:.1e} {v[3]:.1e}")
    d = R["interval"][str(L - 1)][0]
    print(f"  ENDPOINT interval Delta_(L-1) = {d:.6f} vs 1/phi^3 = {target:.6f}: difference {d-target:+.6f}, relative {(d-target)/target:+.4%}")
    print(f"   Paper text: endpoint = 1/phi^3 to within 1e-3.  Comparison: |difference| = {abs(d-target):.1e}, within 1e-3: {abs(d-target) < 1e-3}")
