"""Single caps of the doublet channel W_- -> W_1. Letter, section "Charged operators in the Fibonacci chain", subsection "Defect-creating
operators": "each single cap sits within 2% of Gamma = pi/2".
Runs run(L) of eth_gamma_doublet_direct.py (cell-standardized direct estimator Gamma = <r^2>/<r>^2 on pooled magnitudes) for the
sizes given, and prints the two single-cap values, the doublet-projected and bare seam, and the two Gaussian calibrations that go
through the identical cells (REAL Gaussian: pi/2 anchor, CPLX Gaussian: 4/pi anchor). For a comparison with the momentum-resolved covariance
see check_doublet_q.py. The single-cap control has theoretical q = 0.
Usage (repository root): python code/checks/check_fib_single_cap_gamma.py [L ...]    (default 14 16, about 40 s, 3 GB. L=14 returns no value, see below. L=18 about 9 min and 10 GB, not run by verify.sh)
"""
import io, re, time, contextlib
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import eth_gamma_doublet_direct as D
Ls = [int(a) for a in sys.argv[1:]] or [14, 16]
res = {}
for L in Ls:
    t0 = time.time()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            D.run(L)
    except ValueError as e:      # L=14: no energy x omega cell holds the required > 60 elements, the estimator is undefined
        print(buf.getvalue(), end=""); print(f"L={L}: estimator undefined, eth_gamma_doublet_direct.cell_stats finds no cell with > 60 elements ({e}). No value."); continue
    txt = buf.getvalue(); print(txt, end="")
    g = {k: float(v) for k, v in re.findall(r"(single cap w_[ab]|DOUBLET \(proj\)|bare \(1,1,1,1\)|calib REAL|calib CPLX):\s+Gamma(?:_direct)? = ([\d.]+)", txt)}
    res[L] = g
    print(f"  L={L}: wall time {time.time()-t0:.0f} s", flush=True)
pi2 = np.pi / 2
print(f"\n==== SUMMARY: single-cap Gamma (direct estimator) vs pi/2 = {pi2:.4f} and vs the REAL-Gaussian calibration through the same cells ====")
print(f"{'L':>3} {'cap w_a':>8} {'cap w_b':>8} {'REALcal':>8} {'CPLXcal':>8} | cap-pi/2 (a, b) | cap-REALcal (a, b) | doublet  bare")
for L, g in res.items():
    a, b, rc = g["single cap w_a"], g["single cap w_b"], g["calib REAL"]
    print(f"{L:>3} {a:8.4f} {b:8.4f} {rc:8.4f} {g['calib CPLX']:8.4f} | {a-pi2:+.3f}, {b-pi2:+.3f}  | {a-rc:+.3f}, {b-rc:+.3f}  | {g['DOUBLET (proj)']:.4f} {g['bare (1,1,1,1)']:.4f}")
print("Paper text: each single cap sits within 2% of Gamma = pi/2 = 1.5708 (Letter).")
if res:
    dev = [100 * abs(g[k] / pi2 - 1) for g in res.values() for k in ("single cap w_a", "single cap w_b")]
    print(f"Comparison: the direct estimator of the single caps deviates from pi/2 by {min(dev):.2f}% to {max(dev):.2f}% over the sizes printed above "
          f"({'within' if max(dev) <= 2.0 else 'not within'} 2%). The estimator carries an offset of about +0.03, see the REAL-Gaussian calibration through the same cells.")
