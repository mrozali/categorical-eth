"""The dynamics paragraph of the note (section "Neutral operators in the Fibonacci chain", subsection "The spectral function", paragraph "Dynamics as an
independent check"): typicality with four random vectors and Chebyshev evolution at L=26 and 28, "the typicality estimate reproduces the exact trace within its
1--2% statistical noise" at smaller sizes, and the normalized curve "agrees to 3--6% over t in [20, 200]" with the Fourier transform of the pooled L=22 data.
Part A: re-runs the gates of code/eth_dynamics_minimal.py in place (G0 state enumeration, G1 Chebyshev vs exact
        evolution at L=14, G2 typicality (R=4) vs the exact trace at L=16 for eps, c2, j, G3 soft FT check).
Part B: reads the stored production file DATA/eth_dyn_L{26,28}_lam1.25.npz (typicality curves) and
        recomputes the windowed deviations max|Chat - C_ETH| and the typicality-vs-exact C(0) error.
Part C: rebuilds C_ETH(t) from the stored L=22 eigen-decomposition run (DATA/eth_untw_L22_lam1.25.npz, pooled W- pairs,
        the 2e6-pair input of the note) and compares with the C_ETH curve stored in the production files.
Usage: python check_fib_dynamics.py            (the module changes the working directory to the data folder on import)
The run leaves no file in the data folder: transfer-matrix caches Wtau_L*.npz that it creates there are removed when the script exits.
"""
import os, time, atexit
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
_BEFORE = {p.name for p in Path(DATA).glob("Wtau_L*.npz")}


def _remove_new_caches():                        # the imported module works in the data folder: remove the caches the run created there
    os.chdir(str(WORK_DIR))
    for p in Path(DATA).glob("Wtau_L*.npz"):     # only this file pattern, nothing else in the data folder is touched
        if p.name not in _BEFORE and p.is_file():
            p.unlink()


atexit.register(_remove_new_caches)
import numpy as np
import eth_dynamics_minimal as D     # changes the working directory to the data folder on import
os.chdir(DATA)                       # the gate looks for eth_untw_L16_lam1.25.npz relative to the working directory
t0 = time.time()
print("PART A: gates of eth_dynamics_minimal.py (rerun)")
ok = D.run_gates()
print(f"  (gates {'all hard gates pass' if ok else 'HARD GATE FAILURE'}; G3 is a soft WARN in the script)")

print("\nPART B: stored production files, typicality R=4 vectors")
T = D.T_GRID
for L in (26, 28):
    z = np.load(f"eth_dyn_L{L}_lam1.25.npz")
    print(f"  L={L}: D={int(z['D'])}, R={int(z['R'])}, runtime of production {float(z['seconds']):.0f}s")
    for nm in D.OBS:
        Cm = z[f"Cmean_{nm}"].real; Cinf = float(z[f"Cinf_{nm}"]); c0 = float(z[f"C0exact_{nm}"])
        chat = z[f"Chat_{nm}"]; eth = z[f"eth22_Wm_{nm}"]
        devs = []
        for lo, hi in ((1, 5), (5, 20), (20, 200)):
            m = (T >= lo) & (T <= hi)
            devs.append(np.max(np.abs(chat - eth)[m]))
        se = z[f"Cse_{nm}"].real
        print(f"    {nm:>3}: C(0) typ vs exact rel dev {abs(Cm[0]-c0)/c0:.2e} | expected 1/sqrt(R D) = {1/np.sqrt(int(z['R'])*int(z['D'])):.1e} | "
              f"max|Chat-C_ETH|: t in [1,5] {devs[0]:.4f}, [5,20] {devs[1]:.4f}, [20,200] {devs[2]:.4f} | "
              f"max standard error of C(t)/C(0) over t: {np.max(np.abs(se))/c0:.1e}")

print("\nPART C: rebuild C_ETH(t) from the stored L=22 data and compare with the curves stored in the production files")
ft = D.eth_ft("eth_untw_L22_lam1.25.npz", T, fam="untw W-")
for nm in D.OBS:
    z = np.load("eth_dyn_L26_lam1.25.npz")
    stored = z[f"eth22_Wm_{nm}"]
    meta = z[f"eth22_Wm_{nm}_meta"]
    print(f"  {nm:>3}: pairs in file {ft[nm]['npairs']} (stored meta {int(meta[1])}), omega range [{ft[nm]['om_min']:.2e}, {ft[nm]['om_max']:.3f}], "
          f"max|rebuilt - stored curve| = {np.max(np.abs(ft[nm]['curve']-stored)):.2e}")
    for L in (26, 28):
        zz = np.load(f"eth_dyn_L{L}_lam1.25.npz"); m = (T >= 20) & (T <= 200)
        print(f"        L={L}: max|Chat - rebuilt C_ETH| t in [20,200] = {np.max(np.abs(zz[f'Chat_{nm}'] - ft[nm]['curve'])[m]):.4f}")
print("\nPaper text (note): typicality reproduces the exact trace within 1--2% at smaller sizes, and the curve agrees with the Fourier transform of the pooled L=22 data to 3--6% over t in [20, 200]. "
      "Compare with the deviations printed above.")
print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
