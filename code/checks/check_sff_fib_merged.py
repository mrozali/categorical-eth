"""The spectral form factor of the Fibonacci chain at L = 26 with the W_+ and W_- blocks of each momentum merged, as a diagonalization that does not resolve the lasso leaves them.
Letter, section "Non-invertible symmetry: the Fibonacci chain", paragraph "Spectral form factor": "Merging the W_+ and W_- blocks of each momentum ... gives K = 0.82 at t = t_H/2, where the
GOE curve is at 0.64, while two independent GOE spectra of the same sizes give 0.83".
Method: the estimator of code/sff/eth_sff3_three.py (unfolding, windows, bins of width 0.075 in t/t_H) on the merged spectra. The prediction for two independent GOE spectra with fractions
f_+ and f_- of the levels is f_+ K_GOE(tau/f_+) + f_- K_GOE(tau/f_-). All values are averages over the time bin that holds t_H/2.
Reads the L = 26 blocks of the periodic chain, DATA_DIR/fibonacci/eth_fir_data (archive fibonacci_bank).
Usage (repository root): python code/checks/check_sff_fib_merged.py     (about 10 s)"""
import sys
import numpy as np
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "sff")]
import eth_sff3_three as s  # noqa: E402
FAIL = []
def chk(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
Wp, Wm = s.load_untw(26)
Wp, Wm = s.unique_blocks(Wp), s.unique_blocks(Wm)
ks = sorted((k[:-2] for k in Wp if k[:-2] + "W-" in Wm), key=lambda x: int(x[1:]))
merged = [np.sort(np.concatenate([Wp[k + "W+"], Wm[k + "W-"]])) for k in ks]
fp = np.mean([len(Wp[k + "W+"]) / len(m) for k, m in zip(ks, merged)])
K, nb, M, x = s.auto_curve(merged)
i = int(np.argmin(np.abs(s.BC - 0.5)))
km = s.binavg(K)[i]; g = s.binavg(s.goe(s.TAU))[i]; p = s.binavg(fp * s.goe(s.TAU / fp) + (1 - fp) * s.goe(s.TAU / (1 - fp)))[i]
print(f"L=26: {nb} merged momentum blocks, {M} windows, fraction of W_+ levels {fp:.4f}, bin centre t/t_H = {s.BC[i]:.4f}")
print(f"K merged {km:.3f} +- {s.sem(x)[i]:.3f}   GOE curve {g:.3f}   two independent GOE spectra {p:.3f}")
chk("merged value 0.82", abs(km - 0.82) < 0.0051)
chk("GOE curve 0.64 at t_H/2", abs(g - 0.64) < 0.0151)
chk("two independent GOE spectra 0.83", abs(p - 0.83) < 0.0051)
chk("merged value within two standard errors of the two-spectrum value", abs(km - p) < 2 * s.sem(x)[i])
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
