"""Numbers quoted for the spectral form factors of the S_3 chain (L = 12) and the Fibonacci chain (L = 26), from the stored curves of the figures.
Letter, section "Group symmetry: an S_3 chain", paragraph "Spectral form factor": time bins of width 0.075 in t/t_H, deviations of the seven in-sector curves from the GOE curve "at most 0.04",
the four pairs of sectors with unrelated spectra average to "at most 3e-3 in magnitude, about one standard error" over 0.1 < t/t_H < 0.8, and the two related pairs agree "level by level to 2e-12".
Letter, section "Non-invertible symmetry: the Fibonacci chain", paragraph "Spectral form factor": deviations "at most 0.06", related pairs "within 1e-13", W_+ x W_- and W_1 x W_2 "at most 3e-3".
The deviations are maxima over the bins with 0.1 < t/t_H < 3. The number of paired blocks is printed: 9, 9, 6 and 7 for the four S_3 pairs, since blocks without a partner are left out.
Reads DATA_DIR/sff/eth_sff3_numbers.json, written by code/sff/eth_sff3_three.py (archive git).
Usage (repository root): python code/checks/check_sff_text_numbers.py     (under 1 s)"""
import json
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE)]
from repo_paths import DATA_DIR  # noqa: E402
d = json.load(open(DATA_DIR / "sff" / "eth_sff3_numbers.json"))
FAIL = []
def chk(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
n, (a, b) = d["params"]["n_bins"], (0.0, 3.0)
print(f"bins: {n} on {d['params']['bin_range']}, width {(b - a) / n:.4f}")
chk("bin width 0.075", abs((b - a) / n - 0.075) < 1e-12)
for chain, secs, lim in (("s3", ("e1", "esgn", "e2", "tp", "tm", "c1", "cxi"), 0.04), ("fib", ("W+", "W-", "W1", "W2", "W3"), 0.06)):
    print(f"\n{chain}: in-sector curves, largest deviation from GOE, in standard errors, chi^2 per bin")
    for s in secs:
        v = d["auto"][f"{chain}/{s}"]
        print(f"   {s:5s} {v['dev_0p1_to_3']['max']:.4f}   {v['max_abs_dev_over_sem_0p1_3']:.2f}   {v['chi2_per_bin_sem_0p1_3']:.2f}")
    mx = max(d["auto"][f"{chain}/{s}"]["dev_0p1_to_3"]["max"] for s in secs)
    chk(f"{chain}: largest deviation {mx:.3f} rounds to {lim}", round(mx, 2) == lim)
    chk(f"{chain}: chi^2 per bin below 1.5 in every sector", all(d["auto"][f"{chain}/{s}"]["chi2_per_bin_sem_0p1_3"] < 1.5 for s in secs))
    print(f"{chain}: pairs with unrelated spectra, mean over 0.1 < t/t_H < 0.8, its standard error, paired blocks")
    un = {k: v for k, v in d["distinct"].items() if k.startswith(chain + "/")}
    for k, v in un.items(): print(f"   {k:14s} {v['mean_K_ramp']:+.4f}   {v['sem_of_ramp_mean']:.4f}   {v['n_pairs_used']}")
    chk(f"{chain}: |mean| at most 3e-3", all(round(abs(v["mean_K_ramp"]), 3) <= 0.003 for v in un.values()))
    chk(f"{chain}: |mean| below 1.5 standard errors", all(abs(v["mean_K_ramp"]) < 1.5 * v["sem_of_ramp_mean"] for v in un.values()))
    re_ = {k: v for k, v in d["identified"].items() if k.startswith(chain + "/")}
    for k, v in re_.items(): print(f"   related pair {k:14s} largest level difference {v['max_dE_pairs_used']:.1e}")
    chk(f"{chain}: related pairs agree to {'2e-12' if chain == 's3' else '1e-13'}", all(v["max_dE_pairs_used"] < (2.05e-12 if chain == "s3" else 1e-13) for v in re_.values()))
chk("paired blocks of the four S_3 pairs: 9, 9, 6, 7", [d["distinct"]["s3/" + k]["n_pairs_used"] for k in ("e1xesgn", "e2xc1", "tpxtm", "c1xcxi")] == [9, 9, 6, 7])
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
