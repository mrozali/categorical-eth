"""Sup-norm outlier scan numbers of Letter Table II (Fibonacci column), from DATA_DIR/fibonacci/eth_outlier_scan.json.
Each entry (key 'L|family|observable') holds N (pooled sample size), max_z (largest detrended |z|), max_resid (largest absolute
deviation of a diagonal element from the thermal curve) and gauss_env = sqrt(2 ln N) (recomputed here as a check).
Prints, per entry, the excess max_z - sqrt(2 ln N), then: largest excess overall and per size range, the number of entries above the
envelope, and the range of max_resid per L (all families/observables, and per family).
Letter, section "Neutral operators in the Fibonacci chain", subsection "Diagonal and off-diagonal ETH": max|z| exceeds the envelope "by at most 1.3
at L=24--30" and the largest absolute deviation "falls from 0.11--0.16 at L=16 to 0.013--0.015 at L=30" (Table II, max|z| row: <= 1.2, <= 0.5, <= 1.3 for the
three chains). Note, subsection "Diagonal ETH", paragraph "Rare eigenstates": below the envelope up to L=22 and above it by at most 1.3 at L=24--30,
in 7 of the 42 combinations of size, sector and observable, the largest deviation falls to 0.013--0.021 at L=28--30, "within a factor of two of the size
0.3 sqrt(2 ln N) D_b^(-1/2)".
Then, from the banks, a rescan with the algorithm of code/fibonacci/eth_outlier_scan.py (checked against the json), the counts per size, and the ratio of the largest
deviation to 0.3 sqrt(2 ln N) D_b^(-1/2) for three choices of D_b (mean block dimension, block holding the largest deviation, smallest block), see the note,
section "Neutral operators in the Fibonacci chain", subsection "Diagonal ETH".
Usage (repository root): python code/checks/check_fib_outlier_scan.py     (about 10 s, 1.4 GB, archives `git` and `fibonacci_bank`)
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
DATA = FIB.rstrip("/")
d = json.load(open(f"{DATA}/eth_outlier_scan.json"))
rows = []
for key, v in d.items():
    L, fam, obs = key.split("|"); L = int(L[1:])
    env = np.sqrt(2 * np.log(v["N"]))
    assert abs(env - v["gauss_env"]) < 1e-9, key
    rows.append((L, fam, obs, v["N"], v["max_z"], env, v["max_z"] - env, v["max_resid"]))
rows.sort()
print(f"{len(rows)} entries.  columns: L, family, observable, N, max|z|, sqrt(2 ln N), excess, max_resid")
for r in rows:
    print(f"  L={r[0]:<3d} {r[1]:5s} {r[2]:4s} N={r[3]:>8d}  max|z|={r[4]:.3f}  env={r[5]:.3f}  excess={r[6]:+.3f}  max_resid={r[7]:.4f}")
ex = np.array([r[6] for r in rows])
print(f"\nEntries above the envelope (excess > 0): {int((ex>0).sum())} of {len(rows)}")
print(f"Largest excess overall: {ex.max():+.3f} at L={rows[int(ex.argmax())][0]} {rows[int(ex.argmax())][1]} {rows[int(ex.argmax())][2]}")
sel = [r for r in rows if 24 <= r[0] <= 30]
top = sorted(sel, key=lambda r: -r[6])[:3]
print(f"Largest excess over L=24-30 (Letter and note: at most 1.3): {top[0][6]:+.3f}  ({top[0][0]},{top[0][1]},{top[0][2]}), next: " + ", ".join(f"{t[6]:+.3f} (L={t[0]} {t[1]} {t[2]})" for t in top[1:]))
for fam in ("untw", "tw"):
    s = [r for r in sel if r[1] == fam]
    if s:
        t = max(s, key=lambda r: r[6]); print(f"  family {fam}, L=24-30: largest excess {t[6]:+.3f} (L={t[0]} {t[2]}), N={t[3]}")
    for obs in ("eps", "c2", "j"):
        s2 = [r for r in s if r[2] == obs]
        if s2: t = max(s2, key=lambda r: r[6]); print(f"      {obs}: {t[6]:+.3f} (L={t[0]})")
print("\nmax_resid (largest absolute deviation of O_nn from the thermal curve) per L, over all families and observables:")
for L in sorted({r[0] for r in rows}):
    v = [r[7] for r in rows if r[0] == L]
    print(f"  L={L:<3d} min {min(v):.4f}  max {max(v):.4f}  ({len(v)} entries)")
for L in (16, 28, 30):
    for fam in ("untw", "tw"):
        v = [r[7] for r in rows if r[0] == L and r[1] == fam]
        if v: print(f"  L={L} {fam:4s}: {min(v):.4f} - {max(v):.4f}")
v16 = [r[7] for r in rows if r[0] == 16]; v30 = [r[7] for r in rows if r[0] == 30]
print(f"\nLetter: 0.11--0.16 at L=16, here {min(v16):.4f}-{max(v16):.4f}, and 0.013--0.015 at L=30, here {min(v30):.4f}-{max(v30):.4f}")
sel2 = [r[7] for r in rows if 28 <= r[0] <= 30]
print(f"Over L=28-30 together: {min(sel2):.4f}-{max(sel2):.4f} (note: 0.013--0.021)")

# ---------------------------------------------------------------- merged from the scan of the banks: counts, rescan, ratio to 0.3 sqrt(2 ln N) D_b^-1/2
import os, re, time
from eth_fir_load import fir_flat_untw, fir_flat_tw
def scan(d, pat, selfconj):
    rows_by_obs = {}
    for k in d.keys():
        m = re.fullmatch(pat + r"\|E", k)
        if not m: continue
        if k.startswith("s"):
            if int(re.match(r"s\d+m(\d+)", k).group(1)) in selfconj: continue
        lab = k[:-2]; Dblk = len(d[k])
        for obs in ("eps", "c2", "j"):
            key = f"{lab}|{obs}|diag"
            if key not in d: continue
            O = d[key]; n = len(O)
            if n < 60: continue
            w = max(11, n // 40) | 1; pad = w // 2
            mean = np.convolve(O, np.ones(w) / w, mode="same")
            var = np.convolve(O ** 2, np.ones(w) / w, mode="same") - mean ** 2
            sl = slice(pad + n // 10, n - n // 10 - pad)
            z = (O[sl] - mean[sl]) / np.sqrt(np.maximum(var[sl], 1e-300)); r = np.abs(O[sl] - mean[sl])
            rows_by_obs.setdefault(obs, []).append((float(np.max(np.abs(z))), float(np.max(r)), int(len(z)), Dblk, lab))
    return rows_by_obs

def sources(L):
    out = []
    for fam, mac, fir, pat in (("untw", os.path.join(DATA, f"eth_untw_L{L}_lam1.25.npz"), fir_flat_untw, r"k\d+W[+-]"),
                               ("tw", os.path.join(DATA, f"eth_tw_L{L}_lam1.25.npz"), fir_flat_tw, r"s\dm\d+")):
        if os.path.exists(mac): out.append((fam, np.load(mac), pat))
        else:
            d = fir(L)
            if d is not None: out.append((fam, d, pat))
    return out


t0 = time.time()
J = d
Ls = sorted({int(k[1:].split("|")[0]) for k in J})
R = {}
for L in Ls:
    for fam, dd, pat in sources(L):
        for obs, rws in scan(dd, pat, {0, 5 * L // 2}).items():
            N = sum(x[2] for x in rws); zmax = max(x[0] for x in rws); rmax = max(x[1] for x in rws)
            ib = int(np.argmax([x[1] for x in rws]))
            R[f"L{L}|{fam}|{obs}"] = dict(N=N, zmax=zmax, rmax=rmax, Dmean=np.mean([x[3] for x in rws]),
                                          Dmaxres=rws[ib][3], Dmin=min(x[3] for x in rws), nblk=len(rws), lab=rws[ib][4])
print("\nPER SIZE: entries above the envelope, largest excess, range of max_resid")
above = {}; excess_max = {}
for key in J:
    e = J[key]; L = int(key[1:].split("|")[0]); ex = e["max_z"] - e["gauss_env"]
    above.setdefault(L, []).append(ex > 0); excess_max[L] = max(excess_max.get(L, -9), ex)
for L in Ls:
    rr = [J[k]["max_resid"] for k in J if int(k[1:].split("|")[0]) == L]
    print(f"  L={L}: {sum(above[L])}/{len(above[L])} above, largest excess {excess_max[L]:+.3f}, max_resid {min(rr):.4f}-{max(rr):.4f}")
print(f"  above at L>=26: {sum(sum(above[L]) for L in Ls if L >= 26)}, at L=24: {sum(above[24])}, at L<=22: {sum(sum(above[L]) for L in Ls if L <= 22)}, total {sum(sum(v) for v in above.values())} of {len(J)}")
mdN = max(abs(R[k]["N"] - J[k]["N"]) for k in J); mdz = max(abs(R[k]["zmax"] - J[k]["max_z"]) for k in J); mdr = max(abs(R[k]["rmax"] - J[k]["max_resid"]) for k in J)
print(f"\nRESCAN of the banks (same algorithm as code/fibonacci/eth_outlier_scan.py) against the stored json: max |dN| {mdN}, max |d max_z| {mdz:.1e}, max |d max_resid| {mdr:.1e}")
# ---------------- part 2
print("\nPART 2: max_resid / (0.3 sqrt(2 ln N) D_b^-1/2)  (1 means 'of the size of')")
print(f"{'key':>14} {'N':>6} {'D mean':>7} {'D@maxres':>8} {'D min':>6} | {'pred(mean)':>10} {'ratio(mean)':>11} {'ratio(@max)':>11} {'ratio(min)':>10}")
byL = {}
for key in J:
    r = R[key]; e = J[key]; L = int(key[1:].split("|")[0]); env = e["gauss_env"]
    pm = 0.3 * env / np.sqrt(r["Dmean"])
    rm, rx, rn = e["max_resid"] / pm, e["max_resid"] / (0.3 * env / np.sqrt(r["Dmaxres"])), e["max_resid"] / (0.3 * env / np.sqrt(r["Dmin"]))
    print(f"{key:>14} {e['N']:6d} {r['Dmean']:7.1f} {r['Dmaxres']:8d} {r['Dmin']:6d} | {pm:10.5f} {rm:11.2f} {rx:11.2f} {rn:10.2f}")
    byL.setdefault(L, []).append((rm, rx, rn))
print("\nper L (min - max over the 3 observables x 2 families):  ratio with D_b = mean | D_b at the max-residual block | D_b = smallest block")
for L in Ls:
    a = np.array(byL[L])
    print(f"  L={L}: " + " | ".join(f"{a[:, i].min():.2f} - {a[:, i].max():.2f}" for i in range(3)))
mx = max(a[:, 0].max() for a in (np.array(v) for v in byL.values())); Lx = max(byL, key=lambda L: np.array(byL[L])[:, 0].max())
mx2 = max(np.array(v)[:, 1].max() for v in byL.values())
print(f"\nPaper text (note): the largest deviation is within a factor of two of 0.3 sqrt(2 ln N) D_b^(-1/2). Comparison: the largest ratio is {mx:.2f} (L={Lx}) with D_b the mean block dimension, "
      f"and {mx2:.2f} with D_b of the block that holds the largest deviation.")
