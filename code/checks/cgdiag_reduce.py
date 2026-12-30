#!/usr/bin/env python3
"""cgdiag_reduce.py L r in_dir out.npz
Reduce eth_string_L{L}_r{r}_k*.npz (bare r-string, windowed om/o2 per channel pm/mm/pp,
per-k rho) to omega-binned channel strengths I_ab = rho_ab * mean|O|^2 (rho applied per k,
as in eth_diag_cgratio.py / eth_dressing_independence.py), and the combination
R = (I_mm - I_pp)/I_pm.  Two binnings: A = geomspace(3e-3,0.4,7) (dressing_independence,
plateau = mean of bins 2..5), B = geomspace(3e-3,1,9) (cgratio).  Per-k sums are stored so
jackknife-over-k errors can be formed.  numpy only.  Only ONE dressing (bare string) is
available from the archived blocks."""
import sys, glob, os, numpy as np
L, r, in_dir, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
files = sorted(glob.glob(os.path.join(in_dir, f"eth_string_L{L}_r{r}_k*.npz")),
               key=lambda f: int(f.rsplit("_k", 1)[1][:-4]))
BINS = {"A": np.geomspace(3e-3, 0.4, 7), "B": np.geomspace(3e-3, 1.0, 9)}
CH = ("pp", "mm", "pm")
res = {"L": L, "r": r, "nk": 0}
ks = []; S = {(b, c): [] for b in BINS for c in CH}; N = {(b, c): [] for b in BINS for c in CH}
for fn in files:
    d = np.load(fn)
    if "empty" in d.files: continue
    ks.append(int(d["k"]))
    for c in CH:
        om = d[f"om_{c}"]; o2 = d[f"o2_{c}"]; rho = float(d[f"rho_{c}"])
        for b, e in BINS.items():
            w = np.digitize(om, e) - 1
            ok = (w >= 0) & (w < len(e) - 1)
            S[(b, c)].append(rho * np.bincount(w[ok], weights=o2[ok], minlength=len(e) - 1))
            N[(b, c)].append(np.bincount(w[ok], minlength=len(e) - 1).astype(float))
    print(f"k={ks[-1]} done", flush=True)
res["ks"] = np.array(ks); res["nk"] = len(ks)
def comb(S_, N_, sel):
    s = {c: S_[c][sel].sum(0) / np.maximum(N_[c][sel].sum(0), 1) for c in CH}
    return s, (s["mm"] - s["pp"]) / s["pm"]
for b, e in BINS.items():
    Sa = {c: np.array(S[(b, c)]) for c in CH}; Na = {c: np.array(N[(b, c)]) for c in CH}
    allk = np.ones(len(ks), bool)
    s, R = comb(Sa, Na, allk)
    pl = np.nanmean(R[2:])
    jk = []
    for i in range(len(ks)):
        sel = np.ones(len(ks), bool); sel[i] = False
        jk.append(np.nanmean(comb(Sa, Na, sel)[1][2:]))
    jk = np.array(jk); n = len(jk)
    err_jk = np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))
    res[f"{b}_edges"] = e; res[f"{b}_cen"] = np.sqrt(e[:-1] * e[1:])
    for c in CH:
        res[f"{b}_I_{c}"] = s[c]; res[f"{b}_N_{c}"] = Na[c].sum(0)
        res[f"{b}_Sk_{c}"] = Sa[c]; res[f"{b}_Nk_{c}"] = Na[c]
    res[f"{b}_R"] = R; res[f"{b}_plateau"] = pl
    res[f"{b}_plateau_err_jackknife_k"] = err_jk
    res[f"{b}_plateau_std_bins"] = np.nanstd(R[2:])
    print(f"binning {b}: cen={np.round(res[f'{b}_cen'],4)}")
    for c in CH: print(f"  I_{c} =", np.array2string(s[c], precision=4))
    print("  R =", np.array2string(R, precision=4), f"\n  plateau(bins2:)={pl:.4f} jackknife_k err={err_jk:.4f} std_bins={res[f'{b}_plateau_std_bins']:.4f}")
np.savez_compressed(out, **res)
