#!/usr/bin/env python3
"""figdata_string.py L r [in_dir]

Pool the frugal-pipeline blocks eth_string_L{L}_r{r}_k*.npz into a TINY npz for
Fig 13's two panels at large L, WITHOUT holding all pairs in memory:
  panel (a): charged (pm) low-omega |O|/rms histogram  -> hist_dens, hist_edges
  panel (b): omega-binned e^{S} <|O|^2>(omega) per channel -> cen_{c}, prof_{c}
Two streaming passes over the blocks (peak memory ~ one block).  numpy only.
"""
import sys, glob, os
import numpy as np

CHANNELS = ("pm", "mm", "pp")
NB = 29
L, r = int(sys.argv[1]), int(sys.argv[2])
in_dir = sys.argv[3] if len(sys.argv) > 3 else "."
files = sorted(glob.glob(os.path.join(in_dir, f"eth_string_L{L}_r{r}_k*.npz")))
assert files, f"no eth_string_L{L}_r{r}_k*.npz in {in_dir}"

# ---- pass 1: global omega range + mean rho per channel; subsample pm moduli ----
gmin = {c: np.inf for c in CHANNELS}
gmax = {c: -np.inf for c in CHANNELS}
rsum = {c: 0.0 for c in CHANNELS}
rn = {c: 0 for c in CHANNELS}
rng = np.random.default_rng(0)
sub_om, sub_x = [], []
for fn in files:
    d = np.load(fn)
    if "empty" in d.files:
        continue
    for c in CHANNELS:
        if f"om_{c}" not in d.files:
            continue
        om = d[f"om_{c}"]
        pos = om > 1e-12
        if pos.any():
            gmin[c] = min(gmin[c], float(om[pos].min()))
            gmax[c] = max(gmax[c], float(om.max()))
        rsum[c] += float(d[f"rho_{c}"]); rn[c] += 1
    if "om_pm" in d.files:                       # subsample for the histogram
        om, o2 = d["om_pm"], d["o2_pm"]
        take = min(om.size, 400_000)
        idx = rng.choice(om.size, take, replace=False)
        sub_om.append(om[idx]); sub_x.append(np.sqrt(o2[idx]))
rho = {c: (rsum[c] / rn[c] if rn[c] else 0.0) for c in CHANNELS}
sub_om = np.concatenate(sub_om); sub_x = np.concatenate(sub_x)

# ---- panel (a): pm low-omega (< 5th pct) moduli / rms histogram ----
cut = np.quantile(sub_om, 0.05)
x = sub_x[sub_om < cut]
x = x / np.sqrt(np.mean(x ** 2))
hist_dens, hist_edges = np.histogram(x, bins=50, density=True)

# ---- pass 2: omega-binned sum(o2), count per channel (vectorized bincount) ----
edges = {c: np.geomspace(gmin[c], gmax[c] * 1.001, NB + 1) for c in CHANNELS}
bsum = {c: np.zeros(NB) for c in CHANNELS}
bcnt = {c: np.zeros(NB, dtype=np.int64) for c in CHANNELS}
for fn in files:
    d = np.load(fn)
    if "empty" in d.files:
        continue
    for c in CHANNELS:
        if f"om_{c}" not in d.files:
            continue
        om, o2 = d[f"om_{c}"], d[f"o2_{c}"]
        pos = om > 1e-12
        w = np.digitize(om[pos], edges[c]) - 1
        ok = (w >= 0) & (w < NB)
        bsum[c] += np.bincount(w[ok], weights=o2[pos][ok], minlength=NB)[:NB]
        bcnt[c] += np.bincount(w[ok], minlength=NB)[:NB]

out = {"L": L, "r": r, "nblocks": len(files),
       "hist_dens": hist_dens, "hist_edges": hist_edges, "hist_n": int(x.size)}
for c in CHANNELS:
    cen = np.sqrt(edges[c][:-1] * edges[c][1:])
    prof = np.where(bcnt[c] >= 30, rho[c] * bsum[c] / np.maximum(bcnt[c], 1), np.nan)
    out[f"cen_{c}"] = cen
    out[f"prof_{c}"] = prof
fnout = f"eth_string_figdata_L{L}_r{r}.npz"
np.savez_compressed(fnout, **out)
print(f"wrote {fnout}: nblocks={len(files)}, hist_n={out['hist_n']}, rho_pm={rho['pm']:.3e}")
