#!/usr/bin/env python3
"""cgdiag_gamma.py L r in_dir out.npz
Gamma = mean(o2)/mean(sqrt(o2))^2 per channel (pm, mm, pp) in the original window of
eth_charged_string.small_omega / eth_string_lowmem.pool_results: om < c*span/nspac,
c=6, nspac=int(mean_k nb_m)//2, span=mean_k span_m/2 (i.e. 6 x mean minus-sector spacing,
same cut for all channels), POOLED over k (no per-block standardisation).  Also per-k Gamma
(same cut) and delete-one-k jackknife error of the pooled Gamma, from per-k sums."""
import sys, glob, os, numpy as np
L, r, in_dir, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
files = sorted(glob.glob(os.path.join(in_dir, f"eth_string_L{L}_r{r}_k*.npz")),
               key=lambda f: int(f.rsplit("_k", 1)[1][:-4]))
files = [f for f in files if "empty" not in np.load(f).files]
nb = np.mean([int(np.load(f)["nb_m"]) for f in files]); sp = np.mean([float(np.load(f)["span_m"]) for f in files])
cut = 6.0 * (sp / 2) / max(int(nb) // 2, 1)
print(f"L={L} files={len(files)} cut={cut:.5g}")
CH = ("pp", "mm", "pm"); S = {c: [] for c in CH}  # per k: (n, sum o2, sum |M|)
for f in files:
    d = np.load(f)
    for c in CH:
        om = d[f"om_{c}"]; sel = om < cut; o2 = d[f"o2_{c}"][sel]
        S[c].append((o2.size, o2.sum(), np.sqrt(o2).sum()))
res = {"L": L, "r": r, "cut": cut, "nk": len(files)}
g = lambda a: (a[:, 1].sum() / a[:, 0].sum()) / (a[:, 2].sum() / a[:, 0].sum()) ** 2
for c in CH:
    a = np.array(S[c]); G = g(a); n = len(a)
    jk = np.array([g(np.delete(a, i, 0)) for i in range(n)])
    err = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
    perk = a[:, 1] * a[:, 0] / a[:, 2] ** 2
    res[f"gamma_{c}"] = G; res[f"gamma_{c}_jkerr"] = err; res[f"gamma_{c}_perk"] = perk
    res[f"npairs_{c}"] = int(a[:, 0].sum()); res[f"perk_stats_{c}"] = a
    print(f"  {c}: Gamma={G:.4f} +- {err:.4f} (jackknife over k)  npairs={int(a[:,0].sum())}  per-k Gamma range {perk.min():.3f}-{perk.max():.3f}")
np.savez_compressed(out, **res)
