#!/usr/bin/env python3
"""figdata_twstr.py L [in_dir]

Pool the twisted-string blocks eth_twstr_L{L}_m{m}_s{s}.npz into a TINY npz of
per-channel spectral profiles for the sector-changing WE-collapse figure.
numpy only, two streaming passes (peak memory ~ one block).

Source sector = m mod 5:  0 -> W1,  2 -> W2,  3 -> W3   (spins 0,2,3 mod 5).
Spin-shift s sends the sector to spin (src+s) mod 5, so each (src%5, s) is a
definite sector-changing (or, for s=0, within-sector) channel.  Both directions
of a sector pair are pooled together (hermitian |O|^2, larger statistics).

Channels:
  o1 = W2<->W3 chiral      (2,1) & (3,4)
  o2 = W1<->W2             (0,2) & (2,3)
  o3 = W1<->W3             (0,3) & (3,2)
  n1 = W1->W1 neutral      (0,0)
  n2 = W2->W2 neutral      (2,0)
  n3 = W3->W3 neutral      (3,0)

prof_{c}(omega) = <rho>_c * <|O|^2>(omega) = e^{Sbar} <|O|^2> = f_c^2(omega),
the intensive spectral function of eq.(ethcharged).  Proportionality of the
charged and neutral prof's across omega is the numerical Wigner-Eckart content.
"""
import sys, glob, os
import numpy as np

L = int(sys.argv[1])
in_dir = sys.argv[2] if len(sys.argv) > 2 else "."

CH = {
    "o1": [(2, 1), (3, 4)],   # chiral W2<->W3
    "o2": [(0, 2), (2, 3)],   # W1<->W2
    "o3": [(0, 3), (3, 2)],   # W1<->W3
    "n1": [(0, 0)],           # W1->W1
    "n2": [(2, 0)],           # W2->W2
    "n3": [(3, 0)],           # W3->W3
}
HIST = {"o1", "n2"}           # channels to also build a moduli half-normal panel for
NB = 29


def files_for(specs):
    fs = []
    for (mod, s) in specs:
        for fn in glob.glob(os.path.join(in_dir, f"eth_twstr_L{L}_m*_s{s}.npz")):
            base = os.path.basename(fn)
            mm = int(base.split("_m")[1].split("_s")[0])
            if mm % 5 == mod:
                fs.append(fn)
    return sorted(set(fs))


out = {"L": L}
for name, specs in CH.items():
    files = files_for(specs)
    if not files:
        print(f"  {name}: no files"); continue

    # ---- pass 1: global omega range (omega>0), mean rho, subsample for hist ----
    gmin, gmax = np.inf, -np.inf
    rsum = 0.0; rn = 0
    rng = np.random.default_rng(0)
    sub_om, sub_x = [], []
    for fn in files:
        d = np.load(fn)
        om = d["om"]
        pos = om > 1e-12
        if pos.any():
            gmin = min(gmin, float(om[pos].min()))
            gmax = max(gmax, float(om.max()))
        rsum += float(d["rho"]); rn += 1
        if name in HIST:
            o2 = d["o2"]
            take = min(om.size, 300_000)
            idx = rng.choice(om.size, take, replace=False)
            sub_om.append(om[idx]); sub_x.append(np.sqrt(o2[idx]))
    rho = rsum / rn
    edges = np.geomspace(max(gmin, 1e-9), gmax * 1.001, NB + 1)

    # ---- pass 2: omega-binned sum(o2), count (vectorized bincount) ----
    bsum = np.zeros(NB); bcnt = np.zeros(NB, dtype=np.int64)
    for fn in files:
        d = np.load(fn); om = d["om"]; o2 = d["o2"]
        pos = om > 1e-12
        w = np.digitize(om[pos], edges) - 1
        ok = (w >= 0) & (w < NB)
        bsum += np.bincount(w[ok], weights=o2[pos][ok], minlength=NB)[:NB]
        bcnt += np.bincount(w[ok], minlength=NB)[:NB]
    cen = np.sqrt(edges[:-1] * edges[1:])
    prof = np.where(bcnt >= 30, rho * bsum / np.maximum(bcnt, 1), np.nan)
    out[f"cen_{name}"] = cen
    out[f"prof_{name}"] = prof
    out[f"rho_{name}"] = rho
    out[f"nfiles_{name}"] = len(files)
    out[f"npairs_{name}"] = int(bcnt.sum())

    if name in HIST and sub_om:
        so = np.concatenate(sub_om); sx = np.concatenate(sub_x)
        cut = np.quantile(so, 0.05)
        x = sx[so < cut]; x = x / np.sqrt(np.mean(x ** 2))
        hd, he = np.histogram(x, bins=50, density=True)
        out[f"hist_dens_{name}"] = hd
        out[f"hist_edges_{name}"] = he
        out[f"hist_n_{name}"] = int(x.size)
    print(f"  {name}: nfiles={len(files)}, rho={rho:.4g}, npairs={int(bcnt.sum())}")

fnout = f"eth_twstr_figdata_L{L}.npz"
np.savez_compressed(fnout, **out)
print("wrote", fnout, "keys:", len(out))
