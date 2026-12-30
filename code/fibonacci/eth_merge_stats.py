"""
Merge per-block npz from fib_eth_lowmem (job-array output) and report the
sector-resolved ETH / level-statistics summary.

Per W-sector (pooled over momentum k):
  * <r>  adjacent-gap ratio (computed WITHIN each (k, sector) spectrum, then
         pooled) -- GOE .5307, GUE .5996, Poisson .3863.
  * Gamma = <|O|^2>/<|O|>^2 for each observable -- pi/2 (GOE-class) / 4/pi (GUE).
  * Sigma^2_d / Sigma^2_od diagonal-vs-offdiagonal variance ratio (2 GOE / 1 GUE).
  * sector dimension ratio dim(W-)/dim(W+) -> phi^2 (LOST counting).

Usage:  python eth_merge_stats.py L lam [glob_dir]
"""
import sys
import glob
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_lib import sigma2_diag, small_omega_stats     # paper's battery

phi = (1 + np.sqrt(5)) / 2


def r_from_spectrum(E, drop=0.05):
    E = np.sort(np.real(E))
    n = len(E)
    if n < 6:
        return np.array([])
    E = E[int(drop * n):int((1 - drop) * n)]
    s = np.diff(E)
    if len(s) < 2:
        return np.array([])
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r[np.isfinite(r)]


def block_eth(E, diag, om, o2, wfrac=0.5):
    """Per-(k,sector) ETH numbers via the paper's eth_lib battery:
    detrended diagonal variance, small-omega off-diagonal variance + Gamma."""
    n = len(E)
    lo, hi = int((1 - wfrac) / 2 * n), int((1 + wfrac) / 2 * n)
    s2d = sigma2_diag(E, diag, lo, hi)
    span = float(E[hi - 1] - E[lo]) if hi - 1 > lo else 0.0
    s2od, gam, cnt = small_omega_stats(om, o2, hi - lo, span)
    return s2d, s2od, gam, cnt


def main(L, lam, d="."):
    files = sorted(glob.glob(os.path.join(d, f"eth_lowmem_L{L}_lam{lam}_k*.npz")))
    if not files:
        # maybe a single combined file
        files = sorted(glob.glob(os.path.join(d, f"eth_lowmem_L{L}_lam{lam}.npz")))
    if not files:
        print(f"no npz for L={L} lam={lam} in {d}")
        return
    store = {}
    for f in files:
        with np.load(f) as z:
            for key in z.files:
                store[key] = z[key]
    obs_names = sorted({k.split("|")[1] for k in store if k.count("|") == 2})
    print(f"L={L} lam={lam}: {len(files)} file(s), "
          f"{len({k.split('|')[0] for k in store})} (k,sector) blocks, "
          f"obs={obs_names}")
    # block ids per sector, e.g. "k3W-"
    blocks = sorted({k.split("|")[0] for k in store})
    for lab in ("W+", "W-"):
        bids = [b for b in blocks if lab in b]
        rs, dim = [], 0
        # per observable, pooled small-omega Gamma and Sigma^2 lists over blocks
        s2d = {o: [] for o in obs_names}
        s2od = {o: [] for o in obs_names}
        gsw = {o: [] for o in obs_names}
        for b in bids:
            E = store.get(f"{b}|E")
            if E is None:
                continue
            dim += E.size
            rs.append(r_from_spectrum(E))
            for o in obs_names:
                diag = store.get(f"{b}|{o}|diag")
                om = store.get(f"{b}|{o}|om")
                o2 = store.get(f"{b}|{o}|o2")
                if diag is None or om is None or o2 is None:
                    continue
                a, bb, g, cnt = block_eth(E, diag, om, o2)
                if np.isfinite(a):
                    s2d[o].append(a)
                if np.isfinite(bb):
                    s2od[o].append(bb)
                if np.isfinite(g):
                    gsw[o].append(g)
        rpool = np.concatenate(rs) if rs else np.array([])
        rmean = rpool.mean() if rpool.size else np.nan
        print(f"  {lab}: dim={dim:>8}  <r>={rmean:.4f}  (n_r={rpool.size})")
        for o in obs_names:
            G = np.mean(gsw[o]) if gsw[o] else np.nan
            rat = (np.mean(s2d[o]) / np.mean(s2od[o])
                   if s2d[o] and s2od[o] else np.nan)
            print(f"      {o:>4}: Gamma_sw={G:.4f} (pi/2={np.pi/2:.4f}/"
                  f"4pi={4/np.pi:.4f})  Sig2d/Sig2od={rat:.3f} (GOE 2/GUE 1)")
    dp = sum(store[k].size for k in store if k.endswith("|E") and "W+" in k)
    dm = sum(store[k].size for k in store if k.endswith("|E") and "W-" in k)
    if dp:
        print(f"  DOS ratio  dim(W-)/dim(W+) = {dm/dp:.4f}  (phi^2={phi**2:.4f})")


if __name__ == "__main__":
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 22
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 1.25
    d = sys.argv[3] if len(sys.argv) > 3 else "."
    main(L, lam, d)
