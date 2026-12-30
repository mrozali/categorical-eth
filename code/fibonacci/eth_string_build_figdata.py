"""
Aggregator (matched-L cross-Hilbert figdata) that pools the
eth_string_L{L}_r{r}_k*.npz block files (written by eth_string_lowmem.py's
`block` mode) into a figdata npz in the SAME format as
eth_string_figdata_L28_r6.npz (cen_pm/prof_pm/cen_mm/prof_mm/cen_pp/prof_pp
+ a cross-channel (pm) histogram), using the identical binning recipe as
eth_charged_string.py's main() figure-panel loop:

  - pos = om > 1e-12
  - edges = np.geomspace(om[pos].min(), om.max()*1.001, 30)  (29 bins)
  - keep bins with >= 30 pairs; cen = sqrt(edge_lo*edge_hi),
    prof = rho_bar * mean(o2 in bin)
  - rho_bar = mean of the per-k rho[chn] values (matches pool_results)
  - histogram: cut = 5th-percentile of om for the pm channel, x = sqrt(o2)
    renormalized to unit rms, np.histogram(x, bins=50, density=True)

Usage: python eth_string_build_figdata_tmp.py L r
Writes eth_string_figdata_L{L}_r{r}_MATCHED.npz in the CWD.
"""
import glob
import os
import sys
import numpy as np

CHANNELS = ("pm", "mm", "pp")


def build(L, r, in_dir="."):
    files = sorted(glob.glob(os.path.join(in_dir, f"eth_string_L{L}_r{r}_k*.npz")))
    per_chn_om = {c: [] for c in CHANNELS}
    per_chn_o2 = {c: [] for c in CHANNELS}
    per_chn_rho = {c: [] for c in CHANNELS}
    nblocks = 0
    for fn in files:
        d = np.load(fn)
        if "empty" in d.files:
            continue
        nblocks += 1
        for c in CHANNELS:
            if f"om_{c}" in d.files:
                per_chn_om[c].append(d[f"om_{c}"])
                per_chn_o2[c].append(d[f"o2_{c}"])
            if f"rho_{c}" in d.files:
                per_chn_rho[c].append(float(d[f"rho_{c}"]))

    out = {"L": L, "r": r, "nblocks": nblocks}
    for c in CHANNELS:
        if not per_chn_om[c]:
            continue
        om = np.concatenate(per_chn_om[c])
        o2 = np.concatenate(per_chn_o2[c])
        rho_bar = float(np.mean(per_chn_rho[c]))
        pos = om > 1e-12
        omp, o2p = om[pos], o2[pos]
        edges = np.geomspace(omp.min(), om.max() * 1.001, 30)
        which = np.digitize(omp, edges) - 1
        cen, prof = [], []
        for bb in range(29):
            sm = which == bb
            if sm.sum() < 30:
                continue
            cen.append(np.sqrt(edges[bb] * edges[bb + 1]))
            prof.append(rho_bar * np.mean(o2p[sm]))
        out[f"cen_{c}"] = np.array(cen)
        out[f"prof_{c}"] = np.array(prof)
        out[f"rho_{c}"] = rho_bar
        out[f"npairs_{c}"] = int(om.size)

    # cross-channel (pm) histogram, mirroring eth_charged_string.py panel (a)
    if per_chn_om["pm"]:
        om = np.concatenate(per_chn_om["pm"])
        o2 = np.concatenate(per_chn_o2["pm"])
        cut = np.quantile(om, 0.05)
        x = np.sqrt(o2[om < cut])
        x = x / np.sqrt(np.mean(x ** 2))
        hd, he = np.histogram(x, bins=50, density=True)
        out["hist_dens"] = hd
        out["hist_edges"] = he
        out["hist_n"] = int(x.size)

    return out


if __name__ == "__main__":
    L = int(sys.argv[1])
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    out = build(L, r)
    fn = f"eth_string_figdata_L{L}_r{r}_MATCHED.npz"
    np.savez_compressed(fn, **out)
    print(f"wrote {fn}  nblocks={out['nblocks']}")
    for c in CHANNELS:
        if f"cen_{c}" in out:
            print(f"  {c}: nbins={len(out[f'cen_{c}'])}  rho={out[f'rho_{c}']:.4g}  "
                  f"npairs={out[f'npairs_{c}']}")
