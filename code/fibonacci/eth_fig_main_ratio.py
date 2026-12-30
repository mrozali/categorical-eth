#!/usr/bin/env python
"""eth_fig_main_ratio.py -- ratios of the spectral functions of the channels of one charge, flat in omega (Fig. 2 of the Letter, fig:ratio).
  python eth_fig_main_ratio.py   OUT_DIR/eth_fig_ratio.{pdf,png}  (from DATA_DIR/fibonacci/eth_we_demo_L18.npz, eth_string_figdata_L24_r6.npz, eth_twstr_figdata_L24.npz)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 6.3, "lines.linewidth": 1.0, "axes.linewidth": 0.7})
_D = lambda f: os.path.join(DATA_DIR, "fibonacci", f)
WLO, WHI = 5e-3, 2e-1
LDEMO = 18
d = dict(np.load(_D(f"eth_we_demo_L{LDEMO}.npz")))
us24 = dict(np.load(_D("eth_string_figdata_L24_r6.npz")))
tw24 = dict(np.load(_D("eth_twstr_figdata_L24.npz")))

def il(xq, x, y):
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return np.exp(np.interp(np.log(xq), np.log(x[m]), np.log(y[m])))

def band(dn, kn, dd, kd, npts=32):
    g = np.exp(np.linspace(np.log(WLO), np.log(WHI), npts))
    r = il(g, dn[f"cen_{kn}"], dn[f"prof_{kn}"]) / il(g, dd[f"cen_{kd}"], dd[f"prof_{kd}"])
    return g, r, float(np.mean(r)), float(np.std(r) / np.mean(r))

phi = (1 + 5 ** 0.5) / 2
BL = "#1f4e79"
fig, ax = plt.subplots(figsize=(3.4, 1.75))
curves = [
    (us24, "pm", tw24, "o1", BL, "x", 3, r"$W_+\!\to\!W_-\,/\,W_2\!\to\!W_3$ ($L=24$)"),
    (d, "t1", d, "tb", "#7030a0", "^", 2.5, r"$W_3\!\to\!W_1\,/\,W_2\!\to\!W_1$ ($L=18$)"),
    (d, "n2", d, "n3", "#2e7d32", "D", 2.5, r"$W_2\!\to\!W_2\,/\,W_3\!\to\!W_3$ ($L=18$)"),
]
for dn, kn, dd, kd, col, mk, ms, lab in curves:
    g, r, C, sp = band(dn, kn, dd, kd)
    print(kn, kd, f"mean {C:.4f} spread {sp:.2%}")
    ax.semilogx(g, r, mk, ms=ms, color=col, label=lab)
ax.axhline(phi, ls=":", color=BL, lw=0.9)
ax.axhline(1.0, ls=":", color="0.5", lw=0.9)
ax.text(0.995, phi + 0.02, r"$\varphi$", color=BL, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"$\mathcal{I}_{ab}\,/\,\mathcal{I}_{a'b'}$")
ax.set_ylim(0.6, 2.0)
ax.set_xlim(WLO * 0.8, WHI * 1.3)
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), ncol=1, frameon=False,
          handletextpad=0.3, labelspacing=0.25, borderpad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT_DIR, "eth_fig_ratio.pdf"))
fig.savefig(os.path.join(OUT_DIR, "eth_fig_ratio.png"), dpi=300)
