"""
Figure for the wrapping-law paragraph (Diagonal ETH subsection):
sector splitting Delta of the dome of the two CSB-completion dial
families vs the complementary arc L - l, log scale, L = 16 and 18
overlaid (the two-size collapse), the endpoint 1/phi^3 marked, statistical
floor band.  The phi^{-(L-l)} guide line was removed on 2026-09-15 (author's
decision: the paper claims exponential decay without extracting an exponent).
Run: python eth_fig_wrapping.py  (~1 s)
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402

import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eth_figstyle
eth_figstyle.apply(figwidth=5.4, frac=0.64)   # figsize width 5.4", shown at 0.64\textwidth

# --- path shim (reorg): resolve data/figures relative to this file ---
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.join(_HERE, "..", "..", "common", "code")]
_D  = lambda f: _os.path.join(DATA_DIR, "fibonacci", f)
_F  = lambda f: _os.path.join(OUT_DIR, f)
# ---------------------------------------------------------------------

plt.rcParams.update({
    "axes.linewidth": 1.0, "savefig.bbox": "tight",
})
phi = (1 + np.sqrt(5)) / 2

fig, ax = plt.subplots(figsize=(5.4, 3.5))
style = {(16, "interval"): ("o", "#2c6fbb", "full"),
         (18, "interval"): ("s", "#c0392b", "full"),
         (16, "braid"): ("o", "#2c6fbb", "none"),
         (18, "braid"): ("s", "#c0392b", "none")}
floor_vals = []
for L in (16, 18):
    R = json.load(open(_D(f"csb_dials_L{L}.json")))
    for fam in ("interval", "braid"):
        xs = np.array(sorted(int(l) for l in R[fam]))
        ys = np.array([R[fam][str(l)][0] for l in xs])
        arc = L - xs
        mk, cl, fill = style[(L, fam)]
        ax.plot(arc, ys, mk, ms=5.5, color=cl,
                mfc=(cl if fill == "full" else "white"), mew=1.1,
                label=f"{'interval charge' if fam == 'interval' else 'transported pair'}, $L={L}$")
        if fam == "braid":
            floor_vals.extend(ys)
        else:
            floor_vals.extend(ys[arc > 8])

ax.plot([1], [1 / phi**3], "*", ms=14, mec="k", mew=0.7, color="#f1c40f",
        zorder=5, label=r"$1/\varphi^{3}$")
fl = np.mean(floor_vals)
ax.axhspan(0.5 * fl, 2 * fl, color="0.85", alpha=0.5, zorder=0)
ax.set_yscale("log")
ax.set_xlabel(r"complementary arc $L-\ell$")
ax.set_ylabel(r"ETH-curve splitting $\Delta_\ell$")
ax.set_xlim(0.3, 16.3)
ax.legend(frameon=False, loc="upper right", ncol=1)
fig.savefig(_F("eth_fig_wrapping.pdf"))
fig.savefig(_F("eth_fig_wrapping.png"), dpi=160)
print("-> eth_fig_wrapping.pdf/.png   (no guide line)")
