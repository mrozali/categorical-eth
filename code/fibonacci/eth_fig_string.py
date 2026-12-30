#!/usr/bin/env python3
"""eth_fig_string.py -- the figure of the open tau-string, L=28 ONLY.

Replots the untwisted charged-string figure from the pooled production-size data
eth_string_figdata_L28_r6.npz (built by the memory-frugal pipeline; see
eth_charged_string.py / eth_string_lowmem.py). The small-L (16,18) curves were
dropped: at L=18 the histogram is undersampled and the spectral profile is noisy,
so we present only the clean L=28 production result.

 (a) cross-sector (W_+ <-> W_-) moduli histogram vs the half-normal (GOE) and
     Rayleigh (GUE) laws; Gamma = <|O|^2>/<|O|>^2 computed from the histogram.
 (b) entropy-weighted spectral functions e^{Sbar}<|O|^2>(omega) for the charged
     (+-) and the two neutral (--,++) channels.

Internal (uncited) figure script; writes into ../figures/. No ED, reads one npz.
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eth_figstyle
eth_figstyle.apply(figwidth=12.5, frac=1.0)   # figsize width 12.5", shown at \textwidth

# ----- unrelated rcParams only (title/label/font style is the canonical
#       block via eth_figstyle.apply() above) -----
plt.rcParams.update({
    "lines.linewidth": 1.9, "axes.linewidth": 1.0, "savefig.bbox": "tight",
})

_HERE = os.path.dirname(os.path.abspath(__file__))
_F = lambda f: os.path.join(OUT_DIR, f)

fd = np.load(os.path.join(DATA_DIR, "fibonacci", "eth_string_figdata_L28_r6.npz"))
L, ell = int(fd["L"]), int(fd["r"])

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

# ---------- panel (a): cross-sector moduli are real-Gaussian ----------
ax = axes[0]
he, hd = fd["hist_edges"], fd["hist_dens"]
hc = 0.5 * (he[:-1] + he[1:])
dx = np.diff(he)
# Gamma = <x^2>/<x>^2 from the plotted histogram (self-consistent)
m1 = np.sum(hd * hc * dx)
m2 = np.sum(hd * hc ** 2 * dx)
Gam = m2 / m1 ** 2
ax.bar(hc, hd, width=dx, align="center", color="crimson", alpha=0.55,
       edgecolor="none", label=fr"charged $(+\,{{-}})$, $L={L}$")
xg = np.linspace(0, he[-1], 400)
ax.plot(xg, np.sqrt(2 / np.pi) * np.exp(-xg ** 2 / 2), 'k--',
        label=r"half-normal (GOE), $\Gamma=\pi/2$")
ax.plot(xg, 2 * xg * np.exp(-xg ** 2), 'k:',
        label=r"Rayleigh (GUE), $\Gamma=4/\pi$")
ax.set_xlabel(r"$|O_{mn}|/{\rm rms}$")
ax.set_ylabel("pdf")
# the half-normal/Rayleigh/histogram fill the plot out to ~3x rms; extend
# the x-range so the legend and the Gamma annotation sit in a clean strip
# to the right of the decayed tail instead of on top of the bars
ax.set_xlim(0, he[-1] * 1.55)
ax.set_title("cross-sector moduli")
ax.legend(loc="center right", frameon=True, framealpha=1.0,
          facecolor="white", edgecolor="0.8",
          handletextpad=0.4, labelspacing=0.3, borderpad=0.35)
ax.text(0.985, 0.30, r"$\Gamma_{+-}\simeq\pi/2$" + "\n" + "(real-Gaussian)",
        transform=ax.transAxes, fontsize=12, fontweight="bold",
        va="top", ha="right")

# ---------- panel (b): charged vs neutral spectral functions ----------
ax = axes[1]
for chn, col, lab in (("pm", "crimson", r"charged $(+\,{-})$"),
                      ("mm", "steelblue", r"neutral $({-}\,{-})$"),
                      ("pp", "mediumpurple", r"neutral $({+}\,{+})$")):
    c, p = fd[f"cen_{chn}"], fd[f"prof_{chn}"]
    ok = np.isfinite(p)
    ax.loglog(c[ok], p[ok], '-', color=col, label=lab)
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"$e^{\bar S}\,\overline{|O_{mn}|^2}$")
ax.set_title(r"charged vs neutral $|f|^2$")
# the charged (crimson) curve's flat plateau sits right where the legend
# used to go; headroom above the neutral (--) peak gives a clean top strip
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi * 4)
ax.legend(loc="upper right", frameon=True, framealpha=1.0,
          facecolor="white", edgecolor="0.8",
          handletextpad=0.4, labelspacing=0.3, borderpad=0.35)

plt.tight_layout()
for i, ax in enumerate(axes.ravel()):
    ax.text(0.02, 0.98, f"({chr(97 + i)})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top")
plt.savefig(_F("eth_fig_string.pdf"))
plt.savefig(_F("eth_fig_string.png"), dpi=150)
print(f"wrote eth_fig_string.pdf/png  (L={L} only, ell={ell})")
print(f"  histogram Gamma_+- = {Gam:.4f}  (pi/2 = {np.pi/2:.4f})")
