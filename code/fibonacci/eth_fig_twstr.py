#!/usr/bin/env python3
"""eth_fig_twstr.py  -- Fig: twisted sector-changing Wigner-Eckart proportionality.

Reads the pooled twisted figdata eth_twstr_figdata_L{22,24,26}.npz (produced on
fir by figdata_twstr.py) and makes a 1x2 figure:

 (a) the intensive spectral functions e^{Sbar}<|O|^2>(omega) = f^2(omega) for the
     twisted channels -- neutral W_i->W_i (solid) and charged W_a->W_b (dashed) --
     showing the charged curves run PARALLEL below the neutral ones.
 (b) the charged/neutral ratio f^2_charged/f^2_neutral vs omega: flat in omega,
     i.e. SECTOR BLINDNESS extended to the charged sector-changing operators (NOT
     the Wigner-Eckart theorem, which is the exact element-by-element doublet
     identity between the components of one anyon), at constants 0.27 (chiral) and 0.32
     (W1<->W2,3), size-stable across L=24,26.

Internal (uncited) figure script; writes into ../figures/.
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
eth_figstyle.apply(figwidth=11.6, frac=1.0)   # figsize width 11.6", shown at \textwidth

# ----- unrelated rcParams only (title/label/font style is the canonical
#       block via eth_figstyle.apply() above) -----
plt.rcParams.update({
    "lines.linewidth": 1.6, "axes.linewidth": 1.0,
})

_HERE = os.path.dirname(os.path.abspath(__file__))
_F = lambda f: os.path.join(OUT_DIR, f)
phi = (1 + 5 ** 0.5) / 2


def load(L):
    fn = os.path.join(DATA_DIR, "fibonacci", f"eth_twstr_figdata_L{L}.npz")
    d = np.load(fn)
    return {k: d[k] for k in d.files}


def interp_log(xq, x, y):
    return np.interp(np.log(xq), np.log(x), y)


d24 = load(24)
d26 = load(26)

# sanity: n2 and n3 must coincide (W2,W3 conjugate chiral pair)
r = interp_log(d24["cen_n2"], d24["cen_n3"], d24["prof_n3"]) / d24["prof_n2"]
print(f"n3/n2 coincidence (should be ~1): {np.nanmean(r):.3f} +/- {np.nanstd(r):.3f}")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.6, 4.5))

# ---------- panel (a): spectral functions, neutral (solid) vs charged (dashed) ----------
CH = [
    ("n1", "$W_1\\!\\to\\! W_1$", "#1f4e79", "-"),
    ("n2", "$W_2\\!\\to\\! W_2$", "#7030a0", "-"),
    ("o1", "$O_1\\!:\\,W_2\\!\\to\\! W_3$ (chiral)", "#c00000", "--"),
    ("o2", "$O_2\\!:\\,W_1\\!\\to\\! W_2$", "#e07b00", "--"),
]
for key, lab, col, ls in CH:
    m = np.isfinite(d24[f"prof_{key}"])
    axA.loglog(d24[f"cen_{key}"][m], d24[f"prof_{key}"][m], ls, color=col, label=lab)
axA.set_xlabel(r"$\omega$")
axA.set_ylabel(r"$|f(\omega)|^2=e^{\bar S}\,\overline{|O_{mn}|^2}$")
axA.set_title("twisted spectral functions")
# neutral (solid) and charged (dashed) curves together fill the whole omega
# range at two stacked heights; the old lower-left legend sat right on top
# of both. Headroom above the neutral peak gives a clean top strip instead.
ylo, yhi = axA.get_ylim()
axA.set_ylim(ylo, yhi * 6)
axA.legend(loc="upper left", ncol=2, frameon=True, framealpha=1.0,
           facecolor="white", edgecolor="0.8", columnspacing=1.0,
           handletextpad=0.4, labelspacing=0.28, borderpad=0.35)

# ---------- panel (b): charged/neutral ratio is flat (Wigner-Eckart) ----------
def ratio(d, num, den_cen, den_prof):
    cen = d[f"cen_{num}"]
    pN = interp_log(cen, den_cen, den_prof)
    return cen, d[f"prof_{num}"] / pN

# O1 / n2  (both weighted by rho_{W2}=rho_{W3}: clean dynamical ratio), L=24 and L=26
c1_24, r1_24 = ratio(d24, "o1", d24["cen_n2"], d24["prof_n2"])
c1_26, r1_26 = ratio(d26, "o1", d26["cen_n2"], d26["prof_n2"])
# O2 / sqrt(n1 n2) ; O3 identical
gm_cen = d24["cen_n1"]
gm = np.sqrt(d24["prof_n1"] * interp_log(gm_cen, d24["cen_n2"], d24["prof_n2"]))
c2_24, r2_24 = ratio(d24, "o2", gm_cen, gm)

def band(cen, r):
    m = (cen > 3e-3) & (cen < 3e-1) & np.isfinite(r)
    return float(np.nanmean(r[m]))

C1 = band(c1_24, r1_24); C2 = band(c2_24, r2_24)

axB.semilogx(c1_24, r1_24, "o", ms=4, color="#c00000", label=fr"$O_1(W_2\!\to\!W_3)/(W_2\!\to\!W_2)$, $L=24$")
axB.semilogx(c1_26, r1_26, "s", ms=3.5, mfc="none", color="#c00000", label=fr"same, $L=26$")
axB.semilogx(c2_24, r2_24, "^", ms=4, color="#e07b00", label=fr"$O_2(W_1\!\to\!W_2)/\sqrt{{(W_1\!\to\!W_1)(W_2\!\to\!W_2)}}$, $L=24$")
axB.axhline(C1, ls=":", color="#c00000", lw=1.4)
axB.axhline(C2, ls=":", color="#e07b00", lw=1.4)
axB.set_xlabel(r"$\omega$")
axB.set_ylabel(r"$|f_{\rm charged}|^2\,/\,|f_{\rm neutral}|^2$")
axB.set_title(r"charged/neutral ratio")
axB.set_ylim(0, 0.7)
# scatter points stop at omega~0.67; on this many-decade log axis a modest
# xlim increase barely shifts anything in axes-fraction terms, so widen it
# substantially and park the C= labels well clear of the last markers
# (previously at 3.5e-1, sitting right on top of them)
axB.set_xlim(1e-3, 5.0)
axB.text(1.8, C1, f"  ratio {C1:.2f}", color="#c00000", va="center", fontsize=10.5, fontweight="bold")
axB.text(1.8, C2, f"  ratio {C2:.2f}", color="#e07b00", va="center", fontsize=10.5, fontweight="bold")
axB.legend(frameon=False, loc="upper left")

plt.tight_layout()
plt.savefig(_F("eth_fig_twstr.pdf"))
plt.savefig(_F("eth_fig_twstr.png"), dpi=140)
print(f"wrote eth_fig_twstr.pdf/png   C1(chiral)={C1:.3f}  C2(W1<->W2,3)={C2:.3f}")
print(f"reference categorical numbers: 1/phi^2={1/phi**2:.3f}  1/phi^3={1/phi**3:.3f}  "
      f"phi^-2/phi={1/phi**3:.3f}  1/(phi^2 sqrt5)={1/(phi**2*5**.5):.3f}")
