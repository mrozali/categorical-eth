"""
Figures 7 (diagonal-ETH eye tests) and 8 (quantitative fluctuation scaling)
for the note, supplementary/note/categorical_eth_note.tex, regenerated from the validated large-L pipeline
(fib_eth_lowmem) so the integrable contrast has a full L series.

  eth_fig_diag  (Fig 7): 1x3 EYE TESTS of the O_nn scatter --
     (a) chaotic  E   collapses   (b) chaotic  C   collapses
     (c) integrable C stays broad (distinct colours per L)
  eth_fig_fluct (Fig 8): 1x2 QUANTITATIVE --
     (a) log-log  Sigma_d vs D_b : chaotic hugs the RMT D_b^{-1/2} line
         (slope ~ -0.46), integrable far shallower (~ -0.14)
     (b) compensated Sigma_d*sqrt(D_b) vs D_b : chaotic flat ~0.3 (strong
         ETH), integrable climbs (weak ETH)

Honest framing (see fits printed at the end): the chaotic panel is a genuine
RMT slope check; for the integrable point a slow exponential D_b^{-0.14} and a
power of L fit the 5 sizes equally well, so the defensible statement is the
EXPONENT CONTRAST (~1/2 vs <<1/2 / compensated flat vs rising), not a verified
polynomial.

Run:  python eth_fig_diagfluct.py      (data cached in _diagfluct_cache.npz)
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
from matplotlib.ticker import MaxNLocator
import eth_figstyle
eth_figstyle.apply(figwidth=13.5, frac=1.0)   # figsize width 13.5", shown at \textwidth

# --- path shim (reorg): resolve data/figures relative to this file ---
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.join(_HERE, "..", "..", "common", "code")]
_D  = lambda f: _os.path.join(DATA_DIR, "fibonacci", f)
_F  = lambda f: _os.path.join(OUT_DIR, f)
# ---------------------------------------------------------------------

import fib_eth_lowmem as lm
from eth_fir_load import fir_flat_untw
from eth_lib import sigma2_diag

plt.rcParams.update({
    "axes.linewidth": 1.0, "savefig.bbox": "tight",
})
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]   # colourblind-safe, distinct
OBS_TEX = {"eps": r"\mathcal{E}", "c2": r"\mathcal{C}", "j": r"\mathcal{J}"}
LCH = [14, 16, 18, 20, 22, 24, 26, 28, 30]   # 26-30 read from the Fir bank
LIN = [14, 16, 18, 20, 22, 24]
CACHE = _D("_diagfluct_cache_v2.npz")        # v1 stopped at L=24
CACHE_V1 = _D("_diagfluct_cache.npz")


def gather(L, lam):
    """Pooled untwisted W- data: scatter (E/L, diag) for eps/c2 and, per
    observable, Sigma_d and mean block dim D_b.  Chaotic L >= 26 comes from
    the banked Fir lowmem npz (same key schema as run_L's return dict);
    everything else is recomputed via fib_eth_lowmem."""
    if lam == 1.25 and L >= 26:
        d = fir_flat_untw(L)
    else:
        d = lm.run_L(L, lam, save=False)
    out = {"E": [], "eps": [], "c2": []}
    s2 = {"eps": [], "c2": [], "j": []}
    dbs = []
    for key in d:
        if not (key.endswith("|E") and "W-" in key.split("|")[0]):
            continue
        blk = key.split("|")[0]
        E = d[key]
        if E.size < 20:
            continue
        n = E.size
        lo, hi = int(0.25 * n), int(0.75 * n)
        out["E"].append(E / L)
        out["eps"].append(d[f"{blk}|eps|diag"])
        out["c2"].append(d[f"{blk}|c2|diag"])
        dbs.append(E.size)
        for name in s2:
            s2[name].append(sigma2_diag(E, d[f"{blk}|{name}|diag"], lo, hi))
    res = {"E": np.concatenate(out["E"]),
           "eps": np.concatenate(out["eps"]),
           "c2": np.concatenate(out["c2"]),
           "Db": float(np.mean(dbs))}
    for name in s2:
        res[f"sd_{name}"] = float(np.sqrt(np.mean(s2[name])))
    return res


def build_data():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["ch"].item(), z["ins"].item()
    # migrate the v1 cache (L<=24, expensive lambda=0 recomputes) if present
    ch, ins = {}, {}
    if os.path.exists(CACHE_V1):
        z = np.load(CACHE_V1, allow_pickle=True)
        ch, ins = z["ch"].item(), z["ins"].item()
    ch = {L: (ch[L] if L in ch else gather(L, 1.25)) for L in LCH}
    ins = {L: (ins[L] if L in ins else gather(L, 0.0)) for L in LIN}
    np.savez(CACHE, ch=ch, ins=ins)
    return ch, ins


LS3 = [14, 20, 30]          # eye-test sizes (distinct colours below)


def detrend_ref(data, name, Lref=None, nbins=45):
    """Smooth ETH curve Obar(E/L) as a LOCAL binned mean of the most converged
    (largest-L) data -- avoids the global-polynomial bow on steep curves.
    Returns (interpolator, (lo, hi))."""
    if Lref is None:
        Lref = max(data)
    x, y = data[Lref]["E"], data[Lref][name]
    lo, hi = np.percentile(x, [4, 96])
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    cx, cy = [], []
    for b in range(nbins):
        m = idx == b
        if m.sum() > 8:
            cx.append(x[m].mean()); cy.append(np.median(y[m]))
    cx, cy = np.array(cx), np.array(cy)
    return (lambda xx: np.interp(xx, cx, cy)), (lo, hi)


def resid_panel(ax, data, name, title, Ls=None):
    """Detrended fluctuation delta O = O_nn - Obar(E/L) vs E/L, per L.
    Chaotic: the band shrinks with L; integrable: it stays broad."""
    Ls = [L for L in (Ls or LS3) if L in data]
    obar, (lo, hi) = detrend_ref(data, name)
    for i in range(len(Ls) - 1, -1, -1):         # largest L first (underneath)
        L = Ls[i]
        x, y = data[L]["E"], data[L][name]
        m = (x >= lo) & (x <= hi)
        d = y[m] - obar(x[m])
        ax.plot(x[m], d, '.', ms=2.2, alpha=0.5, color=OKABE[i],
                label=f"$L={L}$", rasterized=True)
    ax.axhline(0.0, color="0.4", lw=0.7, zorder=0)
    ax.set_xlabel(r"$E_n/L$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))  # avoid crowding in the narrow 1x3 panels
    ax.set_ylabel(rf"$\langle n|{OBS_TEX[name]}|n\rangle-\overline{{{OBS_TEX[name]}}}$")
    ax.set_title(title)
    h, lab = ax.get_legend_handles_labels()          # restore ascending-L order
    order = np.argsort([int(s.split("=")[1].rstrip("$")) for s in lab])
    ax.legend([h[i] for i in order], [lab[i] for i in order],
              loc="upper right", frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.8",
              markerscale=3.5, handletextpad=0.3, labelspacing=0.25,
              borderpad=0.35)


def main():
    ch, ins = build_data()

    # ---------- Fig 7: detrended eye tests ----------
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    resid_panel(ax[0], ch, "eps", r"chaotic: $\mathcal{E}$")
    resid_panel(ax[1], ch, "c2", r"chaotic: $\mathcal{C}$")
    resid_panel(ax[2], ins, "c2", r"integrable: $\mathcal{C}$",
                Ls=[14, 18, 24])            # lambda=0 series stops at 24
    # one shared symmetric y-scale across all three panels (direct width
    # comparison), with top headroom for the single-row legend
    yl = max(abs(np.array(a.get_ylim())).max() for a in ax)
    for a in ax:
        a.set_ylim(-yl, 1.55 * yl)
    for i, a in enumerate(ax):
        a.text(0.02, 0.98, f"({chr(97+i)})", transform=a.transAxes,
               fontsize=12, fontweight="bold", va="top")
    plt.tight_layout()
    plt.savefig(_F("eth_fig_diag.pdf")); plt.savefig(_F("eth_fig_diag.png"), dpi=150)
    plt.close()
    print("wrote eth_fig_diag")

    # Fig 8 (multi-family fluctuation scaling) is built in eth_plots.py from the
    # npz set (all sectors + observables); here we only report the untwisted
    # W- O_c exponents for reference.
    Dc = np.array([ch[L]["Db"] for L in LCH])
    Sc = np.array([ch[L]["sd_c2"] for L in LCH])
    Di = np.array([ins[L]["Db"] for L in LIN])
    Si = np.array([ins[L]["sd_c2"] for L in LIN])
    ac = np.polyfit(np.log(Dc), np.log(Sc), 1)[0]
    ai = np.polyfit(np.log(Di), np.log(Si), 1)[0]
    print(f"(ref) O_c W- exponents: chaotic D_b^{ac:.3f}, integrable D_b^{ai:.3f}")


if __name__ == "__main__":
    main()
