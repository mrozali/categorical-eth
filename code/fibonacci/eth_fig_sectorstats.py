"""
Figures of the note, supplementary/note/categorical_eth_note.tex, section on spectral statistics (of the
tube-algebra blocks), from BANKED data only:

Fig A (eth_fig_sectorstats.pdf), two panels:
  (a) P(r-tilde) at the largest sizes, pooled over blocks, for the four
      sector classes: untwisted W+, untwisted W- (L = 22), twisted
      sector (1), twisted chiral pair (L = 22 r-samples from the
      level-statistics arc; twisted_sparse_L22.npz), vs the
      GOE surmise and Poisson.
  (b) <r> +- sem vs 1/L per class (untw L = 14-22 from eth_untw npz;
      twisted L = 14-20 from eth_tw npz + L = 22 samples).

Fig B (eth_fig_isospec.pdf): the noncentral-Mat_2 construction gate.
  Untwisted (k, W-) momentum blocks matched to twisted sector-(1)
  monodromy blocks by spectrum; per-level |Delta E| across the full
  spectrum of every matched block at L = 18, 20 (lambda = 1.25).
  Isospectrality at machine precision validates H_tw + the canonical
  idempotents; the matrix-element identity (sec. 5) is strictly stronger.

Block hygiene (as in the papers): untwisted npz store k = 1..L/2-1 only
(no self-conjugate momenta, no mirror double count). Twisted sector (1):
drop the two self-conjugate blocks m = 0, 5L/2 (internal parity not
resolved in the banked npz -- the "sector-1 deficit"; resolved values
quoted in the text) and keep m < 5L/2. Chiral pair: sector (2) blocks
only (sector (3) = P_D K copies).

Run: python eth_fig_sectorstats.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402

import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eth_figstyle
# (this script has 2 figures; eth_figstyle.apply() is called separately
# immediately before each plt.subplots(), not here)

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

sys.path.insert(0, _HERE)
from fib_syk_lib import r_stat

GOE, POI = 0.5307, 0.3863


def pooled_r(E_blocks, drop=0.05):
    rs = [r_stat(E, drop=drop) for E in E_blocks if len(E) > 12]
    r = np.concatenate(rs)
    return r, float(np.mean(r)), float(np.std(r) / np.sqrt(len(r)))


from eth_fir_load import fir_flat_untw, fir_flat_tw


def untw_blocks(L, w):
    f = _D(f"eth_untw_L{L}_lam1.25.npz")
    d = np.load(f) if _os.path.exists(f) else fir_flat_untw(L)
    if d is None:
        return []
    return [d[k] for k in d.keys() if re.fullmatch(rf"k\d+W\{w}\|E", k)]


def tw_blocks(L, cls):
    f = _D(f"eth_tw_L{L}_lam1.25.npz")
    d = np.load(f) if _os.path.exists(f) else fir_flat_tw(L)
    if d is None:
        return []
    out = []
    for k in d.keys():
        mm = re.fullmatch(r"s(\d)m(\d+)\|E", k)
        if not mm:
            continue
        s, m = int(mm.group(1)), int(mm.group(2))
        if cls == "s1" and s == 1 and m not in (0, 5 * L // 2) and m < 5 * L // 2:
            out.append(d[k])
        if cls == "chiral" and s == 2:
            out.append(d[k])
    return out


# ---------------- panel data ----------------
# Fir lowmem extensions: untwisted L=26-30; twisted L=26 (all sectors) and
# L=28 (sector-2 only -> the chiral-pair series reaches 28, sector (1)
# tops out at its largest complete size 26).
classes = {
    "$W_+$": dict(col="#2c6fbb", Ls=(*range(14, 25, 2), 26, 28, 30),
                       get=lambda L: untw_blocks(L, "+")),
    "$W_-$": dict(col="#7fb2e5", Ls=(*range(14, 25, 2), 26, 28, 30),
                       get=lambda L: untw_blocks(L, "-")),
    "$W_1$": dict(col="#c0392b", Ls=(14, 16, 18, 20, 24, 26, 28),
                          get=lambda L: tw_blocks(L, "s1")),
    "$W_2, W_3$": dict(col="#e8907d", Ls=(14, 16, 18, 20, 24, 26, 28),
                           get=lambda L: tw_blocks(L, "chiral")),
}
L22tw = np.load(_D("twisted_sparse_L22.npz"))

trend, big_r = {}, {}
for name, c in classes.items():
    xs, ys, es = [], [], []
    for L in c["Ls"]:
        blocks = c["get"](L)
        if not blocks:          # small-L blocks were dropped at npz time,
            continue            # and some Ls lack a family (e.g. s1 at 28)
        r, rb, se = pooled_r(blocks)
        xs.append(1 / L); ys.append(rb); es.append(se)
        big_r[name] = r         # ends at the largest L that HAS blocks
    trend[name] = (xs, ys, es)
    print(f"{name:16s}: largest-L <r> = {ys[-1]:.4f}({es[-1]:.4f})  "
          f"(pooled {len(big_r[name])} ratios)")

# L = 22 completions (histograms keep the largest DIRECT twisted data,
# L = 20; only the trend gains the L = 22 points):
# sector (1): generic blocks = banked untwisted W- (Mat_2 isospectrality)
# + parity-resolved self-conjugate blocks (eth_s1_L22_resolve.py);
# chiral pair: banked sector-(2) samples only (sector (3) = P_D K copies).
sc = np.load(_D("eth_s1selfconj_L22.npz"))
u22 = np.load(_D("eth_untw_L22_lam1.25.npz"))
r_s1_22 = np.concatenate(
    [r_stat(u22[f"k{k}W-|E"], drop=0.05) for k in range(1, 11)]
    + [r_stat(sc[k], drop=0.05) for k in sc.keys() if "W-" in k])
r_ch_22 = L22tw["r_s2"]
# L = 24 sector-(1) point: generic monodromy blocks = the banked
# untwisted W- partners (same Mat_2 isospectrality; no parity-resolved
# self-conjugate blocks banked at 24, so generic momenta only)
u24 = np.load(_D("eth_untw_L24_lam1.25.npz"))
r_s1_24 = np.concatenate(
    [r_stat(u24[f"k{k}W-|E"], drop=0.05) for k in range(1, 12)])
for name, r, invL in (("$W_1$", r_s1_22, 22),
                      ("$W_2, W_3$", r_ch_22, 22)):
    xs, ys, es = trend[name]
    xs.append(1 / invL); ys.append(float(np.mean(r)))
    es.append(float(np.std(r) / np.sqrt(len(r))))
    print(f"{name:16s}: L={invL} resolved <r> = {ys[-1]:.4f}({es[-1]:.4f})")

eth_figstyle.apply(figwidth=8.6, frac=1.0)
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3))
x = np.linspace(0, 1, 400)
a.plot(x, 2 * (27 / 8) * (x + x**2) / (1 + x + x**2) ** 2.5, "k-",
       lw=1.0, label="GOE surmise")
a.plot(x, 2 / (1 + x) ** 2, "k:", lw=1.0, label="Poisson")
for name, c in classes.items():
    h, edges = np.histogram(big_r[name], bins=24, range=(0, 1), density=True)
    a.step(edges, np.r_[h, h[-1]], where="post", color=c["col"], lw=1.1,
           label=name)
a.set_xlabel(r"$r$"); a.set_ylabel(r"$p(r)$")
a.set_xlim(0, 1); a.set_ylim(0, 2.75)   # headroom above the P(r) hump for the legend
a.legend(loc="upper right", frameon=True, framealpha=1.0,
         facecolor="white", edgecolor="0.8",
         handlelength=1.8, handletextpad=0.4, labelspacing=0.28, borderpad=0.35)

for name, c in classes.items():
    xs, ys, es = trend[name]
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]; ys = [ys[i] for i in order]
    es = [es[i] for i in order]
    b.errorbar(xs, ys, es, marker="o", ms=3.5, lw=1.0, capsize=2,
               color=c["col"], label=name)
h_goe = b.axhline(GOE, color="k", lw=0.8, ls="--", label="GOE")
h_poi = b.axhline(POI, color="k", lw=0.8, ls=":", label="Poisson")
# the old inline "GOE" text sat right on top of the L=22 data points (right
# edge); replace both inline labels with a small opaque legend (handles
# restricted to the two reference lines, not the class error-bar series
# already identified by colour in panel a) in the empty lower-right corner
b.set_xlabel(r"$1/L$"); b.set_ylabel(r"$\langle r\rangle$")
b.set_xlim(0.031, 0.0745); b.set_ylim(0.37, 0.56)
b.legend(handles=[h_goe, h_poi], loc="lower right", frameon=True, framealpha=1.0,
         facecolor="white", edgecolor="0.8",
         handlelength=1.8, handletextpad=0.4, labelspacing=0.28, borderpad=0.35)
fig.tight_layout()
fig.savefig(_F("eth_fig_sectorstats.pdf")); fig.savefig(_F("eth_fig_sectorstats.png"), dpi=160)
print("-> eth_fig_sectorstats.pdf")

# ---------------- Fig B: isospectrality gate ----------------
eth_figstyle.apply(figwidth=8.6, frac=1.0)
figB, axs = plt.subplots(1, 2, figsize=(8.6, 3.1), sharey=True)
for ax, L in zip(axs, (18, 20)):
    u = np.load(_D(f"eth_untw_L{L}_lam1.25.npz"))
    t = np.load(_D(f"eth_tw_L{L}_lam1.25.npz"))
    tkeys = [k for k in t.keys() if re.fullmatch(r"s1m\d+\|E", k)]
    worst, pairs, nz, ntot = 0.0, 0, 0, 0
    for k in range(1, L // 2):
        Eu = u[f"k{k}W-|E"]
        # match to the twisted sector-1 block with the closest spectrum
        best, bm = None, None
        for tk in tkeys:
            Et = t[tk]
            if len(Et) != len(Eu):
                continue
            dev = np.max(np.abs(Et - Eu))
            if best is None or dev < best:
                best, bm = dev, tk
        dE = np.abs(t[bm] - Eu)
        ax.semilogy(np.arange(len(dE)), dE, ".", ms=2.2, alpha=0.4,
                    color="#8b1a1a")
        worst = max(worst, best); pairs += 1
        nz += int(np.sum(dE == 0.0)); ntot += len(dE)
    ax.set_title(rf"$L = {L}$: max $|\Delta E| = {worst:.1e}$")
    ax.set_xlabel("level index $n$ (sorted)")
    ax.axhline(1e-13, color="k", lw=0.6, ls=":")
    print(f"L={L}: {pairs} matched (k,W-) <-> (1,m) blocks, "
          f"max |Delta E| = {worst:.2e}; exact zeros {nz}/{ntot} "
          f"({100*nz/ntot:.0f}%, below axis)")
    assert worst < 1e-11
axs[0].set_ylabel(r"$|E^{\rm tw}_n - E^{\rm untw}_n|$")
axs[0].set_ylim(1e-16, 1e-10)
figB.tight_layout()
figB.savefig(_F("eth_fig_isospec.pdf")); figB.savefig(_F("eth_fig_isospec.png"), dpi=160)
print("-> eth_fig_isospec.pdf")
