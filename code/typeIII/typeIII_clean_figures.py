"""
Figures for the clean chain, adapted from the figure script of the earlier disordered chain (same palette and style).
Reads DATA_DIR/typeIII/blocks/L{L}/{A,B,C}.npz and DATA_DIR/typeIII/results/L{L}_summary.json, writes OUT_DIR/tIIIc_*.pdf.
  tIIIc_frameswap.pdf   : C2, frame dependence of the dressed observables (sample A, largest L)
  tIIIc_reduced_eth.pdf : C3, ETH of the reduced element zz across L>=14, samples A, B, C, x-axis = block dimension D, nn estimator of Sigma_d
  tIIIc_naive_frame.pdf : F3, naive charge frame for O_x with Q10 (= Z_1) as control (sample A, largest L)
Usage: python typeIII_clean_figures.py [L ...]   (default: every L with a merged summary)
"""
import numpy as np, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
DATA = DATA_DIR / "typeIII" / "blocks"; RES = DATA_DIR / "typeIII" / "results"
FIGS = OUT_DIR

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # validated categorical slots 1-3
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": True, "legend.framealpha": 0.85, "legend.edgecolor": "#e6e5e1",
                     "text.color": INK, "pdf.fonttype": 42})


def summary(L):
    return json.load(open(RES / f"L{L}_summary.json"))


def load(L, sample="A"):
    return np.load(DATA / f"L{L}" / f"{sample}.npz"), summary(L)


def available():
    out = []
    for p in sorted(RES.glob("L*_summary.json"), key=lambda q: int(q.stem[1:].split("_")[0])):
        L = int(p.stem[1:].split("_")[0])
        s = json.load(open(p))
        if "A" in s.get("samples", {}) and "F3" in s["samples"]["A"] and (DATA / f"L{L}" / "A.npz").exists():
            out.append(L)
    return out


def central(E, frac=0.5):
    n = len(E); return slice(int(n * (1 - frac) / 2), int(n * (1 + frac) / 2))


def running_mean(E, y, width, chunk=1024):
    out = np.empty(len(E))
    for i0 in range(0, len(E), chunk):
        w = np.exp(-0.5 * ((E[i0:i0 + chunk, None] - E[None, :]) / width) ** 2); out[i0:i0 + chunk] = (w @ y) / w.sum(1)
    return out


# ------------------------------------------------------------------ figure 1: frame swap
def frameswap(L):
    d, j = load(L); E = d["E"]; c = central(E); Ec = E[c]
    Onn = d["Onn"][c]; width = (Ec[-1] - Ec[0]) / 80; mean = running_mean(Ec, Onn, width)
    ecd = d["ec_diag"][c]; z1p = d["Z1_partner"][c]; ecmean = running_mean(Ec, ecd, width)
    fig = plt.figure(figsize=(7.0, 4.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.32, right=0.93)
    ms = dict(s=4, lw=0, alpha=0.55, rasterized=True)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(Ec, d["Onn"][c], color=BLUE, **ms, label=r"$\mathcal{O}_z$, block $\eta_{\rm odd}=+1$")
    ax.scatter(Ec, -d["Onn_minus"][c], color=BLUE, marker="^", **ms, label=r"$\mathcal{O}_z$, block $\eta_{\rm odd}=-1$")
    ax.plot(Ec, np.zeros_like(Ec), color=ORANGE, lw=2, label=r"$\mathcal{O}_x$ (both blocks)")
    ax.plot(Ec, mean, color=INK, lw=1.4); ax.plot(Ec, -mean, color=INK, lw=1.4)
    ax.set_xlabel("$E$"); ax.set_ylabel(r"$\langle \sigma,n|\,\cdot\,|\sigma,n\rangle$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, markerscale=2.5, fontsize=6.5, columnspacing=0.7, handletextpad=0.3, borderaxespad=0.1)
    ax.set_title(r"(a) diagonal elements, $\eta_{\rm odd}$ frame", pad=20)
    ax = fig.add_subplot(gs[0, 1], sharey=ax)
    ax.scatter(Ec, d["Ox_diag_cplus"][c], color=ORANGE, **ms, label=r"$\mathcal{O}_x$, block $\tilde\eta_{\rm CZ}=+1$")
    ax.scatter(Ec, d["Ox_diag_cminus"][c], color=ORANGE, marker="^", **ms, label=r"$\mathcal{O}_x$, block $\tilde\eta_{\rm CZ}=-1$")
    ax.plot(Ec, d["Oz_diag_c"][c], color=BLUE, lw=2, label=r"$\mathcal{O}_z$ (both blocks)")
    ax.plot(Ec, mean, color=INK, lw=1.4); ax.plot(Ec, -mean, color=INK, lw=1.4)
    ax.set_xlabel("$E$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, markerscale=2.5, fontsize=6.5, columnspacing=0.7, handletextpad=0.3, borderaxespad=0.1)
    ax.tick_params(labelleft=False)
    ax.set_title(r"(b) diagonal elements, $\tilde\eta_{\rm CZ}$ frame", pad=20)
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.08)
    axc1 = fig.add_subplot(sub[0]); axc2 = fig.add_subplot(sub[1], sharey=axc1)
    for ax, ox, oz, frame in ((axc1, np.abs(d["Ox_partner"][c]), np.abs(d["Oz_partner"][c]), r"$\eta_{\rm odd}$ frame"),
                              (axc2, np.abs(d["Ox_partner_c"][c]), np.abs(d["Oz_partner_c"][c]), r"$\tilde\eta_{\rm CZ}$ frame")):
        ax.scatter(Ec, ox, color=ORANGE, **ms, label=r"$\mathcal{O}_x$")
        ax.scatter(Ec, oz, color=BLUE, **ms, label=r"$\mathcal{O}_z$")
        ax.set_xlabel("$E$"); ax.set_title(frame, fontsize=8.5)
    axc1.set_ylabel(r"$|\langle \sigma',n|\,\cdot\,|\sigma,n\rangle|,\ \sigma'\neq \sigma$"); axc2.tick_params(labelleft=False)
    axc1.text(0.0, 1.2, "(c) partner elements, both frames", transform=axc1.transAxes, fontsize=9.5, ha="left", va="bottom")
    axc2.legend(loc="upper center", markerscale=2.5, fontsize=7, ncol=2, columnspacing=0.8, handletextpad=0.2)
    sub = gs[1, 1].subgridspec(1, 2, wspace=0.45)
    ax = fig.add_subplot(sub[0])
    ax.scatter(Ec, Onn, color=INK2, **ms); ax.plot(Ec, mean, color=INK, lw=1.6)
    ax.set_title(r"(d) $(\mathcal{O}_{\mathcal{M}})_{nn}$", loc="left"); ax.set_xlabel("$E$")
    ax = fig.add_subplot(sub[1])
    ax.scatter(Ec, ecd, color=AQUA, **ms, label=r"$\langle +,n|\eta_{\rm CZ}|+,n\rangle$")
    ax.plot(Ec, ecmean, color=INK, lw=1.6)
    g = 2.0 ** (1 - L / 2)
    ax.axhline(g, color=INK2, lw=0.8, ls="--"); ax.axhline(-g, color=INK2, lw=0.8, ls="--")
    ax.text(1.03, 0.0, r"$\pm2^{1-L/2}$", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, color=INK2, clip_on=False)
    ax.set_title(r"$\langle -,n|Z_1|+,n\rangle$", loc="left"); ax.set_xlabel("$E$")
    for a in fig.axes:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    out = FIGS / "tIIIc_frameswap.pdf"; fig.savefig(out, bbox_inches="tight", dpi=200); plt.close(fig)
    print("wrote", out, f"(L={L}) max|Z1 partner - <eta_c>| =", abs(z1p - ecd).max())


# ------------------------------------------------------------------ figure 2: ETH of the reduced element
def reduced_eth(Ls, Lmin=14):
    """Sigma_d from the nearest-neighbour difference estimator sqrt(var(diff O_nn)/2); L >= Lmin only."""
    from typeIII_clean_numbers import sigma_nn
    rows = []
    for L in Ls:
        if L < Lmin:
            continue
        s = summary(L)
        for smp in ("A", "B", "C"):
            if smp in s["samples"] and "C3" in s["samples"][smp]:
                r = s["samples"][smp]["C3"]["zz"]
                Sd = sigma_nn(np.load(DATA / f"L{L}" / f"{smp}.npz")["zz_diag_central"])
                rows.append((L, smp, r["D"], Sd, Sd ** 2 / r["Sigma_od2_w0.05"], Sd ** 2 / r["Sigma_od2_w20sp"]))
    rows = np.array(rows, dtype=object)
    sty = {"A": (BLUE, "o"), "B": (ORANGE, "s"), "C": (AQUA, "^")}
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.5))
    ax = axs[0]
    for smp, (col, mk) in sty.items():
        sel = rows[:, 1] == smp
        if sel.any():
            ax.plot(rows[sel, 2].astype(float), rows[sel, 3].astype(float), mk, color=col, ms=5, label=f"{smp}")
    D = rows[:, 2].astype(float); S = rows[:, 3].astype(float)
    p = np.polyfit(np.log(D), np.log(S), 1); gamma = -p[0]
    xx = np.array([D.min() / 1.5, D.max() * 1.5]); ax.plot(xx, np.exp(p[1]) * xx ** p[0], color=INK, lw=1)
    ax.plot(xx, S[np.argmin(D)] * (xx / D.min()) ** -0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel(r"block dimension $D$"); ax.set_ylabel(r"$\Sigma_{\rm d}$ (nn estimator)")
    ax.set_title(rf"(a) scatter width, fit $\gamma={gamma:.2f}$"); ax.legend(loc="upper right")
    ax = axs[1]
    for smp, (col, mk) in sty.items():
        sel = rows[:, 1] == smp
        if not sel.any():
            continue
        Dv = rows[sel, 2].astype(float)
        ax.plot(Dv, rows[sel, 4].astype(float), mk, color=col, ms=5, label=rf"{smp}, $\omega<0.05$")
        ax.plot(Dv, rows[sel, 5].astype(float), mk, mfc="none", color=col, ms=5, label=rf"{smp}, $\omega<20\,\delta$")
    ax.axhline(2.0, color=INK2, lw=0.8, ls="--"); ax.text(D.max() * 1.4, 2.0, "GOE", va="bottom", ha="right", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"block dimension $D$"); ax.set_ylabel(r"$\Sigma_{\rm d}^2/\Sigma_{\rm od}^2$")
    ax.set_ylim(1.6, 2.4)
    ax.set_title("(b) diagonal/off-diagonal variance"); ax.legend(loc="lower right", fontsize=5.8, ncol=3, columnspacing=0.6, handletextpad=0.2)
    for a in axs:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.tight_layout()
    out = FIGS / "tIIIc_reduced_eth.pdf"; fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out, f" gamma={gamma:.3f}")
    return gamma, rows


# ------------------------------------------------------------------ figure 3: the naive charge frame
def naive_frame(Ls):
    L = Ls[-1]; d, j = load(L); F = j["samples"]["A"]["F3"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.6))
    ax = axs[0]
    om, ox2, z12 = d["sub_omega"], d["sub_Ox2"], d["sub_Z12"]
    edges = np.arange(-3.0, 3.0001, 0.1); ctr = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(om, edges) - 1; ok = (idx >= 0) & (idx < len(ctr))
    def binned(v):
        num = np.bincount(idx[ok], weights=v[ok], minlength=len(ctr)); den = np.bincount(idx[ok], minlength=len(ctr))
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    ax.plot(ctr, binned(z12), "-", color=BLUE, lw=1.4, label=r"$Z_1$, binned")
    ax.plot(ctr, binned(ox2), "-", color=ORANGE, lw=1.4, label=r"$\mathcal{O}_x$, binned")
    ax.scatter(np.zeros(len(d["partner_Ox2"])), d["partner_Ox2"], color=ORANGE, s=2, lw=0, alpha=0.25, rasterized=True)
    ax.plot([0], [d["partner_Z12"].mean()], "s", color=BLUE, ms=7, mec=INK, mew=0.6, label=r"$Z_1$, partners")
    ax.plot([0], [d["partner_Ox2"].mean()], "o", color=ORANGE, ms=7, mec=INK, mew=0.6, label=r"$\mathcal{O}_x$, partners")
    ax.set_yscale("log"); ax.set_xlabel(r"$\omega=E_n-E_m$"); ax.set_ylabel(r"$\overline{|\langle -,n|\,\cdot\,|+,m\rangle|^2}$")
    lo = min(np.nanmin(binned(z12)), np.nanmin(binned(ox2)))
    ax.set_ylim(lo / 3, 3 * max(d["partner_Ox2"].max(), d["partner_Z12"].max()))
    ax.set_title(rf"(a) cross-sector weight, $L={L}$"); ax.legend(loc="upper right", fontsize=6.3, handlelength=1.4, borderaxespad=0.3)
    ax = axs[1]
    t = d["tgrid"][1:]
    ax.plot(t, np.abs(d["C_Ox"][1:]), color=ORANGE, lw=1.6, label=r"$\mathcal{O}_x$")
    ax.plot(t, np.abs(d["C_Z1"][1:]), color=BLUE, lw=1.6, label=r"$Z_1$")
    ax.axhline(F["F3_plateau_Ox"], color=ORANGE, lw=0.8, ls="--"); ax.axhline(F["F3_plateau_Z1"], color=BLUE, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$t$"); ax.set_ylabel(r"$|C(t)|$")
    ax.set_title(rf"(b) autocorrelation, $L={L}$"); ax.legend(loc="lower left", fontsize=7)
    ax = axs[2]
    D = []; pO = []; pZ = []
    for LL in Ls:
        sj = summary(LL)["samples"]["A"]; D.append(sj["D"]); pO.append(sj["F3"]["F3_plateau_Ox"]); pZ.append(sj["F3"]["F3_plateau_Z1"])
    D = np.array(D, float); pO = np.array(pO); pZ = np.array(pZ)
    ax.plot(D, pO, "o", color=ORANGE, ms=5, label=r"$\mathcal{O}_x$")
    ax.plot(D, pZ, "s", color=BLUE, ms=5, label=r"$Z_1$")
    xx = np.array([D.min() / 1.5, D.max() * 1.5]); ax.plot(xx, pZ[0] * D[0] / xx, color=INK2, lw=0.8, ls="--")
    x0 = np.sqrt(D.min() * D.max()); ax.annotate(r"$\propto 1/D$", (x0, pZ[0] * D[0] / x0), xytext=(0, -7), textcoords="offset points", ha="right", va="top", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlabel(r"block dimension $D$"); ax.set_ylabel(r"$C(\infty)$")
    ax.set_title("(c) late-time plateau"); ax.legend(loc="lower left", fontsize=7)
    for a in axs:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.tight_layout()
    out = FIGS / "tIIIc_naive_frame.pdf"; fig.savefig(out, bbox_inches="tight", dpi=200); plt.close(fig)
    print("wrote", out, " plateaus O_x:", np.round(pO, 5), " Z_1:", np.round(pZ, 6))


def frameswap_col(L, size=(3.4, 4.3)):
    """Single-column version of frameswap (Letter End Matter): same six panels on a 3x2 grid."""
    d, j = load(L); E = d["E"]; c = central(E); Ec = E[c]
    Onn = d["Onn"][c]; width = (Ec[-1] - Ec[0]) / 80; mean = running_mean(Ec, Onn, width)
    ecd = d["ec_diag"][c]; ecmean = running_mean(Ec, ecd, width)
    rc = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 5.6,
          "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(3, 2, figsize=size, sharex=True)
        ms = dict(s=1.2, lw=0, alpha=0.5, rasterized=True)
        leg = dict(loc="upper center", ncol=2, handlelength=0.9, markerscale=4, columnspacing=0.6,
                   handletextpad=0.25, borderaxespad=0.15, borderpad=0.25)
        # (a) eta_odd frame, diagonal elements
        ax = axs[0, 0]
        ax.scatter(Ec, d["Onn"][c], color=BLUE, **ms, label=r"$\mathcal{O}_z$")
        ax.scatter(Ec, -d["Onn_minus"][c], color=BLUE, **ms)
        ax.plot(Ec, np.zeros_like(Ec), color=ORANGE, lw=1.4, label=r"$\mathcal{O}_x$")
        ax.plot(Ec, mean, color=INK, lw=0.9); ax.plot(Ec, -mean, color=INK, lw=0.9)
        ax.set_title(r"(a) diagonal, $\eta_{\rm odd}$ frame"); ax.set_ylabel(r"$\langle \sigma,n|\cdot|\sigma,n\rangle$")
        ax.legend(**leg); ylim = ax.get_ylim(); ax.set_ylim(ylim[0], ylim[1] * 1.35)
        # (b) eta~_CZ frame, diagonal elements
        ax = axs[0, 1]; ax.sharey(axs[0, 0])
        ax.scatter(Ec, d["Ox_diag_cplus"][c], color=ORANGE, **ms, label=r"$\mathcal{O}_x$")
        ax.scatter(Ec, d["Ox_diag_cminus"][c], color=ORANGE, **ms)
        ax.plot(Ec, d["Oz_diag_c"][c], color=BLUE, lw=1.4, label=r"$\mathcal{O}_z$")
        ax.plot(Ec, mean, color=INK, lw=0.9); ax.plot(Ec, -mean, color=INK, lw=0.9)
        ax.set_title(r"(b) diagonal, $\tilde\eta_{\rm CZ}$ frame"); ax.tick_params(labelleft=False); ax.legend(**leg)
        # (c) partner elements in both frames
        for ax, ox, oz, t in ((axs[1, 0], d["Ox_partner"][c], d["Oz_partner"][c], r"(c) partners, $\eta_{\rm odd}$ frame"),
                              (axs[1, 1], d["Ox_partner_c"][c], d["Oz_partner_c"][c], r"partners, $\tilde\eta_{\rm CZ}$ frame")):
            ax.scatter(Ec, np.abs(ox), color=ORANGE, **ms, label=r"$\mathcal{O}_x$")
            ax.scatter(Ec, np.abs(oz), color=BLUE, **ms, label=r"$\mathcal{O}_z$")
            ax.set_title(t)
        axs[1, 1].sharey(axs[1, 0]); axs[1, 1].tick_params(labelleft=False)
        axs[1, 0].set_ylabel(r"$|\langle -,n|\cdot|+,n\rangle|$")
        yl = axs[1, 0].get_ylim(); axs[1, 0].set_ylim(yl[0], yl[1] * 1.3)
        axs[1, 0].legend(**leg); axs[1, 1].legend(**leg)
        # (d) the reduced element and the Z_1 partner elements
        ax = axs[2, 0]
        ax.scatter(Ec, Onn, color=INK2, **ms); ax.plot(Ec, mean, color=INK, lw=0.9)
        ax.set_title("(d) reduced elements"); ax.set_ylabel(r"$(\mathcal{O}_{\mathcal{M}})_{nn}$")
        ax = axs[2, 1]
        ax.scatter(Ec, ecd, color=AQUA, **ms); ax.plot(Ec, ecmean, color=INK, lw=0.9)
        g = 2.0 ** (1 - L / 2)
        ax.axhline(g, color=INK2, lw=0.6, ls="--"); ax.axhline(-g, color=INK2, lw=0.6, ls="--")
        ax.set_title("$Z_1$ between partners"); ax.set_ylabel(r"$\langle -,n|Z_1|+,n\rangle$", labelpad=0)
        for a in axs.flat:
            a.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
            a.tick_params(labelbottom=True); a.set_xlabel("$E$", labelpad=1)
        fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.4)
        out = FIGS / "tIIIc_frameswap_col.pdf"; fig.savefig(out, bbox_inches="tight", dpi=300); plt.close(fig)
    print("wrote", out, f"(L={L})")


if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or available()
    frameswap(Ls[-1]); frameswap_col(Ls[-1]); reduced_eth(Ls); naive_frame(Ls)
