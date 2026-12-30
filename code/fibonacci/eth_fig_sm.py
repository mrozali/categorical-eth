#!/usr/bin/env python
"""eth_fig_sm.py -- compact Supplemental-Material versions of three ETH figures.

Writes OUT_DIR/eth_fig_{twstr,we,f2,sectorstats,sff,diag,fluct,sectors,wrapping,offdiag,string}_sm.{pdf,png} only.  Same data/curves/colors
as eth_fig_twstr.py and eth_plots.py (fig 4); restyled for a revtex
two-column SM (7.0 in wide, 8pt serif, no bold, no titles).  Does not touch the
original eth_fig_*.pdf.   Usage: python eth_fig_sm.py [twstr] [we] [f2]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE]
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
_F = lambda f: os.path.join(OUT_DIR, f)
_D = lambda f: os.path.join(DATA_DIR, "fibonacci", f)


def setup_mpl():
    plt.rcParams.update({
        'font.size': 8, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
        'legend.fontsize': 6.8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'mathtext.fontset': 'cm', 'font.family': 'serif', 'axes.linewidth': 0.6,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True, 'lines.linewidth': 1.0,
        'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'legend.frameon': False, 'axes.labelweight': 'normal',
        'axes.titleweight': 'normal'})


def newfig(h=2.5, n=2, left=0.075, wspace=0.25, bottom=0.17, w=7.0, **kw):
    fig, axes = plt.subplots(1, n, figsize=(w, h), **kw)
    fig.subplots_adjust(left=left, right=0.995, bottom=bottom, top=0.985, wspace=wspace)
    return fig, axes


def plabel(ax, s, x=0.025, y=0.965, **kw):
    kw = {"va": "top", "ha": "left", **kw}
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, **kw)


def save(fig, name):
    fig.savefig(_F(name + ".pdf"))
    fig.savefig(_F(name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


LEG = dict(frameon=True, framealpha=1.0, facecolor="white", edgecolor="0.85",
           handlelength=1.8, handletextpad=0.4, labelspacing=0.25,
           columnspacing=0.9, borderpad=0.3, fancybox=False)


# ------------------------------------------------------------------ twstr
def fig_twstr():
    def load(L):
        d = np.load(_D(f"eth_twstr_figdata_L{L}.npz"))
        return {k: d[k] for k in d.files}

    il = lambda xq, x, y: np.interp(np.log(xq), np.log(x), y)
    d24, d26 = load(24), load(26)
    fig, (axA, axB) = newfig(2.5)
    CH = [("n1", "$W_1\\!\\to\\! W_1$", "#1f4e79", "-"),
          ("n2", "$W_2\\!\\to\\! W_2$", "#7030a0", "-"),
          ("o1", "$O_1\\!:\\,W_2\\!\\to\\! W_3$ (chiral)", "#c00000", "--"),
          ("o2", "$O_2\\!:\\,W_1\\!\\to\\! W_2$", "#e07b00", "--")]
    for key, lab, col, ls in CH:
        m = np.isfinite(d24[f"prof_{key}"])
        axA.loglog(d24[f"cen_{key}"][m], d24[f"prof_{key}"][m], ls, color=col, label=lab)
    axA.set_xlabel(r"$\omega$")
    axA.set_ylabel(r"$|f(\omega)|^2=e^{\bar S}\,\overline{|O_{mn}|^2}$")
    ylo, yhi = axA.get_ylim()
    axA.set_ylim(ylo, yhi * 6)
    axA.legend(loc="upper center", ncol=2, **LEG)
    plabel(axA, "(a)", y=0.15)

    def ratio(d, num, dcen, dprof):
        cen = d[f"cen_{num}"]
        return cen, d[f"prof_{num}"] / il(cen, dcen, dprof)

    c1_24, r1_24 = ratio(d24, "o1", d24["cen_n2"], d24["prof_n2"])
    c1_26, r1_26 = ratio(d26, "o1", d26["cen_n2"], d26["prof_n2"])
    gm_cen = d24["cen_n1"]
    gm = np.sqrt(d24["prof_n1"] * il(gm_cen, d24["cen_n2"], d24["prof_n2"]))
    c2_24, r2_24 = ratio(d24, "o2", gm_cen, gm)

    def band(cen, r):
        m = (cen > 3e-3) & (cen < 3e-1) & np.isfinite(r)
        return float(np.nanmean(r[m]))

    C1, C2 = band(c1_24, r1_24), band(c2_24, r2_24)
    axB.semilogx(c1_24, r1_24, "o", ms=2.8, color="#c00000", label=r"$O_1(W_2\!\to\!W_3)/(W_2\!\to\!W_2)$, $L=24$")
    axB.semilogx(c1_26, r1_26, "s", ms=2.6, mfc="none", mew=0.7, color="#c00000", label=r"same, $L=26$")
    axB.semilogx(c2_24, r2_24, "^", ms=2.8, color="#e07b00", label=r"$O_2(W_1\!\to\!W_2)/\sqrt{(W_1\!\to\!W_1)(W_2\!\to\!W_2)}$, $L=24$")
    axB.axhline(C1, ls=":", color="#c00000", lw=1.0)
    axB.axhline(C2, ls=":", color="#e07b00", lw=1.0)
    axB.set_xlabel(r"$\omega$")
    axB.set_ylabel(r"$|f_{\rm charged}|^2\,/\,|f_{\rm neutral}|^2$")
    axB.set_ylim(0, 0.7)
    axB.set_xlim(1e-3, 8.0)
    axB.text(1.0, C1 - 0.004, f"ratio {C1:.2f}", color="#c00000", va="top", fontsize=7)
    axB.text(1.0, C2 + 0.004, f"ratio {C2:.2f}", color="#e07b00", va="bottom", fontsize=7)
    axB.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), **{**LEG, "frameon": False})
    plabel(axB, "(b)")
    save(fig, "eth_fig_twstr_sm")


# --------------------------------------------------------------------- we
def fig_we():
    WLO, WHI, LDEMO = 5e-3, 2e-1, 18
    d = dict(np.load(_D(f"eth_we_demo_L{LDEMO}.npz")))
    us24 = dict(np.load(_D("eth_string_figdata_L24_r6.npz")))
    tw24 = dict(np.load(_D("eth_twstr_figdata_L24.npz")))

    def il(xq, x, y):
        m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        return np.exp(np.interp(np.log(xq), np.log(x[m]), np.log(y[m])))

    def band(dn, kn, dd, kd, npts=32):
        g = np.exp(np.linspace(np.log(WLO), np.log(WHI), npts))
        r = il(g, dn[f"cen_{kn}"], dn[f"prof_{kn}"]) / il(g, dd[f"cen_{kd}"], dd[f"prof_{kd}"])
        return g, r, float(np.mean(r))

    fig, (axA, axB) = newfig(2.6)
    CURVES = [("pm", r"$W_+\!\to\!W_-$  $(\tau,\tau)$", "#1f4e79", "-"),
              ("o1", r"$W_2\!\to\!W_3$  $(\tau,\tau)$", "#c00000", "--"),
              ("seam", r"$W_+\!\to\!W_1$  $(\tau,\tau)$, $\mathcal{D}$", "#e07b00", ":"),
              ("t1", r"$W_3\!\to\!W_1$  $(\tau,\mathbf{1})$", "#7030a0", "-."),
              ("n2", r"$W_2\!\to\!W_2$  $(\mathbf{1},\mathbf{1})$", "#2e7d32", "-")]
    for key, lab, col, ls in CURVES:
        if f"prof_{key}" not in d:
            continue
        c, p = d[f"cen_{key}"], d[f"prof_{key}"]
        m = np.isfinite(p) & (c > 0)
        axA.loglog(c[m], p[m], ls, color=col, label=lab)
    axA.set_xlabel(r"$\omega$")
    axA.set_ylabel(r"$|f(\omega)|^2=e^{\bar S}\,\overline{|O_{mn}|^2}$")
    ylo, yhi = axA.get_ylim()
    axA.set_ylim(ylo, yhi * 6)
    axA.legend(loc="upper center", ncol=2, **LEG)
    plabel(axA, "(a)")

    RATIOS = [("pm", "o1", "#c00000", "o", rf"$(\tau,\tau)$: $W_+W_-/W_2W_3$ ($L={LDEMO}$)"),
              ("t1", "tb", "#7030a0", "^", r"$(\tau,\mathbf{1})/(\mathbf{1},\tau)$: $W_3W_1/W_2W_1$"),
              ("seam", "o1", "#e07b00", "s", r"$(\tau,\tau)$: $\mathcal{D}$ / $W_2W_3$"),
              ("n2", "n3", "#2e7d32", "D", r"$(\mathbf{1},\mathbf{1})$: $W_2W_2/W_3W_3$")]
    for kn, kd, col, mk, lab in RATIOS:
        if f"prof_{kn}" not in d or f"prof_{kd}" not in d:
            continue
        g, r, C = band(d, kn, d, kd)
        axB.semilogx(g, r, mk, ms=2.8, color=col, label=lab + f"  ratio {C:.2f}")
        axB.axhline(C, ls=":", color=col, lw=0.8)
    g, r, C24 = band(us24, "pm", tw24, "o1")
    axB.semilogx(g, r, "x", ms=3.5, mew=0.8, color="#1f4e79",
                 label=fr"$(\tau,\tau)$: $W_+W_-/W_2W_3$ ($L=24$)  ratio {C24:.2f}")
    axB.axhline(C24, ls="--", color="#1f4e79", lw=0.8)
    axB.set_xlabel(r"$\omega$")
    axB.set_ylabel(r"$|f^{ab}|^2\,/\,|f^{a'b'}|^2$")
    axB.set_ylim(0.4, 8.0)
    axB.set_xlim(WLO * 0.8, WHI * 1.3)
    axB.legend(loc="upper left", ncol=1, bbox_to_anchor=(0.11, 1.0), **LEG)
    plabel(axB, "(b)")
    save(fig, "eth_fig_we_sm")


# --------------------------------------------------------------------- f2
def fig_f2():
    import eth_plots as ep
    from eth_fir_load import fir_untw_runs, fir_tw_runs
    from eth_lib import f2_profile
    setup_mpl()   # eth_plots import modifies rcParams; re-assert SM style
    untw = ep.runs("eth_untw_L*_lam*.npz")
    tw = ep.runs("eth_tw_L*_lam*.npz")
    untw.update(fir_untw_runs()); tw.update(fir_tw_runs())
    untw_ch = {L: r for (L, lam), r in untw.items() if lam == 1.25}
    tw_ch = {L: r for (L, lam), r in tw.items() if lam == 1.25}
    Lmax_t = max(tw_ch) if tw_ch else None
    Lsec = max((L for L in set(untw_ch) & set(tw_ch)
                if all(any(ep.selector(f"tw s{s}", L)(lab) for lab in tw_ch[L]) for s in "123")),
               default=None)
    fig, (ax, ax2) = newfig(2.5)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(untw_ch)))
    for c, L in zip(colors, sorted(untw_ch)):
        om, o2, ro2 = ep.pooled_pairs(untw_ch[L], ep.SEL["untw W-"], "c2", with_rho=True)
        if len(om) < 1000:
            continue
        cen, prof = f2_profile(om, L * ro2, 1.0)   # rho_mu = L rho_b, density of the full sector
        ax.loglog(cen, prof, '-', color=c, label=f"$L={L}$")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\rho_\mu\,\overline{|\mathcal{C}_{mn}|^2}$")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 0.0), **LEG)
    plabel(ax, "(a)", x=0.975, ha="right")
    Lcmp_t = Lsec if Lsec is not None else Lmax_t
    series = [("$W_-$", untw_ch.get(Lcmp_t), ep.SEL["untw W-"], "steelblue"),
              ("$W_+$", untw_ch.get(Lcmp_t), ep.SEL["untw W+"], "mediumpurple"),
              ("$W_1$", tw_ch.get(Lcmp_t), ep.selector("tw s1", Lcmp_t), "darkorange"),
              ("$W_2$", tw_ch.get(Lcmp_t), ep.selector("tw s2", Lcmp_t), "seagreen"),
              ("$W_3$", tw_ch.get(Lcmp_t), ep.selector("tw s3", Lcmp_t), "olive")]
    for lab_, run, sel, col in series:
        if run is None:
            continue
        om, o2, ro2 = ep.pooled_pairs(run, sel, "c2", with_rho=True)
        if len(om) < 500:
            continue
        cen, prof = f2_profile(om, Lcmp_t * ro2, 1.0)
        ax2.loglog(cen, prof, '-', color=col, label=lab_)
    ax2.set_xlabel(r"$\omega$")
    ax2.set_ylabel(r"$\rho_\mu\,\overline{|\mathcal{C}_{mn}|^2}$")
    ax2.legend(**{**LEG, "frameon": False})
    plabel(ax2, "(b)", y=0.06, va="bottom")
    print("f2: Lcmp_t =", Lcmp_t)
    save(fig, "eth_fig_f2_sm")



# ------------------------------------------------------- shared run loader
_RUNS = {}


def _load_runs():
    """Same bookkeeping as eth_plots.main(): pooled untwisted/twisted run dicts."""
    if _RUNS:
        return _RUNS
    import eth_plots as ep
    from eth_fir_load import fir_untw_runs, fir_tw_runs
    setup_mpl()   # eth_plots import modifies rcParams; re-assert SM style
    untw = ep.runs("eth_untw_L*_lam*.npz")
    tw = ep.runs("eth_tw_L*_lam*.npz")
    untw.update(fir_untw_runs()); tw.update(fir_tw_runs())
    _RUNS.update(ep=ep,
                 untw_ch={L: r for (L, lam), r in untw.items() if lam == 1.25},
                 untw_in={L: r for (L, lam), r in untw.items() if lam == 0.0},
                 tw_ch={L: r for (L, lam), r in tw.items() if lam == 1.25})
    u, t = _RUNS["untw_ch"], _RUNS["tw_ch"]
    _RUNS["Lmax_u"] = max(u)
    _RUNS["Lsec"] = max((L for L in set(u) & set(t)
                         if all(any(ep.selector(f"tw s{s}", L)(lab) for lab in t[L]) for s in "123")),
                        default=None)
    return _RUNS


def _fam_Lmax(ep, fams, selkey):
    for L in sorted(fams, reverse=True):
        if any(ep.selector(selkey, L)(lab) for lab in fams[L]):
            return L
    return None


# ------------------------------------------------------------ sectorstats
def fig_sectorstats():
    import re
    from fib_syk_lib import r_stat
    from eth_fir_load import fir_flat_untw, fir_flat_tw
    GOE, POI = 0.5307, 0.3863

    def pooled_r(E_blocks, drop=0.05):
        rs = [r_stat(E, drop=drop) for E in E_blocks if len(E) > 12]
        r = np.concatenate(rs)
        return r, float(np.mean(r)), float(np.std(r) / np.sqrt(len(r)))

    def untw_blocks(L, w):
        f = _D(f"eth_untw_L{L}_lam1.25.npz")
        d = np.load(f) if os.path.exists(f) else fir_flat_untw(L)
        if d is None:
            return []
        return [d[k] for k in d.keys() if re.fullmatch(rf"k\d+W\{w}\|E", k)]

    def tw_blocks(L, cls):
        f = _D(f"eth_tw_L{L}_lam1.25.npz")
        d = np.load(f) if os.path.exists(f) else fir_flat_tw(L)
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

    classes = {
        "$W_+$": dict(col="#2c6fbb", Ls=(*range(14, 25, 2), 26, 28, 30), get=lambda L: untw_blocks(L, "+")),
        "$W_-$": dict(col="#7fb2e5", Ls=(*range(14, 25, 2), 26, 28, 30), get=lambda L: untw_blocks(L, "-")),
        "$W_1$": dict(col="#c0392b", Ls=(14, 16, 18, 20, 24, 26, 28), get=lambda L: tw_blocks(L, "s1")),
        "$W_2, W_3$": dict(col="#e8907d", Ls=(14, 16, 18, 20, 24, 26, 28), get=lambda L: tw_blocks(L, "chiral")),
    }
    L22tw = np.load(_D("twisted_sparse_L22.npz"))
    trend, big_r = {}, {}
    for name, c in classes.items():
        xs, ys, es = [], [], []
        for L in c["Ls"]:
            blocks = c["get"](L)
            if not blocks:
                continue
            r, rb, se = pooled_r(blocks)
            xs.append(1 / L); ys.append(rb); es.append(se)
            big_r[name] = r
        trend[name] = (xs, ys, es)
    sc = np.load(_D("eth_s1selfconj_L22.npz"))
    u22 = np.load(_D("eth_untw_L22_lam1.25.npz"))
    r_s1_22 = np.concatenate(
        [r_stat(u22[f"k{k}W-|E"], drop=0.05) for k in range(1, 11)]
        + [r_stat(sc[k], drop=0.05) for k in sc.keys() if "W-" in k])
    r_ch_22 = L22tw["r_s2"]
    for name, r, invL in (("$W_1$", r_s1_22, 22), ("$W_2, W_3$", r_ch_22, 22)):
        xs, ys, es = trend[name]
        xs.append(1 / invL); ys.append(float(np.mean(r)))
        es.append(float(np.std(r) / np.sqrt(len(r))))

    fig, (a, b) = newfig(2.4, left=0.07, wspace=0.24, bottom=0.18)
    x = np.linspace(0, 1, 400)
    a.plot(x, 2 * (27 / 8) * (x + x**2) / (1 + x + x**2) ** 2.5, "k-", lw=1.0, label="GOE surmise")
    a.plot(x, 2 / (1 + x) ** 2, "k:", lw=1.0, label="Poisson")
    for name, c in classes.items():
        h, edges = np.histogram(big_r[name], bins=24, range=(0, 1), density=True)
        a.step(edges, np.r_[h, h[-1]], where="post", color=c["col"], lw=0.9, label=name)
    a.set_xlabel(r"$r$"); a.set_ylabel(r"$p(r)$")
    a.set_xlim(0, 1); a.set_ylim(0, 2.75)
    a.legend(loc="upper right", ncol=2, **LEG)
    plabel(a, "(a)")
    for name, c in classes.items():
        xs, ys, es = trend[name]
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        xs = [xs[i] for i in order]; ys = [ys[i] for i in order]; es = [es[i] for i in order]
        b.errorbar(xs, ys, es, marker="o", ms=3.0, lw=0.9, capsize=1.5, elinewidth=0.7,
                   color=c["col"], label=name)
    h_goe = b.axhline(GOE, color="k", lw=0.8, ls="--", label="GOE")
    h_poi = b.axhline(POI, color="k", lw=0.8, ls=":", label="Poisson")
    b.set_xlabel(r"$1/L$"); b.set_ylabel(r"$\langle r\rangle$")
    b.set_xlim(0.031, 0.0745); b.set_ylim(0.37, 0.56)
    b.legend(handles=[h_goe, h_poi], loc="lower right", **LEG)
    plabel(b, "(b)")
    save(fig, "eth_fig_sectorstats_sm")


# -------------------------------------------------------------------- sff
def fig_sff():
    import glob
    _DS = lambda f: os.path.join(DATA_DIR, "fibonacci", "eth_fir_data", f)
    L = 26

    def load_untw(L):
        d = np.load(_DS(f"eth_lowmem_L{L}_lam1.25.npz"), allow_pickle=True)
        Wp, Wm = {}, {}
        for k in d.files:
            if k.endswith("W+|E"):
                Wp[k[:-2]] = np.sort(d[k].astype(float))
            elif k.endswith("W-|E"):
                Wm[k[:-2]] = np.sort(d[k].astype(float))
        return Wp, Wm

    def load_tw(L):
        W = {1: {}, 2: {}, 3: {}}
        selfconj = {0, 5 * L // 2}
        for f in glob.glob(_DS(f"eth_lowmem_tw_L{L}_lam1.25_b*.npz")):
            d = np.load(f, allow_pickle=True)
            for k in d.files:
                if k.endswith("|E"):
                    lab = k[:-2]
                    s = int(lab[1]); m = int(lab.split("m")[1])
                    if s == 1 and m in selfconj:
                        continue
                    W[s][lab] = np.sort(d[k].astype(float))
        return W[1], W[2], W[3]

    def unfold(E, deg=8):
        x = np.sort(E); N = np.arange(1, len(x) + 1)
        return np.polyval(np.polyfit(x, N, deg), x)

    def amp(E, t, filt=0.6):
        eps = unfold(E)
        c = eps.mean(); w = filt * (eps.max() - eps.min()) / 2.0
        g = np.exp(-0.5 * ((eps - c) / w) ** 2)
        return g @ np.exp(-1j * np.outer(eps, t)), np.sum(g ** 2)

    def auto_sff(blocks, t, nmin=200):
        As, nm = [], []
        for E in blocks.values():
            if len(E) < nmin:
                continue
            A, nn = amp(E, t); As.append(A); nm.append(nn)
        As = np.array(As)
        return (np.mean(np.abs(As) ** 2, 0) - np.abs(np.mean(As, 0)) ** 2) / np.mean(nm)

    def _match(bA, bB):
        A = list(bA.items()); B = list(bB.items()); used = set(); pairs = []
        for _, Ea in A:
            best, bd = None, np.inf
            for j, (_, Eb) in enumerate(B):
                if j in used:
                    continue
                n = min(len(Ea), len(Eb)); dd = np.mean(np.abs(Ea[:n] - Eb[:n]))
                if dd < bd:
                    bd, best = dd, j
            if best is not None:
                used.add(best); pairs.append((Ea, B[best][1], bd))
        return pairs

    def cross_matched(bA, bB, t, nmin=200):
        AA, BB, nm, ds = [], [], [], []
        for Ea, Eb, dd in _match(bA, bB):
            if len(Ea) < nmin or len(Eb) < nmin:
                continue
            Aa, na = amp(Ea, t); Ab, nb = amp(Eb, t)
            AA.append(Aa); BB.append(Ab); nm.append((na * nb) ** 0.5); ds.append(dd)
        AA = np.array(AA); BB = np.array(BB)
        Kc = (np.mean(np.real(AA * np.conj(BB)), 0)
              - np.real(np.mean(AA, 0) * np.conj(np.mean(BB, 0)))) / np.mean(nm)
        return Kc, np.mean(ds)

    def cross_indep(bA, bB, t, nmin=200):
        Ea = [E for E in bA.values() if len(E) >= nmin]
        Eb = [E for E in bB.values() if len(E) >= nmin]
        n = min(len(Ea), len(Eb))
        AA, BB, nm = [], [], []
        for i in range(n):
            A, na = amp(Ea[i], t); B, nb = amp(Eb[i], t)
            AA.append(A); BB.append(B); nm.append((na * nb) ** 0.5)
        AA = np.array(AA); BB = np.array(BB)
        Kc = (np.mean(np.real(AA * np.conj(BB)), 0)
              - np.real(np.mean(AA, 0) * np.conj(np.mean(BB, 0)))) / np.mean(nm)
        return Kc, n

    def goe(tau):
        tau = np.asarray(tau, float); o = np.empty_like(tau); s = tau <= 1
        o[s] = 2 * tau[s] - tau[s] * np.log(1 + 2 * tau[s])
        b = ~s
        o[b] = 2 - tau[b] * np.log((2 * tau[b] + 1) / (2 * tau[b] - 1))
        return o

    def binavg(x, y, nb=40):
        e = np.linspace(x.min(), x.max(), nb + 1); c = 0.5 * (e[:-1] + e[1:])
        idx = np.clip(np.digitize(x, e) - 1, 0, nb - 1)
        ym = np.array([np.nanmean(y[idx == i]) if np.any(idx == i) else np.nan for i in range(nb)])
        return c, ym

    Wp, Wm = load_untw(L)
    W1, W2, W3 = load_tw(L)
    t = np.linspace(0.05, 6 * np.pi, 420); tau = t / (2 * np.pi); gb = goe(tau)
    CO = {"W+": "#4477aa", "W-": "#ee6677", "W1": "#228833", "W2": "#ccbb44", "W3": "#aa3377"}
    fig, ax = newfig(2.5, left=0.07, wspace=0.22)

    def pl(a, x, y, **kw):
        m = np.isfinite(y)
        return a.plot(x[m], y[m], **kw)

    for lab, bl in [("W+", Wp), ("W-", Wm), ("W1", W1), ("W2", W2), ("W3", W3)]:
        c, K = binavg(tau, auto_sff(bl, t))
        pl(ax[0], c, K, lw=1.0, color=CO[lab], alpha=0.9, label=fr"$W_{{{lab[1]}}}$")
    ax[0].plot(tau, gb, "k--", lw=1.2, label="GOE", zorder=10)
    ax[0].set_xlabel(r"$t/t_H$"); ax[0].set_ylabel(r"$K_c(t)/N_{\rm eff}$")
    ax[0].set_ylim(-0.05, 1.2)
    ax[0].legend(ncol=2, loc="lower right", **LEG)
    plabel(ax[0], "(a)")

    Km1, d1 = cross_matched(Wm, W1, t)
    Km2, d2 = cross_matched(W2, W3, t)
    Ki1, ni1 = cross_indep(Wp, Wm, t)
    Ki2, ni2 = cross_indep(W1, W2, t)
    _, bKm1 = binavg(tau, Km1); _, bKm2 = binavg(tau, Km2)
    _, bKi1 = binavg(tau, Ki1); c, bKi2 = binavg(tau, Ki2)
    floor = gb / np.sqrt(min(ni1, ni2))
    ax[1].fill_between(tau, -floor, floor, color="0.87", lw=0, zorder=0.3,
                       label=r"$\pm K_{\rm GOE}/\sqrt{N_{\rm pairs}}$")
    ax[1].axhline(0, color="gray", lw=0.6, zorder=0.5)
    ax[1].plot(tau, gb, "k--", lw=1.2, label="GOE (auto)", zorder=10)
    pl(ax[1], c, bKm1, lw=1.1, color="#ee6677", label=r"$W_-\times W_1$ (Mat$_2$)", zorder=4)
    pl(ax[1], c, bKm2, lw=1.1, color="#aa3377", label=r"$W_2\times W_3$ ($\Theta$)", zorder=4)
    pl(ax[1], c, bKi1, lw=1.0, color="#4477aa", label=r"$W_+\times W_-$ (indep.)", zorder=5)
    pl(ax[1], c, bKi2, lw=1.0, color="#228833", ls=(0, (4, 2)),
       label=r"$W_1\times W_2$ (indep.)", zorder=6)
    ax[1].set_xlabel(r"$t/t_H$"); ax[1].set_ylabel(r"$K_c^{AB}(t)/N_{\rm eff}$")
    ax[1].set_ylim(-0.4, 1.85)
    ax[1].legend(loc="upper left", ncol=2, bbox_to_anchor=(0.09, 1.0), **LEG)
    plabel(ax[1], "(b)", y=0.15)
    save(fig, "eth_fig_sff_sm")


# ------------------------------------------------------------------- diag
def fig_diag():
    import eth_fig_diagfluct as fdf   # only its functions / cached data (main() not run)
    from matplotlib.ticker import MaxNLocator
    setup_mpl()
    OBS_TEX = fdf.OBS_TEX
    ch, ins = fdf.build_data()

    def resid_panel(ax, data, name, Ls=None):
        Ls = [L for L in (Ls or fdf.LS3) if L in data]
        obar, (lo, hi) = fdf.detrend_ref(data, name)
        for i in range(len(Ls) - 1, -1, -1):
            L = Ls[i]
            x, y = data[L]["E"], data[L][name]
            m = (x >= lo) & (x <= hi)
            ax.plot(x[m], y[m] - obar(x[m]), '.', ms=1.6, alpha=0.5, color=fdf.OKABE[i],
                    label=f"$L={L}$", rasterized=True)
        ax.axhline(0.0, color="0.4", lw=0.6, zorder=0)
        ax.set_xlabel(r"$E_n/L$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
        ax.set_ylabel(rf"$\langle n|{OBS_TEX[name]}|n\rangle-\overline{{{OBS_TEX[name]}}}$")
        h, lab = ax.get_legend_handles_labels()
        order = np.argsort([int(s.split("=")[1].rstrip("$")) for s in lab])
        ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper right",
                  markerscale=4.0, **{**LEG, "handlelength": 1.0, "handletextpad": 0.3})

    fig, ax = newfig(2.5, n=3, left=0.075, wspace=0.42, w=6.85)
    resid_panel(ax[0], ch, "eps")
    resid_panel(ax[1], ch, "c2")
    resid_panel(ax[2], ins, "c2", Ls=[14, 18, 24])
    yl = max(abs(np.array(a.get_ylim())).max() for a in ax)
    for a in ax:
        a.set_ylim(-yl, 1.55 * yl)
    for i, a in enumerate(ax):
        plabel(a, f"({chr(97 + i)})", y=0.05, va="bottom")
    save(fig, "eth_fig_diag_sm")


# ------------------------------------------------------------------ fluct
def fig_fluct():
    R = _load_runs()
    ep = R["ep"]; untw_ch, untw_in, tw_ch = R["untw_ch"], R["untw_in"], R["tw_ch"]
    SEL = ep.SEL

    def fam_pts(rundict, name, sel=None, perL=None):
        D, S = [], []
        for L in sorted(rundict):
            s = perL(L) if perL else sel
            p = ep.pooled(rundict[L], s, name)
            if p:
                D.append(p["Db"]); S.append(p["sigma_d"])
        return np.array(D), np.array(S)

    CHFAM = [("$W_-$", "o", SEL["untw W-"], None, untw_ch),
             ("$W_+$", "s", SEL["untw W+"], None, untw_ch),
             ("$W_1$", "^", None, lambda L: ep.selector("tw s1", L), tw_ch),
             ("$W_2$", "v", None, lambda L: ep.selector("tw s2", L), tw_ch)]
    LAM0 = [("eps", r"$\mathcal{E}$", "firebrick"), ("c2", r"$\mathcal{C}$", "seagreen"),
            ("j", r"$\mathcal{J}$", "darkorange")]
    fig, axf = newfig(2.5, left=0.07, wspace=0.24)
    allD, allS = [], []
    for lab, mk, sel, perL, rd in CHFAM:
        D, S = fam_pts(rd, "c2", sel, perL)
        if len(D):
            axf[0].loglog(D, S, mk, color="steelblue", ms=3.2, mfc="none", mew=0.7,
                          label=f"chaotic {lab}")
            allD += list(D); allS += list(S)
    for name, tex, col in LAM0:
        D, S = fam_pts(untw_in, name, SEL["untw W-"])
        if len(D):
            axf[0].loglog(D, S, 'x', color=col, ms=3.2, mew=0.8, label=rf"$\lambda=0$ {tex}")
    allD, allS = np.array(allD), np.array(allS)
    xr = np.array([allD.min() * 0.8, allD.max() * 1.2])
    axf[0].loglog(xr, 0.30 * xr ** -0.5, 'k--', lw=0.8, label=r"$0.3\,D_b^{-1/2}$")
    axf[0].set_xlabel(r"block dimension $D_b$")
    axf[0].set_ylabel(r"$\Sigma_{\rm d}$")
    axf[0].legend(loc="upper right", ncol=2, **{**LEG, "labelspacing": 0.2, "columnspacing": 0.7})
    _lo0, _hi0 = axf[0].get_ylim()
    axf[0].set_ylim(_lo0, _hi0 * 12)
    plabel(axf[0], "(a)", y=0.05, va="bottom")
    import json
    from collections import defaultdict
    try:
        osc = json.load(open(_D("eth_outlier_scan.json")))
    except FileNotFoundError:
        osc = {}
    pz = defaultdict(lambda: [0, 0.0])
    for key, v in osc.items():
        L, fam, _ = key.split("|")
        pz[(L, fam)][0] = v["N"]
        pz[(L, fam)][1] = max(pz[(L, fam)][1], v["max_z"])
    Nc = np.array([p[0] for p in pz.values()])
    Zc = np.array([p[1] for p in pz.values()])
    if len(Nc):
        axf[1].semilogx(Nc, Zc, 'o', color="steelblue", ms=3.2, mfc="none", mew=0.7,
                        label="chaotic (all sectors/obs)")
    Ng = np.geomspace(0.8 * (Nc.min() if len(Nc) else 1e3), 1.5 * (Nc.max() if len(Nc) else 1e5), 100)
    axf[1].semilogx(Ng, np.sqrt(2 * np.log(Ng)), 'k--', lw=0.8, label=r"Gaussian $\sqrt{2\ln N}$")
    axf[1].set_xlabel(r"pooled sample size $N$")
    axf[1].set_ylabel(r"$\max|z|$")
    axf[1].legend(loc="upper left", bbox_to_anchor=(0.11, 1.0), **LEG)
    plabel(axf[1], "(b)", y=0.05, va="bottom", x=0.975, ha="right")
    save(fig, "eth_fig_fluct_sm")


# ---------------------------------------------------------------- sectors
def fig_sectors():
    R = _load_runs()
    ep = R["ep"]; untw_ch, tw_ch, Lsec = R["untw_ch"], R["tw_ch"], R["Lsec"]
    secser = [(r"$W_-$", ep.SEL["untw W-"], untw_ch[Lsec], "#0072B2", "-"),
              (r"$W_1 = W_-$", ep.selector("tw s1", Lsec), tw_ch[Lsec], "#D55E00", "--"),
              (r"$W_2$", ep.selector("tw s2", Lsec), tw_ch[Lsec], "#009E73", ":"),
              (r"$W_3 = W_2$", ep.selector("tw s3", Lsec), tw_ch[Lsec], "#CC79A7", "-.")]

    def collect(sel, run):
        Es, ds = [], []
        for blab, blk in run.items():
            if sel(blab):
                Es.append(blk["E"] / Lsec); ds.append(blk["c2"]["diag"])
        return (np.concatenate(Es), np.concatenate(ds)) if Es else (None, None)

    fig, axs = plt.subplots(figsize=(4.45, 3.27))
    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.14, top=0.985)
    E0, d0 = collect(secser[0][1], secser[0][2])
    axs.plot(E0, d0, '.', ms=1.2, alpha=0.13, color="0.6", rasterized=True, zorder=0)
    for lab, sel, run, col, ls in secser:
        E, d = collect(sel, run)
        if E is None:
            continue
        edges = np.linspace(np.percentile(E, 2), np.percentile(E, 98), 36)
        idx = np.clip(np.digitize(E, edges) - 1, 0, len(edges) - 2)
        cx, cy = [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() > 15:
                cx.append(E[m].mean()); cy.append(d[m].mean())
        axs.plot(cx, cy, ls, color=col, lw=1.1, label=lab)
    axs.set_xlabel(r"$E_n/L$")
    axs.set_ylabel(r"$\langle n|\mathcal{C}|n\rangle$")
    axs.legend(loc="best", **LEG)
    save(fig, "eth_fig_sectors_sm")


# ---------------------------------------------------------------- offdiag
def fig_offdiag():
    R = _load_runs()
    ep = R["ep"]; untw_ch, untw_in, tw_ch, Lmax_u = R["untw_ch"], R["untw_in"], R["tw_ch"], R["Lmax_u"]
    SEL = ep.SEL
    GOE_GAMMA, GUE_GAMMA = ep.GOE_GAMMA, ep.GUE_GAMMA
    fig, axes = newfig(2.5, left=0.07, wspace=0.24)
    ax = axes[0]
    axin = ax.inset_axes([0.58, 0.58, 0.40, 0.38])
    Lt1 = _fam_Lmax(ep, tw_ch, "tw s1")
    Lt2 = _fam_Lmax(ep, tw_ch, "tw s2")
    for run, sel, col, lab_ in (
            (untw_ch[Lmax_u], SEL["untw W-"], "steelblue", f"$W_-$, $L={Lmax_u}$"),
            (untw_ch[Lmax_u], SEL["untw W+"], "mediumpurple", f"$W_+$, $L={Lmax_u}$"),
            ((tw_ch[Lt1] if Lt1 else None), ep.selector("tw s1", Lt1), "darkorange", f"$W_1$, $L={Lt1}$"),
            ((tw_ch[Lt2] if Lt2 else None), ep.selector("tw s2", Lt2), "seagreen", f"$W_2$, $L={Lt2}$"),
            ((untw_in[max(untw_in)] if untw_in else None), SEL["untw W-"], "firebrick",
             rf"$\lambda=0$, $L={max(untw_in) if untw_in else 0}$")):
        if run is None:
            continue
        om, o2, _ = ep.pooled_pairs(run, sel, "c2")
        if len(om) < 1000:
            continue
        c, g, n = ep.gamma_of_omega(om, o2)
        target = axin if lab_.startswith(r"$\lambda=0$") else ax
        target.semilogx(c, g, '-', color=col, label=lab_, lw=1.0)
    ax.axhline(GOE_GAMMA, color='k', ls='--', lw=0.8, label=r"$\pi/2$ (GOE)")
    ax.axhline(GUE_GAMMA, color='k', ls=':', lw=0.8, label=r"$4/\pi$ (GUE)")
    ax.set_ylim(1.15, 2.05)
    axin.axhline(GOE_GAMMA, color='k', ls='--', lw=0.6)
    axin.text(0.04, 0.95, r"$\lambda=0$", transform=axin.transAxes, fontsize=7, va="top", ha="left")
    axin.tick_params(labelsize=6, pad=1.5, length=2)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\Gamma_{\mathcal{C}}(\omega)$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2,
              **{**LEG, "columnspacing": 0.8})
    plabel(ax, "(a)")
    ax = axes[1]
    for fam, selkey, col, marker, fams in (
            ("$W_-$", "untw W-", "steelblue", "o", untw_ch),
            ("$W_+$", "untw W+", "mediumpurple", "s", untw_ch),
            ("$W_1$", "tw s1", "darkorange", "^", tw_ch),
            ("$W_2$", "tw s2", "seagreen", "v", tw_ch),
            (r"$\lambda=0$", "untw W-", "firebrick", "x", untw_in)):
        Ls, rs, es = [], [], []
        for L in sorted(fams):
            p = ep.pooled(fams[L], ep.selector(selkey, L), "c2")
            if p:
                Ls.append(L); rs.append(p["ratio"][0]); es.append(p["ratio"][1])
        if Ls:
            ax.errorbar(Ls, rs, yerr=es, marker=marker, ms=3.0, color=col, label=fam,
                        lw=0.9, capsize=1.5, elinewidth=0.7, mew=0.8)
    ax.axhline(2, color='k', ls='--', lw=0.8, label="GOE")
    ax.axhline(1, color='k', ls=':', lw=0.8, label="GUE")
    ax.set_yscale("log")
    ax.set_xlabel("$L$")
    ax.set_ylabel(r"$\Sigma^2_{\rm d}/\Sigma^2_{\rm od}$")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 9)
    ax.legend(loc="upper right", ncol=2, **{**LEG, "columnspacing": 0.8, "labelspacing": 0.2})
    plabel(ax, "(b)")
    save(fig, "eth_fig_offdiag_sm")


# ----------------------------------------------------------------- string
def fig_string():
    fd = np.load(_D("eth_string_figdata_L28_r6.npz"))
    L = int(fd["L"])
    fig, axes = newfig(2.5, left=0.07, wspace=0.24)
    ax = axes[0]
    he, hd = fd["hist_edges"], fd["hist_dens"]
    hc = 0.5 * (he[:-1] + he[1:]); dx = np.diff(he)
    ax.bar(hc, hd, width=dx, align="center", color="crimson", alpha=0.55, edgecolor="none",
           label=fr"charged $(+\,{{-}})$, $L={L}$")
    xg = np.linspace(0, he[-1], 400)
    ax.plot(xg, np.sqrt(2 / np.pi) * np.exp(-xg ** 2 / 2), 'k--', lw=0.9,
            label=r"half-normal (GOE), $\Gamma=\pi/2$")
    ax.plot(xg, 2 * xg * np.exp(-xg ** 2), 'k:', lw=0.9, label=r"Rayleigh (GUE), $\Gamma=4/\pi$")
    ax.set_xlabel(r"$|O_{mn}|/{\rm rms}$")
    ax.set_ylabel("pdf")
    ax.set_xlim(0, he[-1] * 1.55)
    ax.legend(loc="center right", **LEG)
    ax.text(0.985, 0.30, r"$\Gamma_{+-}\simeq\pi/2$" + "\n" + "(real-Gaussian)",
            transform=ax.transAxes, fontsize=7, va="top", ha="right")
    plabel(ax, "(a)", x=0.975, ha="right")
    ax = axes[1]
    for chn, col, lab in (("pm", "crimson", r"charged $(+\,{-})$"),
                          ("mm", "steelblue", r"neutral $({-}\,{-})$"),
                          ("pp", "mediumpurple", r"neutral $({+}\,{+})$")):
        c, p = fd[f"cen_{chn}"], fd[f"prof_{chn}"]
        ok = np.isfinite(p)
        ax.loglog(c[ok], p[ok], '-', color=col, label=lab)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$e^{\bar S}\,\overline{|O_{mn}|^2}$")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 4)
    ax.legend(loc="upper right", **LEG)
    plabel(ax, "(b)", y=0.05, va="bottom")
    save(fig, "eth_fig_string_sm")


# --------------------------------------------------------------- wrapping
def fig_wrapping():
    import json
    phi = (1 + np.sqrt(5)) / 2
    fig, ax = plt.subplots(figsize=(4.58, 2.95))
    fig.subplots_adjust(left=0.135, right=0.995, bottom=0.15, top=0.985)
    style = {(16, "interval"): ("o", "#2c6fbb", "full"), (18, "interval"): ("s", "#c0392b", "full"),
             (16, "braid"): ("o", "#2c6fbb", "none"), (18, "braid"): ("s", "#c0392b", "none")}
    floor_vals = []
    for L in (16, 18):
        R = json.load(open(_D(f"csb_dials_L{L}.json")))
        for fam in ("interval", "braid"):
            xs = np.array(sorted(int(l) for l in R[fam]))
            ys = np.array([R[fam][str(l)][0] for l in xs])
            arc = L - xs
            mk, cl, fill = style[(L, fam)]
            ax.plot(arc, ys, mk, ms=3.4, color=cl, mfc=(cl if fill == "full" else "white"), mew=0.8,
                    label=f"{'interval charge' if fam == 'interval' else 'transported pair'}, $L={L}$")
            if fam == "braid":
                floor_vals.extend(ys)
            else:
                floor_vals.extend(ys[arc > 8])
    ax.plot([1], [1 / phi**3], "*", ms=8, mec="k", mew=0.5, color="#f1c40f", zorder=5,
            label=r"$1/\varphi^{3}$")
    fl = np.mean(floor_vals)
    ax.axhspan(0.5 * fl, 2 * fl, color="0.85", alpha=0.5, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"complementary arc $L-\ell$")
    ax.set_ylabel(r"ETH-curve splitting $\Delta_\ell$")
    ax.set_xlim(0.3, 16.3)
    ax.legend(loc="upper right", ncol=1)
    save(fig, "eth_fig_wrapping_sm")


ALL = {"twstr": fig_twstr, "we": fig_we, "f2": fig_f2, "sectorstats": fig_sectorstats,
       "sff": fig_sff, "diag": fig_diag, "fluct": fig_fluct, "sectors": fig_sectors,
       "wrapping": fig_wrapping, "offdiag": fig_offdiag, "string": fig_string}

if __name__ == "__main__":
    which = sys.argv[1:] or list(ALL)
    for w in which:
        setup_mpl()
        ALL[w]()
