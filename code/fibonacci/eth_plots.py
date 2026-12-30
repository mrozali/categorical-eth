"""
Figures + pooled statistics for the ETH study (the note, supplementary/note/categorical_eth_note.tex), from the
npz files written by eth_untwisted.py / eth_twisted.py.

Outputs:
  eth_fig_diag.png      -- EEV scatter (diagonal ETH) + integrable contrast
  eth_fig_fluct.png     -- Sigma_d vs block dimension (e^{-S/2} scaling)
  eth_fig_offdiag.png   -- |O_mn| distribution, Gamma(omega), variance ratio
  eth_fig_f2.png        -- |f(Ebar, omega)|^2: L-collapse + sector overlay
  eth_analysis.md       -- pooled numbers quoted in the note

Run from fib_chain/:  python eth_plots.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402

import numpy as np
import glob
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eth_figstyle
# (this script has 5 figures of different sizes; eth_figstyle.apply() is
# called separately immediately before each plt.subplots(), not here)

# --- path shim (reorg): resolve data/figures relative to this file ---
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.join(_HERE, "..", "..", "common", "code")]
_D  = lambda f: _os.path.join(DATA_DIR, "fibonacci", f)
_F  = lambda f: _os.path.join(OUT_DIR, f)
# ---------------------------------------------------------------------

# publication style (paper figures): unrelated rcParams only (title/label/
# font style is the canonical block via eth_figstyle.apply() above)
plt.rcParams.update({
    "axes.linewidth": 1.0, "savefig.bbox": "tight",
})


def savefig_pub(name, dpi=300):
    """Save both PDF (paper) and PNG (quick viewing) with panel labels."""

    _only = _os.environ.get("ETH_PLOTS_ONLY")        # ETH_PLOTS_ONLY: write only the named figure
    if _only and name != _only:
        return
    fig = plt.gcf()
    axes = [a for a in fig.axes if a.get_subplotspec() is not None] \
        if hasattr(fig.axes[0], "get_subplotspec") else fig.axes
    if len(axes) > 1:
        for i, ax in enumerate(axes):
            ax.text(0.02, 0.98, f"({chr(97 + i)})", transform=ax.transAxes,
                    fontsize=12, fontweight="bold", va="top")
    fig.savefig(_F(f"{name}.pdf"))
    fig.savefig(_F(f"{name}.png"), dpi=150)

from eth_lib import sigma2_diag, small_omega_stats, gamma_of_omega, f2_profile

OBS = ("eps", "c2", "j")
OBS_TEX = {"eps": r"$\mathcal{E}$", "c2": r"$\mathcal{C}$",
           "j": r"$\mathcal{J}$"}
GOE_GAMMA, GUE_GAMMA = np.pi / 2, 4 / np.pi


# ------------------------------------------------------------- data access

def load_run(fname):
    """{block_label: {'E':..., obs: {'diag':..., 'om':..., 'o2':..., 'win':...}}}"""
    z = np.load(fname)
    out = {}
    for key in z.files:
        parts = key.split("|")
        lab = parts[0]
        blk = out.setdefault(lab, {})
        if len(parts) == 2 and parts[1] == "E":
            blk["E"] = z[key]
        elif len(parts) == 3:
            blk.setdefault(parts[1], {})[parts[2]] = z[key]
    return out


def runs(pattern):
    out = {}
    for f in sorted(glob.glob(_D(pattern))):
        m = re.match(r".*_L(\d+)_lam([\d.]+)\.npz", f)
        if m:
            out[(int(m.group(1)), float(m.group(2)))] = load_run(f)
    return out


def block_stats(blk, name):
    """(sigma2_d, sigma2_od, gamma, n_pairs, rho, D_b) for one block/obs."""
    E, rec = blk["E"], blk[name]
    lo, hi = rec["win"].astype(int)
    s2d = sigma2_diag(E, rec["diag"], lo, hi)
    span = E[hi - 1] - E[lo]
    s2od, gam, cnt = small_omega_stats(rec["om"], rec["o2"], hi - lo, span)
    rho = (hi - lo) / span if span > 0 else np.nan
    return s2d, s2od, gam, cnt, rho, len(E)


def pooled(run, sel, name):
    """Pool block stats over blocks whose label passes sel(lab)."""
    rows = [block_stats(blk, name) for lab, blk in run.items() if sel(lab)]
    rows = [r for r in rows if np.isfinite(r[0]) and np.isfinite(r[1])]
    if not rows:
        return None
    s2d = np.array([r[0] for r in rows])
    s2od = np.array([r[1] for r in rows])
    ratios = s2d / s2od
    gams = np.array([r[2] for r in rows])
    Db = np.array([r[5] for r in rows])
    return {"ratio": (np.mean(ratios), np.std(ratios) / np.sqrt(len(rows))),
            "gamma": (np.nanmean(gams), np.nanstd(gams) / np.sqrt(len(rows))),
            "sigma_d": np.sqrt(np.mean(s2d)),
            "sigma_od": np.sqrt(np.mean(s2od)),
            "Db": np.mean(Db), "nblocks": len(rows)}


def pooled_pairs(run, sel, name, with_rho=False):
    """Concatenated (omega, |O|^2 [, rho|O|^2]) over selected blocks."""
    oms, o2s, ro2 = [], [], []
    for lab, blk in run.items():
        if not sel(lab):
            continue
        E, rec = blk["E"], blk[name]
        lo, hi = rec["win"].astype(int)
        span = E[hi - 1] - E[lo]
        rho = (hi - lo) / span if span > 0 else np.nan
        oms.append(rec["om"])
        o2s.append(rec["o2"])
        ro2.append(rec["o2"] * rho)
    if not oms:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(oms), np.concatenate(o2s), np.concatenate(ro2)


def selector(fam, L=None):
    """Block selector per family.  For twisted sector (1) the two
    self-conjugate momentum blocks (m = 0 and m = 5L/2) superpose the two
    parity sectors (the sector-(1) resolution of the note); they are
    excluded from pooled matrix-element statistics, mirroring the untwisted
    k != 0, pi choice."""
    if fam == "untw W-":
        return lambda lab: lab.endswith("W-")
    if fam == "untw W+":
        return lambda lab: lab.endswith("W+")
    s = fam[-1]
    if s == "1" and L is not None:
        # exclude self-conjugate blocks (parity superposition) AND keep
        # only m < 5L/2: the +-m twins are exact P_D K copies, so keeping
        # both understates the s.e.m. by sqrt(2) (adversarial-review fix)
        excl = {"s1m0", f"s1m{5 * L // 2}"}
        half = 5 * L // 2
        return lambda lab: (lab.startswith("s1") and lab not in excl
                            and int(lab[3:]) < half)
    return lambda lab: lab.startswith(f"s{s}")


SEL = {
    "untw W-": selector("untw W-"),
    "untw W+": selector("untw W+"),
    "tw s1": selector("tw s1"),
    "tw s2": selector("tw s2"),
    "tw s3": selector("tw s3"),
}


def main():
    untw = runs("eth_untw_L*_lam*.npz")
    tw = runs("eth_tw_L*_lam*.npz")
    # Fir lowmem campaigns (L=26-30 untwisted, L=26-28 twisted), same schema
    from eth_fir_load import fir_untw_runs, fir_tw_runs
    untw.update(fir_untw_runs())
    tw.update(fir_tw_runs())
    untw_ch = {L: r for (L, lam), r in untw.items() if lam == 1.25}
    untw_in = {L: r for (L, lam), r in untw.items() if lam == 0.0}
    tw_ch = {L: r for (L, lam), r in tw.items() if lam == 1.25}
    Lmax_u = max(untw_ch)
    Lmax_t = max(tw_ch) if tw_ch else None

    def fam_Lmax(fams, selkey):
        """Largest L at which the family has any banked blocks (the Fir L=28
        twisted run is sector-2 only, so per-family maxima differ)."""
        for L in sorted(fams, reverse=True):
            if any(selector(selkey, L)(lab) for lab in fams[L]):
                return L
        return None

    # largest L with the COMPLETE twisted family (all three sectors) AND an
    # untwisted partner -- the matched-L sector-comparison size
    Lsec = max((L for L in set(untw_ch) & set(tw_ch)
                if all(any(selector(f"tw s{s}", L)(lab) for lab in tw_ch[L])
                       for s in "123")), default=None)
    report = ["# ETH pooled statistics (auto-generated by eth_plots.py)\n"]

    # ---- Fig 7 (detrended diagonal eye tests): built by eth_fig_diagfluct.py,
    #      which drives fib_eth_lowmem so the lambda=0 contrast has a full L
    #      series (data cached in _diagfluct_cache.npz after the first run).
    if not _os.environ.get("ETH_PLOTS_ONLY"):     # with ETH_PLOTS_ONLY set, skip this step (the diag and fluct figures have their own script)
        import eth_fig_diagfluct
        eth_fig_diagfluct.main()

    # ---- Fig 8: multi-family fluctuation scaling + compensated view ----------
    def fam_pts(rundict, name, sel=None, perL=None):
        D, S = [], []
        for L in sorted(rundict):
            s = perL(L) if perL else sel
            p = pooled(rundict[L], s, name)
            if p:
                D.append(p["Db"]); S.append(p["sigma_d"])
        return np.array(D), np.array(S)

    CHFAM = [("$W_-$", "o", SEL["untw W-"], None, untw_ch),
             ("$W_+$", "s", SEL["untw W+"], None, untw_ch),
             ("$W_1$", "^", None, lambda L: selector("tw s1", L), tw_ch),
             ("$W_2$", "v", None, lambda L: selector("tw s2", L), tw_ch)]
    LAM0 = [("eps", r"$\mathcal{E}$", "firebrick"),
            ("c2", r"$\mathcal{C}$", "seagreen"),
            ("j", r"$\mathcal{J}$", "darkorange")]

    eth_figstyle.apply(figwidth=11.5, frac=1.0)
    fig, axf = plt.subplots(1, 2, figsize=(11.5, 4.6))
    allD, allS = [], []
    for lab, mk, sel, perL, rd in CHFAM:                # chaotic C, all sectors
        D, S = fam_pts(rd, "c2", sel, perL)
        if len(D):
            axf[0].loglog(D, S, mk, color="steelblue", ms=6, mfc="none",
                          label=f"chaotic {lab}")
            allD += list(D); allS += list(S)
    for name, tex, col in LAM0:                          # lambda=0 failure modes
        D, S = fam_pts(untw_in, name, SEL["untw W-"])
        if len(D):
            axf[0].loglog(D, S, 'x', color=col, ms=6, label=rf"$\lambda=0$ {tex}")
    allD, allS = np.array(allD), np.array(allS)
    sl_ch = np.polyfit(np.log(allD), np.log(allS), 1)[0]
    Dc, Sc = fam_pts(untw_in, "c2", SEL["untw W-"])
    sl_in = np.polyfit(np.log(Dc), np.log(Sc), 1)[0] if len(Dc) > 2 else float("nan")
    xr = np.array([allD.min() * 0.8, allD.max() * 1.2])
    axf[0].loglog(xr, 0.30 * xr ** -0.5, 'k--', lw=1.1, label=r"$0.3\,D_b^{-1/2}$")
    axf[0].set_xlabel(r"block dimension $D_b$")
    axf[0].set_ylabel(r"$\Sigma_{\rm d}$")
    axf[0].set_title(r"$\Sigma_{\rm d}$ scaling")
    # data is dense everywhere except the top-right (large D_b): no lambda=0
    # marker extends past D_b~3e3 and the chaotic line has decayed well
    # below there, so that's the one clear corner for the (dense) 8-entry key
    axf[0].legend(loc="upper right", ncol=2, frameon=True, framealpha=1.0,
                  facecolor="white", edgecolor="0.8", markerscale=1.3,
                  handletextpad=0.4, labelspacing=0.28, columnspacing=1.0,
                  borderpad=0.35)
    _lo0, _hi0 = axf[0].get_ylim()        # top headroom: the wide 8-entry key
    axf[0].set_ylim(_lo0, _hi0 * 8)       # sits above the top-left data, not on it
    # (b) sup-norm outlier scan: max|z| vs pooled sample size N, against the
    #     Gaussian extreme-value envelope sqrt(2 ln N).  Chaotic points hug the
    #     envelope from below -- the worst deviation anywhere is just the
    #     statistical extreme of N Gaussian draws, no detached states (strong
    #     ETH in the sup-norm).  Data: eth_outlier_scan.json.
    import json
    from collections import defaultdict
    try:
        osc = json.load(open(_D("eth_outlier_scan.json")))
    except FileNotFoundError:
        osc = {}
    pz = defaultdict(lambda: [0, 0.0])                   # (L,fam) -> [N, max|z|]
    for key, v in osc.items():
        L, fam, _ = key.split("|")
        pz[(L, fam)][0] = v["N"]
        pz[(L, fam)][1] = max(pz[(L, fam)][1], v["max_z"])
    Nc = np.array([p[0] for p in pz.values()])
    Zc = np.array([p[1] for p in pz.values()])
    if len(Nc):
        axf[1].semilogx(Nc, Zc, 'o', color="steelblue", ms=6, mfc="none",
                        label="chaotic (all sectors/obs)")
    Ng = np.geomspace(0.8 * (Nc.min() if len(Nc) else 1e3),
                      1.5 * (Nc.max() if len(Nc) else 1e5), 100)
    axf[1].semilogx(Ng, np.sqrt(2 * np.log(Ng)), 'k--', lw=1.1,
                    label=r"Gaussian $\sqrt{2\ln N}$")
    axf[1].set_xlabel(r"pooled sample size $N$")
    axf[1].set_ylabel(r"$\max|z|$")
    axf[1].set_title(r"sup-norm outlier scan")
    # trend rises monotonically (low N <-> low z), so low-N/high-z (upper
    # left) is the data-free corner; "lower right" used to reach back into
    # the low-N cluster because of the long label text
    axf[1].legend(loc="upper left", frameon=True, framealpha=1.0,
                  facecolor="white", edgecolor="0.8", markerscale=1.3,
                  handletextpad=0.4, labelspacing=0.28, borderpad=0.35)
    plt.tight_layout()
    savefig_pub("eth_fig_fluct")
    plt.close()
    print("wrote eth_fig_fluct.png")

    # ---- Fig (sector-blindness): one ETH curve in every tube sector ---------
    if Lsec is not None:
        secser = [(r"$W_-$", SEL["untw W-"], untw_ch[Lsec], "#0072B2", "-"),
                  (r"$W_1 = W_-$", selector("tw s1", Lsec), tw_ch[Lsec],
                   "#D55E00", "--"),
                  (r"$W_2$", selector("tw s2", Lsec), tw_ch[Lsec],
                   "#009E73", ":"),
                  (r"$W_3 = W_2$", selector("tw s3", Lsec),
                   tw_ch[Lsec], "#CC79A7", "-.")]

        def collect(sel, run):
            Es, ds = [], []
            for blab, blk in run.items():
                if sel(blab):
                    Es.append(blk["E"] / Lsec); ds.append(blk["c2"]["diag"])
            return (np.concatenate(Es), np.concatenate(ds)) if Es else (None, None)

        eth_figstyle.apply(figwidth=6.6, frac=0.62)
        figs, axs = plt.subplots(figsize=(6.6, 4.9))
        E0, d0 = collect(secser[0][1], secser[0][2])       # light ETH band
        axs.plot(E0, d0, '.', ms=1.8, alpha=0.13, color="0.6", rasterized=True,
                 zorder=0)
        for lab, sel, run, col, ls in secser:              # coincident mean curves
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
            axs.plot(cx, cy, ls, color=col, lw=1.9, label=lab)
        axs.set_xlabel(r"$E_n/L$")
        axs.set_ylabel(r"$\langle n|\mathcal{C}|n\rangle$")
        axs.set_title(rf"all sectors ($L={Lsec}$)")
        axs.legend()
        plt.tight_layout()
        savefig_pub("eth_fig_sectors")
        plt.close()
        print("wrote eth_fig_sectors.png")

    # ------------------------------------- fig 3: off-diagonal statistics
    eth_figstyle.apply(figwidth=10, frac=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    # (b) Gamma(omega) per sector (lambda=0 in inset: off the main scale)
    ax = axes[0]
    axin = ax.inset_axes([0.55, 0.55, 0.42, 0.4])
    Lt1 = fam_Lmax(tw_ch, "tw s1")     # per-family maxima: the Fir L=28
    Lt2 = fam_Lmax(tw_ch, "tw s2")     # twisted run banks sector 2 only
    for run, sel, col, lab_ in (
            (untw_ch[Lmax_u], SEL["untw W-"], "steelblue",
             f"$W_-$, $L={Lmax_u}$"),
            (untw_ch[Lmax_u], SEL["untw W+"], "mediumpurple",
             f"$W_+$, $L={Lmax_u}$"),
            ((tw_ch[Lt1] if Lt1 else None), selector("tw s1", Lt1),
             "darkorange", f"$W_1$, $L={Lt1}$"),
            ((tw_ch[Lt2] if Lt2 else None), selector("tw s2", Lt2),
             "seagreen", f"$W_2$, $L={Lt2}$"),
            ((untw_in[max(untw_in)] if untw_in else None), SEL["untw W-"],
             "firebrick", rf"$\lambda=0$, $L={max(untw_in) if untw_in else 0}$"),
    ):
        if run is None:
            continue
        om, o2, _ = pooled_pairs(run, sel, "c2")
        if len(om) < 1000:
            continue
        c, g, n = gamma_of_omega(om, o2)
        target = axin if lab_.startswith(r"$\lambda=0$") else ax
        target.semilogx(c, g, '-', color=col, label=lab_, lw=1.6)
    ax.axhline(GOE_GAMMA, color='k', ls='--', lw=1, label=r"$\pi/2$ (GOE)")
    ax.axhline(GUE_GAMMA, color='k', ls=':', lw=1, label=r"$4/\pi$ (GUE)")
    ax.set_ylim(1.15, 2.05)
    axin.axhline(GOE_GAMMA, color='k', ls='--', lw=0.8)
    axin.set_title(r"$\lambda=0$", fontsize=8)
    axin.tick_params(labelsize=7)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\Gamma_{\mathcal{C}}(\omega)$")
    ax.set_title("Gaussianity / class indicator")
    # the flat converged band sits at y~1.55-1.65 across nearly the full
    # omega range, with low-omega noise on the left and the inset top-right;
    # bottom-center, well below the band, is the one clear strip that avoids
    # all three. 2 columns keeps the box short enough to fit under the band.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2,
              frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.8", columnspacing=1.2,
              handletextpad=0.4, labelspacing=0.28, borderpad=0.35)
    # (c) variance ratio per sector vs L
    ax = axes[1]
    for fam, selkey, col, marker, fams in (
            ("$W_-$", "untw W-", "steelblue", "o", untw_ch),
            ("$W_+$", "untw W+", "mediumpurple", "s", untw_ch),
            ("$W_1$", "tw s1", "darkorange", "^", tw_ch),
            ("$W_2$", "tw s2", "seagreen", "v", tw_ch),
            (r"$\lambda=0$", "untw W-", "firebrick", "x", untw_in)):
        Ls, rs, es = [], [], []
        for L in sorted(fams):
            p = pooled(fams[L], selector(selkey, L), "c2")
            if p:
                Ls.append(L); rs.append(p["ratio"][0]); es.append(p["ratio"][1])
        if Ls:
            ax.errorbar(Ls, rs, yerr=es, marker=marker, color=col, label=fam,
                        lw=1.2, capsize=2)
    ax.axhline(2, color='k', ls='--', lw=1, label="GOE")
    ax.axhline(1, color='k', ls=':', lw=1, label="GUE")
    ax.set_yscale("log")
    ax.set_xlabel("$L$")
    ax.set_ylabel(r"$\Sigma^2_{\rm d}/\Sigma^2_{\rm od}$")
    ax.set_title(r"variance ratio ($\mathcal{C}$)")
    # the lambda=0 curve only reaches out to L=24 (y up to ~500); 2 columns
    # keeps the box short so, with headroom, it clears both that peak and
    # the L=24 point's (x,y) corner
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 9)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.8", columnspacing=1.0,
              handletextpad=0.4, labelspacing=0.22, borderpad=0.3)
    plt.tight_layout()
    savefig_pub("eth_fig_offdiag")
    plt.close()
    print("wrote eth_fig_offdiag.png")

    # ------------------------------------------------ fig 4: f^2 profiles
    eth_figstyle.apply(figwidth=12, frac=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(untw_ch)))
    for c, L in zip(colors, sorted(untw_ch)):
        om, o2, ro2 = pooled_pairs(untw_ch[L], SEL["untw W-"], "c2",
                                   with_rho=True)
        if len(om) < 1000:
            continue
        cen, prof = f2_profile(om, ro2, 1.0)
        ax.loglog(cen, prof, '-', color=c, label=f"$L={L}$", lw=1.6)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\rho_b\,\overline{|\mathcal{C}_{mn}|^2}$")
    ax.set_title(r"$|f_{\mathcal{C}}|^2$, $W_-$")
    # the curves occupy the full omega range at high y (flat hump) decaying
    # only at the right edge; low omega + low y (bottom-left) is the one
    # region none of the L-curves ever visit
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.8", handlelength=1.6,
              handletextpad=0.4, labelspacing=0.22, columnspacing=1.0,
              borderpad=0.3)
    ax = axes[1]
    Lcmp_t = Lsec if Lsec is not None else Lmax_t   # largest COMPLETE twisted L
    Lcmp_u = Lcmp_t  # same physical size for sector comparison
    series = [("$W_-$", untw_ch.get(Lcmp_u), SEL["untw W-"], "steelblue"),
              ("$W_+$", untw_ch.get(Lcmp_u), SEL["untw W+"], "mediumpurple"),
              ("$W_1$", tw_ch.get(Lcmp_t), selector("tw s1", Lcmp_t),
               "darkorange"),
              ("$W_2$", tw_ch.get(Lcmp_t), selector("tw s2", Lcmp_t),
               "seagreen"),
              ("$W_3$", tw_ch.get(Lcmp_t), selector("tw s3", Lcmp_t),
               "olive")]
    for lab_, run, sel, col in series:
        if run is None:
            continue
        om, o2, ro2 = pooled_pairs(run, sel, "c2", with_rho=True)
        if len(om) < 500:
            continue
        cen, prof = f2_profile(om, ro2, 1.0)
        ax.loglog(cen, prof, '-', color=col, label=lab_, lw=1.6)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\rho_b\,\overline{|\mathcal{C}_{mn}|^2}$")
    ax.set_title(rf"sector comparison at $L={Lcmp_t}$")
    ax.legend()
    plt.tight_layout()
    savefig_pub("eth_fig_f2")
    plt.close()
    print("wrote eth_fig_f2.png")

    # -------------------------------------------------------- text report
    for name in OBS:
        report.append(f"\n## observable {name}\n")
        report.append("| family | L | ratio Sd2/Sod2 | Gamma | sigma_d | "
                      "sigma_d*sqrt(Db) | blocks |")
        report.append("|---|---|---|---|---|---|---|")
        for fam, selkey, fams in (("untw W-", "untw W-", untw_ch),
                                  ("untw W+", "untw W+", untw_ch),
                                  ("tw s1", "tw s1", tw_ch),
                                  ("tw s2", "tw s2", tw_ch),
                                  ("tw s3", "tw s3", tw_ch),
                                  ("untw W- lam0", "untw W-", untw_in)):
            for L in sorted(fams):
                p = pooled(fams[L], selector(selkey, L), name)
                if not p:
                    continue
                if p['ratio'][0] > 1e6:      # conserved: off-diag = noise
                    ratio_str = "inf (conserved)"
                else:
                    ratio_str = f"{p['ratio'][0]:.3f} +- {p['ratio'][1]:.3f}"
                report.append(
                    f"| {fam} | {L} | {ratio_str} "
                    f"| {p['gamma'][0]:.4f} +- {p['gamma'][1]:.4f} "
                    f"| {p['sigma_d']:.2e} | "
                    f"{p['sigma_d']*np.sqrt(p['Db']):.3f} | {p['nblocks']} |")
    with open(_F("eth_analysis.md"), "w") as fh:
        fh.write("\n".join(report) + "\n")
    print("wrote eth_analysis.md")


if __name__ == "__main__":
    main()
