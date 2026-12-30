#!/usr/bin/env python3
"""eth_sff_split.py -- per-chain spectral form factor figures, two panels each: K(t) of the sectors and K_ab(t) of the sector pairs.
  python eth_sff_split.py [--plot]   OUT_DIR/eth_fig_sff_{s3,fib}_sm.{pdf,png} from DATA_DIR/sff/eth_sff3_curves.npz
plot_one() is also used by eth_fig_s3_levels.py. Colors, labels and the estimator are those of eth_sff3_three.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from eth_sff3_three import setup_mpl, LEG, S3C, S3LAB, S3PL, CO, FBLAB, FBPL, _F, _D


def plot_one(c, ch, secs, pls, lab1, lab2, fname, ncol_a=2, loc_a="lower right", loc_b="center right", anchor_b=(0.985, 0.40), ncol_b=1,
             axes=None):
    """Two panels, K(t) of the sectors and K_ab(t) of the pairs. With axes=(a, b) draws into them and does not save."""
    tau = c["tau"]; gb = c["goe"]
    if axes is None:
        setup_mpl()
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), sharex=True)
        fig.subplots_adjust(left=0.07, right=0.995, bottom=0.17, top=0.985, wspace=0.25)
    else:
        a, b = axes

    def pl(ax, y, **kw):
        m = np.isfinite(y); ax.plot(tau[m], y[m], **kw)
    for s, l, col in secs:
        pl(a, c[f"{ch}/auto/{s}"], lw=1.0, color=col, alpha=0.9, label=l)
    a.plot(tau, gb, "k--", lw=1.2, zorder=10)
    a.set_ylim(-0.12, 1.3); a.set_xlim(0, 3); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.text(0.03, 0.965, lab1, transform=a.transAxes, va="top", ha="left", fontsize=8.5)
    a.legend(loc=loc_a, ncol=ncol_a, **LEG)
    keys = [k for k in pls if f"{ch}/cross/{k}" in c]
    dist = [k for k in keys if not pls[k][2]]
    fl = np.nanmax([c[f"{ch}/sem/{k}"] for k in dist], 0)
    b.fill_between(tau, -2 * fl, 2 * fl, color="0.82", lw=0, zorder=0.3)
    b.axhline(0, color="gray", lw=0.6, zorder=0.5)
    b.plot(tau, gb, "k--", lw=1.2, zorder=10)
    for k in keys:
        l, col, idn = pls[k]
        pl(b, c[f"{ch}/cross/{k}"], lw=1.2 if idn else 0.8, color=col, label=l, zorder=4 if idn else 5)
    b.set_ylim(-0.12, 1.3); b.set_xlim(0, 3); b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.text(0.03, 0.965, lab2, transform=b.transAxes, va="top", ha="left", fontsize=8.5)
    b.legend(loc=loc_b, bbox_to_anchor=anchor_b, ncol=ncol_b, **LEG)
    a.set_xlabel(r"$t/t_H$"); b.set_xlabel(r"$t/t_H$")
    a.set_ylabel(r"$K(t)$"); b.set_ylabel(r"$K_{ab}(t)$")
    if axes is None:
        fig.savefig(_F(fname + ".pdf")); fig.savefig(_F(fname + ".png"), dpi=200)
        plt.close(fig)


def do_plot(**kw):
    z = np.load(_D("eth_sff3_curves.npz")); c = {k: z[k] for k in z.files}
    plot_one(c, "fib", [(s, FBLAB[s], CO[s]) for s in CO], FBPL, r"(a) Fibonacci chain, $L=26$", "(b)",
             "eth_fig_sff_fib_sm", **kw.get("fib", {}))


if __name__ == "__main__":
    do_plot()
