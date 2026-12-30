#!/usr/bin/env python3
"""eth_fig_s3_levels.py -- level statistics of the S3 chain at L=12 in one row (Supplemental Material of the Letter).
  python eth_fig_s3_levels.py   OUT_DIR/eth_fig_s3_levels_sm.{pdf,png}
(a) gap-ratio distribution of every sector (central 80% of each block, pooled over the blocks with their multiplicities),
(b),(c) the spectral form factor of the S3 sectors and of sector pairs, from DATA_DIR/sff/eth_sff3_curves.npz."""
import os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "s3"))
import numpy as np
import matplotlib.pyplot as plt
from repo_paths import DATA_DIR
from eth_sff3_three import setup_mpl, LEG, S3C, S3LAB, S3PL, _F, _D
from eth_sff_split import plot_one
from s3clean_paper import SECTORS, ratios, goe_surmise

NB = 25


def r_dist(L=12):
    """Gap ratios of every sector with the multiplicity weights of their blocks (eigenvalues only)."""
    out = {}
    for s in SECTORS:
        z = np.load(os.path.join(DATA_DIR, "s3", "blocks", "L%d" % L, "%s.npz" % s))
        rr, ww = [], []
        for m in json.loads(str(z["__meta"])):
            r = ratios(z[m["id"] + "__evals"])
            rr.append(r); ww.append(np.full(len(r), float(m["mult"])))
        r, w = np.concatenate(rr), np.concatenate(ww)
        out[s] = (r, w, float((w * r).sum() / w.sum()))
    return out


def main():
    setup_mpl()
    z = np.load(_D("eth_sff3_curves.npz")); c = {k: z[k] for k in z.files}
    rd = r_dist()
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(7.0, 2.3))
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.17, top=0.985, wspace=0.30)
    edges = np.linspace(0, 1, NB + 1); cen = 0.5 * (edges[1:] + edges[:-1])
    rr = np.linspace(0, 1, 400)
    for s in S3C:
        r, w, _ = rd[s]
        h, _ = np.histogram(r, bins=edges, weights=w, density=True)
        a.plot(cen, h, lw=1.0, color=S3C[s], alpha=0.9)
    a.plot(rr, goe_surmise(rr), "k--", lw=1.2, zorder=10)
    a.set_xlim(0, 1); a.set_ylim(0, 1.6); a.set_yticks([0, 0.5, 1.0, 1.5])
    a.text(0.03, 0.965, r"(a) $S_3$ chain, $L=12$", transform=a.transAxes, va="top", ha="left", fontsize=8.5)
    a.set_xlabel(r"$r_n$"); a.set_ylabel(r"$P(r)$")
    plot_one(c, "s3", [(s, S3LAB[s], S3C[s]) for s in S3C], S3PL, "(b)", "(c)", None, axes=(b, d))
    fig.savefig(_F("eth_fig_s3_levels_sm.pdf")); fig.savefig(_F("eth_fig_s3_levels_sm.png"), dpi=200)
    print({s: round(rd[s][2], 4) for s in S3C})


if __name__ == "__main__":
    main()
