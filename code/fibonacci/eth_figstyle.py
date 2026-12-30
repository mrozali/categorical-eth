"""
Shared matplotlib title/axis-label style for the figure scripts of the paper,
standardized to match the sectors figure (eth_fig_sectors.pdf): serif/CM fonts, bold
titles, bold axis labels.

The font sizes are additionally SCALED so that titles/labels/ticks render at a
UNIFORM on-page size in the compiled paper, regardless of a figure's `figsize`
and its \\includegraphics width. A figure of width `figwidth` inches shown at
`frac*\\textwidth` is scaled on the page by (frac*textwidth)/figwidth; we
pre-multiply the source font sizes by the inverse so every figure hits the same
on-page size (`target_label` pt for axis labels).

Usage (right after `matplotlib.use("Agg")` / the pyplot import, before any
figure is created), passing the figure's width in inches and its includegraphics
fraction:

    import eth_figstyle
    eth_figstyle.apply(figwidth=12, frac=1.0)      # a \\textwidth figure, figsize width 12
    eth_figstyle.apply(figwidth=6.6, frac=0.62)    # a 0.62\\textwidth figure

For a multi-figure script whose figures differ in size, call apply(...) again
before each figure. Scripts may still set unrelated rcParams afterward
(lines.linewidth, axes.linewidth, savefig.bbox) as long as they don't re-set the
title/label/font/tick sizes below (and do not call tick_params(labelsize=...) on
the main axes, which would override the scaled tick size).
"""

import matplotlib.pyplot as plt

TEXTWIDTH_IN = 6.5     # \textwidth of the paper (article, margin=1in): 469.75pt
TARGET_LABEL = 11.0    # desired ON-PAGE axis-label size (pt), uniform across figures

# base (unscaled) sizes, in the ratio the sectors figure uses
_BASE = {"title": 13.0, "label": 14.0, "legend": 10.5, "tick": 12.0, "font": 13.0}


def apply(figwidth=TEXTWIDTH_IN, frac=1.0, target_label=TARGET_LABEL):
    display_in = frac * TEXTWIDTH_IN
    s = (target_label / _BASE["label"]) * figwidth / display_in
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.size": _BASE["font"] * s,
        "axes.titlesize": _BASE["title"] * s, "axes.titleweight": "bold",
        "axes.labelsize": _BASE["label"] * s, "axes.labelweight": "bold",
        "legend.fontsize": _BASE["legend"] * s,
        "xtick.labelsize": _BASE["tick"] * s, "ytick.labelsize": _BASE["tick"] * s,
    })
