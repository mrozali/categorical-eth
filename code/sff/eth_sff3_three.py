#!/usr/bin/env python
"""eth_sff3_three.py -- in-sector and cross-sector connected SFF for the S3 (L=12), type-III (L=22)
and Fibonacci (L=26) chains, from spectra on disk.

Usage:  python eth_sff3_three.py            compute curves, numbers, figure from the block data (writes to OUT_DIR)
        python eth_sff3_three.py --plot-only   redraw the figure from DATA_DIR/sff/eth_sff3_curves.npz

Estimator (fixed): polynomial unfolding (degree 12, central 90%) of a reference block, Gaussian windows
(w = 100 levels, centres spaced 3w, symmetric about N/2, restricted to [0.1N+2w, 0.9N-2w], cut at 4w),
Z_j(t) = sum g_j exp(-i (eps - c_j) t).  Energies outside the fitted
range (central 90%) are clipped to its ends before the polynomial is applied (the extrapolated polynomial is
non-monotonic and would fold edge levels into the windows).  Cross pairs use the unfolding map and window centres of block a for
both spectra.  Statistical errors are the standard errors of the bin averages over the members (windows),
which include the correlation between neighbouring time points that the estimate K_GOE/sqrt(2 M n_t)
leaves out.  Blocks of a sector with identical spectra (mirror copies) are counted once.
Output (OUT_DIR of code/repo_paths.py): eth_sff3_curves.npz, eth_sff3_numbers.json, eth_fig_sff3_sm.{pdf,png}.
"""
import os, sys, glob, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
_F = lambda f: os.path.join(OUT_DIR, f)                    # generated files
_D = lambda f: os.path.join(DATA_DIR, "sff", f)           # stored curves

# ------------------------------------------------------------------ parameters
DEG, FRAC, WID, SPACE_W, TRUNC_W = 12, 0.05, 100, 3, 4
NT, TMIN, TMAXPI = 900, 0.05, 6.0
NBIN, TAUMAX = 40, 3.0
PARAMS = dict(poly_degree=DEG, fit_fraction="central 90% (indices 5%-95%)", window_sigma_levels=WID,
              centre_spacing_in_w=SPACE_W, truncation_in_w=TRUNC_W,
              centre_range="[0.1N+2w, 0.9N-2w] symmetric about N/2",
              t_grid="linspace(0.05, 6 pi, %d)" % NT, tau="t/(2 pi)", n_bins=NBIN, bin_range="tau in [0, 3]",
              floor="K_GOE/sqrt(2 M n_t)", sem="std over members of the bin average / sqrt(M)")

S3_DIR = os.path.join(DATA_DIR, "s3", "blocks", "L12")
T3_FILE = os.path.join(DATA_DIR, "typeIII", "blocks", "L22", "spectra.npz")
PARTNERS = os.path.join(DATA_DIR, "s3", "results", "partners_L12.json")
FIB_DIR = os.path.join(DATA_DIR, "fibonacci", "eth_fir_data")


# ------------------------------------------------------------------ plotting style (copied from eth_fig_sm.py)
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


LEG = dict(frameon=True, framealpha=1.0, facecolor="white", edgecolor="0.85",
           handlelength=1.8, handletextpad=0.4, labelspacing=0.25,
           columnspacing=0.9, borderpad=0.3, fancybox=False)


# ------------------------------------------------------------------ GOE and binning
def goe(tau):
    tau = np.asarray(tau, float)
    o = np.empty_like(tau)
    s = tau <= 1
    o[s] = 2 * tau[s] - tau[s] * np.log(1 + 2 * tau[s])
    b = ~s
    o[b] = 2 - tau[b] * np.log((2 * tau[b] + 1) / (2 * tau[b] - 1))
    return o


T = np.linspace(TMIN, TMAXPI * np.pi, NT)
TAU = T / (2 * np.pi)
EDGES = np.linspace(0.0, TAUMAX, NBIN + 1)
BC = 0.5 * (EDGES[:-1] + EDGES[1:])
BIDX = np.clip(np.digitize(TAU, EDGES) - 1, 0, NBIN - 1)
NTB = np.array([np.sum(BIDX == i) for i in range(NBIN)])


def binavg(y):
    return np.array([np.nanmean(y[BIDX == i]) if np.any(BIDX == i) else np.nan for i in range(NBIN)])


# ------------------------------------------------------------------ estimator
def unfold_map(E):
    """Return function eps(E) from the degree-12 fit of the staircase of block E (central 90%)."""
    x = np.sort(E)
    N = len(x)
    n = np.arange(1, N + 1)
    m, s = x.mean(), x.std()
    lo, hi = int(FRAC * N), int((1 - FRAC) * N)
    co = np.polyfit((x[lo:hi] - m) / s, n[lo:hi], DEG)
    xlo, xhi = (x[lo] - m) / s, (x[hi - 1] - m) / s

    # energies outside the fitted range are clipped to its ends: the degree-12 polynomial extrapolates
    # non-monotonically there and would fold edge levels back into the window region
    return lambda e: np.polyval(co, np.clip((np.asarray(e, float) - m) / s, xlo, xhi))


def centres(N):
    w = WID
    half = 0.4 * N - 2 * w
    if half < 0:
        return np.array([])
    mmax = int(np.floor(half / (SPACE_W * w)))
    return N / 2 + SPACE_W * w * np.arange(-mmax, mmax + 1)


def amplitudes(eps, cs):
    """Z_j(t), norm_j for window centres cs.  eps sorted ascending."""
    Z = np.empty((len(cs), NT), complex)
    nm = np.empty(len(cs))
    for j, c in enumerate(cs):
        lo, hi = np.searchsorted(eps, [c - TRUNC_W * WID, c + TRUNC_W * WID])
        d = eps[lo:hi] - c
        g = np.exp(-d ** 2 / (2.0 * WID ** 2))
        Z[j] = g @ np.exp(-1j * np.outer(d, T))
        nm[j] = np.sum(g ** 2)
    return Z, nm


def member_bins(P, norm):
    """P[j, t]: product of the two amplitudes of member j.  Returns the bin averages per member, x[j, bin]."""
    return np.stack([P[:, BIDX == i].mean(1) if np.any(BIDX == i) else np.full(len(P), np.nan)
                     for i in range(NBIN)], 1) / norm


def auto_curve(blocks):
    """blocks: list of energy arrays.  Returns (K(t), n_blocks_used, n_members, member bin averages)."""
    Zs, nms, nb = [], [], 0
    for E in blocks:
        Es = np.sort(E)
        cs = centres(len(Es))
        if len(cs) == 0:
            continue
        Z, nm = amplitudes(unfold_map(Es)(Es), cs)
        Zs.append(Z); nms.append(nm); nb += 1
    Z = np.concatenate(Zs); nm = np.concatenate(nms)
    K = (np.mean(np.abs(Z) ** 2, 0) - np.abs(np.mean(Z, 0)) ** 2) / np.mean(nm)
    return K, nb, len(nm), member_bins(np.abs(Z) ** 2, np.mean(nm))


def cross_curve(pairs):
    """pairs: list of (Ea, Eb).  Common map and centres from block a."""
    Za, Zb, nm = [], [], []
    nb = 0
    for Ea, Eb in pairs:
        Ea = np.sort(Ea); Eb = np.sort(Eb)
        cs = centres(len(Ea))
        if len(cs) == 0:
            continue
        f = unfold_map(Ea)
        A, na = amplitudes(f(Ea), cs)
        B, nbb = amplitudes(np.sort(f(Eb)), cs)
        Za.append(A); Zb.append(B); nm.append(np.sqrt(na * nbb)); nb += 1
    A = np.concatenate(Za); B = np.concatenate(Zb); nm = np.concatenate(nm)
    K = (np.mean(np.real(A * np.conj(B)), 0) - np.real(np.mean(A, 0) * np.conj(np.mean(B, 0)))) / np.mean(nm)
    return K, nb, len(nm), member_bins(np.real(A * np.conj(B)), np.mean(nm))


def sem(x):
    """Standard error of the bin averages from the scatter over members."""
    return np.nanstd(x, 0, ddof=1) / np.sqrt(len(x))


def unique_blocks(blocks, tol=1e-9):
    """Drop blocks whose spectrum repeats an earlier one (mirror copies).  blocks: dict id -> sorted evals."""
    out = {}
    for k, E in blocks.items():
        if not any(len(E) == len(F) and np.abs(E - F).max() < tol for F in out.values()):
            out[k] = E
    return out


# ------------------------------------------------------------------ loaders
def load_s3(sector):
    """dict blockid -> sorted evals, in file (meta) order."""
    z = np.load(os.path.join(S3_DIR, sector + ".npz"))
    return {k[:-7]: np.sort(z[k]) for k in z.files if k.endswith("__evals")}


def s3_group(blocks):
    """momentum index n -> list of block ids in order."""
    g = {}
    for b in blocks:
        n = int(re.match(r".*_n(\d+)", b).group(1))
        g.setdefault(n, []).append(b)
    return g


def s3_distinct_pairs(A, B):
    ga, gb = s3_group(A), s3_group(B)
    out = []
    for n in sorted(ga):
        if n in gb:
            for ia, ib in zip(ga[n], gb[n]):
                out.append((A[ia], B[ib], ia, ib))
    return out


def load_t3():
    z = np.load(T3_FILE)
    return {k: np.sort(z[k].astype(float)) for k in ("A", "B", "C", "Am")}


def load_untw(L):
    d = np.load(os.path.join(FIB_DIR, f"eth_lowmem_L{L}_lam1.25.npz"), allow_pickle=True)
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
    for f in glob.glob(os.path.join(FIB_DIR, f"eth_lowmem_tw_L{L}_lam1.25_b*.npz")):
        d = np.load(f, allow_pickle=True)
        for k in d.files:
            if k.endswith("|E"):
                lab = k[:-2]
                s = int(lab[1]); m = int(lab.split("m")[1])
                if s == 1 and m in selfconj:
                    continue
                W[s][lab] = np.sort(d[k].astype(float))
    return W[1], W[2], W[3]


def fib_match(bA, bB):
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
            used.add(best); pairs.append((Ea, B[best][1]))
    return pairs


def fib_indep(bA, bB):
    Ea = list(bA.values()); Eb = list(bB.values())
    n = min(len(Ea), len(Eb))
    return list(zip(Ea[:n], Eb[:n]))


def max_dE(pairs):
    return float(max(np.max(np.abs(a - b)) for a, b in pairs))


# ------------------------------------------------------------------ curve computation
S3_SECT = ["e1", "esgn", "e2", "tp", "tm", "c1", "cxi"]
S3_ALL = S3_SECT + ["e2b", "cxi2"]
S3_IDENT = [("e2", "e2b"), ("cxi", "cxi2")]
S3_DIST = [("e1", "esgn"), ("e2", "c1"), ("tp", "tm"), ("c1", "cxi")]
T3_IDENT = [("A", "Am")]
T3_DIST = [("A", "B"), ("A", "C"), ("B", "C")]
FIB_IDENT = [("W-", "W1"), ("W2", "W3")]
FIB_DIST = [("W+", "W-"), ("W1", "W2")]


def compute():
    curves = dict(tau=BC, goe=goe(BC), n_t=NTB)
    info = {"auto": {}, "ident": {}, "dist": {}}

    ramp = (BC > 0.1) & (BC < 0.8)

    def add_auto(chain, name, blocks):
        K, nb, M, x = auto_curve(blocks)
        curves[f"{chain}/auto/{name}"] = binavg(K)
        curves[f"{chain}/autosem/{name}"] = sem(x)
        info["auto"][f"{chain}/{name}"] = dict(n_blocks_listed=len(blocks), n_blocks_used=nb, members=M)
        print(f"{chain}/auto/{name}: blocks {nb}/{len(blocks)} members {M}", flush=True)

    def add_cross(chain, name_ab, pairs, ident, extra=None):
        name = "x".join(name_ab)
        K, nb, M, x = cross_curve(pairs)
        key = f"{chain}/cross/{name}"
        curves[key] = binavg(K)
        gb = goe(BC)
        curves[f"{chain}/floor/{name}"] = gb / np.sqrt(2.0 * M * NTB)
        curves[f"{chain}/sem/{name}"] = sem(x)
        curves[f"{chain}/M/{name}"] = np.array(M)
        xr = np.nanmean(x[:, ramp], 1)               # ramp-window average per member
        rec = dict(a=name_ab[0], b=name_ab[1], n_pairs_listed=len(pairs), n_pairs_used=nb, members=M,
                   sem_of_ramp_mean=float(np.std(xr, ddof=1) / np.sqrt(len(xr))))
        if ident:
            rec["max_dE_pairs_used"] = max_dE(pairs)
        if extra:
            rec.update(extra)
        info["ident" if ident else "dist"][f"{chain}/{name}"] = rec
        print(f"{key}: pairs {nb}/{len(pairs)} members {M}", flush=True)

    # --- S3
    have = {s: os.path.exists(os.path.join(S3_DIR, s + ".npz")) for s in S3_ALL}
    S3 = {s: load_s3(s) for s in S3_ALL if have[s]}
    for s in S3:
        add_auto("s3", s, list(S3[s].values()))
    part = json.load(open(PARTNERS)) if os.path.exists(PARTNERS) else {}
    for a, b in S3_IDENT:
        if b not in S3:
            continue
        pr = []
        for bid in S3[b]:
            pid = part[bid]["partner"]
            assert pid in S3[a] and len(S3[a][pid]) == len(S3[b][bid]), (bid, pid)
            pr.append((S3[a][pid], S3[b][bid]))
        add_cross("s3", (a, b), pr, True)
    for a, b in S3_DIST:
        pr = [(ea, eb) for ea, eb, _, _ in s3_distinct_pairs(S3[a], S3[b])]
        add_cross("s3", (a, b), pr, False)
    # --- type III
    T3 = load_t3()
    for k in ("A", "B", "C", "Am"):
        add_auto("t3", k, [T3[k]])
    for a, b in T3_IDENT:
        add_cross("t3", (a, b), [(T3[a], T3[b])], True)
    for a, b in T3_DIST:
        add_cross("t3", (a, b), [(T3[a], T3[b])], False)
    # --- Fibonacci
    L = 26
    Wp, Wm = load_untw(L)
    W1, W2, W3 = load_tw(L)
    FB = {k: unique_blocks(v) for k, v in {"W+": Wp, "W-": Wm, "W1": W1, "W2": W2, "W3": W3}.items()}
    for k, bl in FB.items():
        add_auto("fib", k, list(bl.values()))
    for a, b in FIB_IDENT:
        pr = fib_match(FB[a], FB[b])
        assert all(len(x) == len(y) for x, y in pr), "matched Fibonacci blocks differ in length"
        add_cross("fib", (a, b), pr, True)
    for a, b in FIB_DIST:
        add_cross("fib", (a, b), fib_indep(FB[a], FB[b]), False)
    # --- a block that still contains two sectors: the two parity blocks A and B of the type-III chain merged
    AB = np.sort(np.concatenate([T3["A"], T3["B"]]))
    K, _, M, x = auto_curve([AB])
    fa, fb = len(T3["A"]) / len(AB), len(T3["B"]) / len(AB)
    curves["t3/merged/A+B"] = binavg(K)
    curves["t3/mergedsem/A+B"] = sem(x)
    curves["t3/mergedpred/A+B"] = fa * goe(BC / fa) + fb * goe(BC / fb)
    info["merged"] = {"t3/A+B": dict(members=M)}
    return curves, info


def numbers(curves, info):
    gb = curves["goe"]; tau = curves["tau"]
    far = (tau > 0.1) & (tau < 3.0)
    near = tau < 0.1
    ramp = (tau > 0.1) & (tau < 0.8)

    def dev(K):
        d = K - gb
        f = lambda m: dict(max=float(np.nanmax(np.abs(d[m]))), rms=float(np.sqrt(np.nanmean(d[m] ** 2))))
        return dict(dev_0p1_to_3=f(far), dev_below_0p1=f(near))

    out = dict(params=PARAMS, goe_mean_ramp_0p1_0p8=float(gb[ramp].mean()),
               bin_centres_below_0p1=[float(x) for x in tau[near]], auto={}, identified={}, distinct={})
    for k, rec in info["auto"].items():
        ch, nm = k.split("/")
        r = (curves[f"{ch}/auto/{nm}"] - gb) / curves[f"{ch}/autosem/{nm}"]
        out["auto"][k] = {**rec, **dev(curves[f"{ch}/auto/{nm}"]),
                          "max_abs_dev_over_sem_0p1_3": float(np.nanmax(np.abs(r[far]))),
                          "chi2_per_bin_sem_0p1_3": float(np.nanmean(r[far] ** 2)),
                          "max_sem_0p1_3": float(np.nanmax(curves[f"{ch}/autosem/{nm}"][far]))}
    for k, rec in info["ident"].items():
        ch, nm = k.split("/")
        out["identified"][k] = {**rec, **dev(curves[f"{ch}/cross/{nm}"])}
    for k, rec in info["dist"].items():
        ch, nm = k.split("/")
        K = curves[f"{ch}/cross/{nm}"]; sg = curves[f"{ch}/floor/{nm}"]
        r = K / sg
        out["distinct"][k] = {**rec, "mean_K_ramp": float(np.nanmean(K[ramp])),
                              "rms_K_ramp": float(np.sqrt(np.nanmean(K[ramp] ** 2))),
                              "mean_floor_ramp": float(np.nanmean(sg[ramp])),
                              "max_abs_K_over_sigma_0p1_3": float(np.nanmax(np.abs(r[far]))),
                              "chi2_per_bin_0p1_3": float(np.nanmean(r[far] ** 2)),
                              "mean_sem_ramp": float(np.nanmean(curves[f"{ch}/sem/{nm}"][ramp])),
                              "max_abs_K_over_sem_0p1_3": float(np.nanmax(np.abs((K / curves[f"{ch}/sem/{nm}"])[far]))),
                              "chi2_per_bin_sem_0p1_3": float(np.nanmean((K / curves[f"{ch}/sem/{nm}"])[far] ** 2))}
    # identified pair vs corresponding auto curve (rounding check)
    for k in out["identified"]:
        ch, nm = k.split("/"); a = out["identified"][k]["a"]
        out["identified"][k]["max_abs_minus_auto_of_a"] = float(np.nanmax(np.abs(curves[f"{ch}/cross/{nm}"]
                                                                                     - curves[f"{ch}/auto/{a}"])))
    Km, pred = curves["t3/merged/A+B"], curves["t3/mergedpred/A+B"]
    i = int(np.argmin(np.abs(tau - 0.5)))
    out["merged"] = {"t3/A+B": {**info["merged"]["t3/A+B"],
                                "max_abs_minus_two_block_curve_0p1_3": float(np.nanmax(np.abs((Km - pred)[far]))),
                                "max_abs_minus_goe_0p1_3": float(np.nanmax(np.abs((Km - gb)[far]))),
                                "tau_near_half": float(tau[i]), "K_near_half": float(Km[i]),
                                "goe_near_half": float(gb[i]), "two_block_near_half": float(pred[i])}}
    return out


# ------------------------------------------------------------------ plotting
CO = {"W+": "#4477aa", "W-": "#ee6677", "W1": "#228833", "W2": "#ccbb44", "W3": "#aa3377"}
S3C = {"e1": "#4477aa", "esgn": "#66ccee", "e2": "#228833", "tp": "#ccbb44", "tm": "#ee6677",
       "c1": "#aa3377", "cxi": "#555555"}
S3LAB = {"e1": r"$(e,\mathbf{1})$", "esgn": r"$(e,\mathrm{sgn})$", "e2": r"$(e,\mathbf{2})$",
         "tp": r"$(t,+)$", "tm": r"$(t,-)$", "c1": r"$(c,1)$", "cxi": r"$(c,\xi)$"}
S3PL = {"e2xe2b": (r"$(e,\mathbf{2})$ components", "#228833", True),
        "cxixcxi2": (r"$(c,\xi)\times(c,\xi^2)$", "#aa3377", True),
        "e1xesgn": (r"$(e,\mathbf{1})\times(e,\mathrm{sgn})$", "#4477aa", False),
        "e2xc1": (r"$(e,\mathbf{2})\times(c,1)$", "#ee6677", False),
        "tpxtm": (r"$(t,+)\times(t,-)$", "#ccbb44", False),
        "c1xcxi": (r"$(c,1)\times(c,\xi)$", "#66ccee", False)}
T3C = {"A": "#4477aa", "B": "#ee6677", "C": "#228833"}
T3LAB = {"A": r"$\epsilon=+$, $k=0$, even", "B": r"$\epsilon=+$, $k=0$, odd", "C": r"$\epsilon=-$, $k=\pi$, even"}
T3PL = {"AxAm": (r"$\eta_{\rm odd}=+\,\times\,\eta_{\rm odd}=-$", "#aa3377", True),
        "AxB": (r"even$\,\times\,$odd parity", "#4477aa", False),
        "AxC": (r"$\epsilon=+\,\times\,\epsilon=-$", "#ee6677", False)}
FBLAB = {"W+": r"$W_+$", "W-": r"$W_-$", "W1": r"$W_1$", "W2": r"$W_2$", "W3": r"$W_3$"}
FBPL = {"W-xW1": (r"$W_-\times W_1$", "#ee6677", True), "W2xW3": (r"$W_2\times W_3$", "#aa3377", True),
        "W+xW-": (r"$W_+\times W_-$", "#4477aa", False), "W1xW2": (r"$W_1\times W_2$", "#228833", False)}


def plot(curves, fname="eth_fig_sff3_sm"):
    setup_mpl()
    c = curves
    tau = c["tau"]; gb = c["goe"]
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.7), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.115, top=0.985, wspace=0.17, hspace=0.07)

    def pl(a, y, **kw):
        m = np.isfinite(y)
        a.plot(tau[m], y[m], **kw)

    cfg = [("s3", [(s, S3LAB[s], S3C[s]) for s in S3C], S3PL, r"(a) $S_3$ chain, $L=12$", "(d)"),
           ("t3", [(s, T3LAB[s], T3C[s]) for s in T3C], T3PL, r"(b) type-III chain, $L=22$", "(e)"),
           ("fib", [(s, FBLAB[s], CO[s]) for s in CO], FBPL, r"(c) Fibonacci chain, $L=26$", "(f)")]
    for j, (ch, secs, pls, lab1, lab2) in enumerate(cfg):
        a = ax[0, j]
        for s, l, col in secs:
            pl(a, c[f"{ch}/auto/{s}"], lw=1.0, color=col, alpha=0.9, label=l)
        a.plot(tau, gb, "k--", lw=1.2, zorder=10)
        a.set_ylim(-0.12, 1.3); a.set_xlim(0, 3)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a.text(0.03, 0.965, lab1, transform=a.transAxes, va="top", ha="left", fontsize=8.5)
        a.legend(loc="lower right", ncol=1 if ch == "t3" else 2, **LEG)
        b = ax[1, j]
        keys = [k for k in pls if f"{ch}/cross/{k}" in c]
        dist = [k for k in keys if not pls[k][2]]
        fl = np.nanmax([c[f"{ch}/sem/{k}"] for k in dist], 0)      # largest standard error among the pairs shown
        b.fill_between(tau, -2 * fl, 2 * fl, color="0.82", lw=0, zorder=0.3)
        b.axhline(0, color="gray", lw=0.6, zorder=0.5)
        b.plot(tau, gb, "k--", lw=1.2, zorder=10)
        for k in keys:
            l, col, idn = pls[k]
            pl(b, c[f"{ch}/cross/{k}"], lw=1.2 if idn else 0.8, color=col, label=l, zorder=4 if idn else 5)
        b.set_ylim(-0.12, 1.3); b.set_xlim(0, 3)
        b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        b.text(0.03, 0.965, lab2, transform=b.transAxes, va="top", ha="left", fontsize=8.5)
        b.set_xlabel(r"$t/t_H$")
        b.legend(loc="center right", bbox_to_anchor=(0.985, 0.40), ncol=1, **LEG)
        if j > 0:
            a.tick_params(labelleft=False); b.tick_params(labelleft=False)
    ax[0, 0].set_ylabel(r"$K(t)$"); ax[1, 0].set_ylabel(r"$K_{ab}(t)$")
    fig.savefig(_F(fname + ".pdf"))
    fig.savefig(_F(fname + ".png"), dpi=200)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        z = np.load(_D("eth_sff3_curves.npz"))
        plot({k: z[k] for k in z.files})
    else:
        curves, info = compute()
        np.savez(_F("eth_sff3_curves.npz"), **curves)
        num = numbers(curves, info)
        with open(_F("eth_sff3_numbers.json"), "w") as f:
            json.dump(num, f, indent=1)
        plot(curves)
