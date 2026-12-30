"""
Charged (sector-changing) operators for the ETH study: the open tau-string
(the note, supplementary/note/categorical_eth_note.tex, section on charged operators).

Construction: the partial lasso S_[a, a+r-1] -- the W_tau F-product
restricted to the body links B = {a, ..., a+r-1}, identity outside, with
bare (weight-1) endpoint truncation:

    <y|S|x> = prod_{i=a+1}^{a+r-1} f_i(x_{i-1}, x_i, y_{i-1}, y_i),
    f_i = F[x_i, y_{i-1}]  if x_{i-1} = 1 and y_i = 1,  else 1,

with y_i = x_i outside B, y_i = 1 forced where x_i = 0 inside B, and y
globally admissible.  With B = all links and the cyclic factor included
this is exactly build_Wtau (gated).  The ETH observable is the Hermitized
translation-orbit average

    O_str(r) = (1/L) sum_n T^n [(S + S^T)/2] T^{-n},

which commutes with T (momentum-block-diagonal) but NOT with W_tau: it
carries tube-algebra charge and connects the W = +phi and W = -1/phi
sectors.  Since tau x tau = 1 + tau, the same endpoint pair also has a
neutral component -- both channels are measured for the same operator.

Gates: full-ring limit == W_tau; transparency profile ||[S, P_k]|| vs k
(string body transparent, charge localized at the endpoints); [O_str, T]
= 0; Hermiticity; selection map ||Pi_a O Pi_b||.

Measurements per momentum block k = 1..L/2-1 (both W blocks eigen-solved):
cross-channel (W+ <-> W-) and neutral-channel (W- -> W-, W+ -> W+)
matrix elements; Gamma statistic (pi/2 = real Gaussian); entropy-weighted
strengths e^{Sbar} mean|O|^2 vs omega; channel strengths vs arc length r
(string tension).

Run from fib_chain/:  python eth_charged_string.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR  # noqa: E402

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from fib_syk_lib import Chain, phi
from fib_chain_L22 import (build_H_sparse, build_Wtau, fib_states_int,
                           momentum_orbits, momentum_basis, wtau_split)
from eth_lib import gamma_of_omega

_HERE = os.path.dirname(os.path.abspath(__file__))
_F = lambda f: os.path.join(OUT_DIR, f)

F = np.array([[1 / phi, 1 / np.sqrt(phi)],
              [1 / np.sqrt(phi), -1 / phi]])
FAILS = []
LAMBDA = 1.25


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------ construction

def string_arc(L, states, index, a, r, cyclic=False):
    """Sparse open tau-string on body links [a, a+r-1] (bare endpoints).
    cyclic=True (with r = L) closes the ring: equals build_Wtau."""
    rows, cols, vals = [], [], []
    body = [(a + t) % L for t in range(r)]
    in_body = np.zeros(L, dtype=bool)
    in_body[body] = True
    # sites carrying an F-factor: couplings between consecutive body links
    sites = [(a + t) % L for t in range(1, r)]
    if cyclic:
        sites = [(a + t) % L for t in range(r)]      # include closure factor
    for ci, s in enumerate(states):
        x = np.array([(int(s) >> i) & 1 for i in range(L)], dtype=np.int8)
        free = [i for i in body if x[i] == 1]
        for mask in range(1 << len(free)):
            y = x.copy()
            for i in body:
                if x[i] == 0:
                    y[i] = 1
            for b, i in enumerate(free):
                y[i] = (mask >> b) & 1
            ok = True
            for i in range(L):
                if y[i] == 0 and y[(i + 1) % L] == 0:
                    ok = False
                    break
            if not ok:
                continue
            y_int = 0
            for i in range(L):
                y_int |= int(y[i]) << i
            ri = index.get(y_int)
            if ri is None:
                continue
            val = 1.0
            for i in sites:
                im = (i - 1) % L
                if x[im] == 1 and y[i] == 1:
                    val *= F[x[i], y[im]]
            rows.append(ri)
            cols.append(ci)
            vals.append(val)
    return sp.csr_matrix((vals, (rows, cols)),
                         shape=(len(states), len(states)))


def shift_perm(L, states, index):
    """Sparse permutation of the cyclic shift used by momentum_orbits."""
    mask_L = (1 << L) - 1
    rows = np.empty(len(states), dtype=np.int64)
    for ci, s in enumerate(states):
        s = int(s)
        rows[ci] = index[((s >> 1) | ((s & 1) << (L - 1))) & mask_L]
    return sp.csr_matrix((np.ones(len(states)), (rows, np.arange(len(states)))),
                         shape=(len(states), len(states)))


def orbit_average(S, T, L):
    Ssym = 0.5 * (S + S.T)
    acc = sp.csr_matrix(S.shape)
    X = Ssym.tocsr()
    Th = T.T.tocsr()
    for n in range(L):
        acc = acc + X
        if n < L - 1:
            X = (T @ X @ Th).tocsr()
    return (acc / L).tocsr()


# ----------------------------------------------------------------- battery

def channel_data(L, O, H, W, orbits, idx, N):
    """Eigen-solve each (k, W±) block, return per-k cross- and
    within-channel matrix elements of O with energies."""
    out = {}
    for k in range(1, (L + 1) // 2):
        if 2 * k == L:
            continue
        V = momentum_basis(orbits, k, L, N)
        if V is None:
            continue
        Vp, Vm = wtau_split(V, W)
        Ep, Up = la.eigh(0.5 * ((Vp.conj().T @ (H @ Vp))
                                + (Vp.conj().T @ (H @ Vp)).conj().T))
        Em, Um = la.eigh(0.5 * ((Vm.conj().T @ (H @ Vm))
                                + (Vm.conj().T @ (H @ Vm)).conj().T))
        Bp, Bm = Vp @ Up, Vm @ Um
        out[k] = {
            "Ep": Ep, "Em": Em,
            "pm": Bp.conj().T @ (O @ Bm),
            "mm": Bm.conj().T @ (O @ Bm),
            "pp": Bp.conj().T @ (O @ Bp),
        }
    return out


def window_pairs(EA, EB, M, wfrac=0.5, diag_skip=False):
    """(omega, |M|^2) over central-window pairs; diag_skip drops m == n
    (only meaningful for square within-channel blocks)."""
    la_, ha = int((1 - wfrac) / 2 * len(EA)), int((1 + wfrac) / 2 * len(EA))
    lb, hb = int((1 - wfrac) / 2 * len(EB)), int((1 + wfrac) / 2 * len(EB))
    sub = M[la_:ha, lb:hb]
    om = np.abs(EA[la_:ha, None] - EB[None, lb:hb])
    o2 = np.abs(sub) ** 2
    if diag_skip:
        n = min(sub.shape)
        mask = np.ones_like(om, dtype=bool)
        ii = np.arange(la_, ha)
        jj = np.arange(lb, hb)
        mask[np.equal.outer(ii, jj)] = False
        return om[mask], o2[mask]
    return om.ravel(), o2.ravel()


def small_omega(om, o2, nspac, span, c=6.0):
    cut = c * span / max(nspac, 1)
    sel = om < cut
    if sel.sum() < 10:
        return np.nan, np.nan
    return np.mean(o2[sel]), \
        np.mean(o2[sel]) / np.mean(np.sqrt(o2[sel])) ** 2


def run_L(L, r_list, r_show):
    print(f"\n=== charged string, untwisted L = {L}, lambda = {LAMBDA} ===")
    t0 = time.time()
    ch = Chain(L)
    states, index, N = ch.states, ch.index, ch.D
    H = build_H_sparse(L, LAMBDA, states).astype(complex)
    Wp_ = f"Wtau_L{L}.npz"
    W = (sp.load_npz(Wp_) if os.path.exists(Wp_)
         else build_Wtau(L, states, verbose=False)).astype(complex)
    T = shift_perm(L, states, index)
    s5 = phi + 1 / phi
    Pi_p = ((W + sp.identity(N) / phi) / s5).tocsr()
    Pi_m = ((sp.identity(N) * phi - W) / s5).tocsr()
    gate("Pi_+ idempotent", sp.linalg.norm(Pi_p @ Pi_p - Pi_p))
    orbits, idx2 = momentum_orbits(states, L)

    # --- gate: full-ring limit reproduces W_tau
    S_ring = string_arc(L, states, index, 0, L, cyclic=True)
    gate("S(full ring) == W_tau", sp.linalg.norm(S_ring - W.real)
         / sp.linalg.norm(W.real))

    # --- transparency profile at r_show
    S = string_arc(L, states, index, 0, r_show)
    prof = []
    for k in range(L):
        Pk = (ch.e(k) / phi).tocsr()
        prof.append(sp.linalg.norm(S @ Pk - Pk @ S) / sp.linalg.norm(S))
    prof = np.array(prof)
    interior = prof[2:r_show - 2].max() if r_show > 4 else 0.0
    outside = np.concatenate([prof[r_show + 1:L - 1]]).max()
    print(f"  transparency (r = {r_show}): interior max {interior:.2e}, "
          f"outside max {outside:.2e}, endpoints "
          f"{prof[[0, 1, r_show - 1, r_show]].max():.2f}")
    gate("string body transparent (interior)", float(interior), tol=1e-12)
    gate("string transparent outside", float(outside), tol=1e-12)

    # --- r-scan
    scan = {}
    for r in r_list:
        S = string_arc(L, states, index, 0, r)
        O = orbit_average(S, T, L).astype(complex)
        Z = np.random.default_rng(1).standard_normal((N, 4))
        gate(f"[T, O_str(r={r})] = 0",
             np.linalg.norm(T @ (O @ Z) - O @ (T @ Z))
             / np.linalg.norm(O @ Z))
        sel = {ab: sp.linalg.norm(Pa @ O @ Pb) for ab, Pa, Pb in
               (("+-", Pi_p, Pi_m), ("-+", Pi_m, Pi_p),
                ("--", Pi_m, Pi_m), ("++", Pi_p, Pi_p))}
        blocks = channel_data(L, O, H, W, orbits, idx2, N)
        pooled = {"pm": [[], []], "mm": [[], []], "pp": [[], []]}
        rho = {"pm": [], "mm": [], "pp": []}
        for k, b in blocks.items():
            for chn, EA, EB, skip in (("pm", b["Ep"], b["Em"], False),
                                      ("mm", b["Em"], b["Em"], True),
                                      ("pp", b["Ep"], b["Ep"], True)):
                om, o2 = window_pairs(EA, EB, b[chn], diag_skip=skip)
                pooled[chn][0].append(om)
                pooled[chn][1].append(o2)
                span = lambda E: (E[int(0.75 * len(E))] - E[int(0.25 * len(E))])
                rA = 0.5 * len(EA) / span(EA)
                rB = 0.5 * len(EB) / span(EB)
                rho[chn].append(np.sqrt(rA * rB))
        res = {"sel": sel}
        for chn in pooled:
            om = np.concatenate(pooled[chn][0])
            o2 = np.concatenate(pooled[chn][1])
            rbar = np.mean(rho[chn])
            nspac = int(np.mean([len(b["Em"]) for b in blocks.values()]))
            spans = np.mean([b["Em"][-1] - b["Em"][0] for b in blocks.values()])
            s2, gam = small_omega(om, o2, nspac // 2, spans / 2)
            res[chn] = {"om": om, "o2": o2, "rho": rbar,
                        "s2": s2, "gamma": gam,
                        "strength": rbar * np.nanmean(o2)}
        scan[r] = res
        print(f"  r = {r}: sel(+-) = {sel['+-']:.3e}, sel(--) = "
              f"{sel['--']:.3e}, sel(++) = {sel['++']:.3e} | "
              f"e^S<|O|^2>: pm {res['pm']['strength']:.3e}, "
              f"mm {res['mm']['strength']:.3e} | Gamma(pm) = "
              f"{res['pm']['gamma']:.4f}, Gamma(mm) = {res['mm']['gamma']:.4f}"
              f"  ({time.time()-t0:.0f}s)")
    return scan, prof


def main():
    scans = {}
    profs = {}
    for L, r_list, r_show in ((16, (2, 3, 4, 5, 6, 7, 8), 6),
                              (18, (2, 3, 4, 5, 6, 7, 8, 9), 6)):
        scans[L], profs[L] = run_L(L, r_list, r_show)

    np.savez_compressed(
        "eth_string_data.npz",
        **{f"L{L}|r{r}|{chn}|{q}": scans[L][r][chn][q]
           for L in scans for r in scans[L] for chn in ("pm", "mm", "pp")
           for q in ("om", "o2")},
        **{f"L{L}|prof": profs[L] for L in profs})

    # ------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.size": 13, "axes.titlesize": 13, "axes.labelsize": 14,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "legend.fontsize": 10.5, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "axes.linewidth": 1.0, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

    L, r = 18, 6
    _fdf = os.path.join(DATA_DIR, "fibonacci", "eth_string_figdata_L28_r6.npz")    # pooled large-L data (fir), optional
    fd = np.load(_fdf) if os.path.exists(_fdf) else None
    ax = axes[0]
    om, o2 = scans[L][r]["pm"]["om"], scans[L][r]["pm"]["o2"]
    cut = np.quantile(om, 0.05)
    x = np.sqrt(o2[om < cut])
    x = x / np.sqrt(np.mean(x ** 2))
    ax.hist(x, bins=50, density=True, alpha=0.55, color="crimson",
            label=f"charged $(+\\,{{-}})$, $L={L}$, $r={r}$")
    xg = np.linspace(0, 4, 300)
    ax.plot(xg, np.sqrt(2 / np.pi) * np.exp(-xg ** 2 / 2), 'k--',
            label="half-normal (GOE)")
    ax.plot(xg, 2 * xg * np.exp(-xg ** 2), 'k:', label="Rayleigh (GUE)")
    if fd is not None:
        he = fd["hist_edges"]; hc = 0.5 * (he[:-1] + he[1:])
        ax.step(hc, fd["hist_dens"], where="mid", color="darkred", lw=1.9,
                label=f"charged $(+\\,{{-}})$, $L={int(fd['L'])}$")
    ax.set_xlabel(r"$|O_{mn}|/{\rm rms}$")
    ax.set_ylabel("pdf")
    ax.set_title("cross-sector matrix elements are real-Gaussian")
    ax.legend()

    ax = axes[1]
    for chn, col, lab in (("pm", "crimson", "charged $(+\\,{-})$"),
                          ("mm", "steelblue", "neutral $({-}\\,{-})$"),
                          ("pp", "mediumpurple", "neutral $({+}\\,{+})$")):
        om, o2 = scans[L][r][chn]["om"], scans[L][r][chn]["o2"]
        rho = scans[L][r][chn]["rho"]
        pos = om > 1e-12
        edges = np.geomspace(om[pos].min(), om.max() * 1.001, 30)
        which = np.digitize(om[pos], edges) - 1
        cen, prof_ = [], []
        for bb in range(29):
            sm = which == bb
            if sm.sum() < 30:
                continue
            cen.append(np.sqrt(edges[bb] * edges[bb + 1]))
            prof_.append(rho * np.mean(o2[pos][sm]))
        ax.loglog(cen, prof_, '-', color=col, label=lab, lw=1.9)
    if fd is not None:
        for chn, col in (("pm", "crimson"), ("mm", "steelblue"), ("pp", "mediumpurple")):
            if f"cen_{chn}" in fd.files:
                ax.loglog(fd[f"cen_{chn}"], fd[f"prof_{chn}"], '--', color=col,
                          lw=1.7, alpha=0.85)
        ax.loglog([], [], 'k--', label=f"$L={int(fd['L'])}$ (dashed)")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$e^{\bar S}\,\overline{|O_{mn}|^2}$")
    ax.set_title(f"charged vs neutral $|f|^2$ ($L={L}$, $r={r}$)")
    ax.legend()

    plt.tight_layout()
    for i, ax in enumerate(axes.ravel()):
        ax.text(0.02, 0.98, f"({chr(97 + i)})", transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")
    # NOTE: the paper figure eth_fig_string.pdf is now produced by
    # eth_fig_string.py at L=28 ONLY (L=18 was undersampled/noisy). This inline
    # L=18+L=28 plot is legacy; write it under a _legacy name so rerunning this
    # compute/battery script does not clobber the paper figure.
    plt.savefig(_F("eth_fig_string_legacy.pdf"))
    plt.savefig(_F("eth_fig_string_legacy.png"), dpi=150, bbox_inches="tight")
    print("\nwrote eth_fig_string_legacy.png, eth_string_data.npz")
    print(f"{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")


if __name__ == "__main__":
    main()
