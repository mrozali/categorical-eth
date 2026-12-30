"""Fidelity susceptibility (diagonal quantum geometric tensor) of the chaotic
Fibonacci chain, sector-resolved, bulk of the spectrum, vs RMT.

  g_n = sum_{m != n} |<m|V|n>|^2 / (E_m - E_n)^2       (per tube/momentum block)

Perturbation V = the PHYSICAL coupling H_NNN = dH/dlambda (build_H_sparse is
linear in lambda: H(lam) = H(0) + lam*H_NNN), so g_n is the exact geometric
response of eigenstate n to the integrability-breaking parameter. V commutes with
the full symmetry algebra, so all cross-block numerators vanish and the block
restriction is exact (no spurious small denominators).

Bulk-of-spectrum analysis (no edge/UFL claims):
  (1) g_n for every level n in the central window of every block; scaling with D.
  (2) local scale g_bar_n from the SMOOTHED variance profile
      s(omega) = <|V_mn|^2>_(local) against the ACTUAL levels
      -> ratio x_n = g_n / g_bar_n should be an O(1) universal RMT variable.
  (3) RMT surrogate through the identical pipeline: replace V_mn by real
      Gaussians with the measured local variance s(omega) at the SAME energies
      (denominators = the actual GOE-repelled spectrum, numerators = ETH-Gaussian)
      -> P(x) reference; and a pure-GOE surrogate (random real-symmetric H,
      random real-symmetric V) for the fully universal law.
  (4) tail exponent of P(x): RMT predicts P(x) ~ x^{-5/2} (single small gap with
      Gaussian numerator).
  (5) doublet identity: g_n identical level by level between W_- (untwisted)
      and W_1 (twisted) blocks with the same physical V.

Run: python eth_fidelity_susceptibility.py [L ...]
"""
import os
import sys
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              LAMBDA)
from fib_chain_L22 import build_H_sparse
from twisted_sparse_stats import build_sparse
from fib_syk_lib import Chain

rng = np.random.default_rng(11)


# ---------------------------------------------------------------- perturbation
def nnn_untwisted(L):
    """H_NNN = dH/dlambda on the periodic chain (linear in lambda)."""
    ch = Chain(L)
    H1 = build_H_sparse(L, 1.0, ch.states)
    H0 = build_H_sparse(L, 0.0, ch.states)
    return (H1 - H0).astype(complex)


def nnn_twisted(L):
    """H_NNN on the twisted chain (build_sparse(L, lam) linear in lambda)."""
    _, _, H1 = build_sparse(L, 1.0)
    _, _, H0 = build_sparse(L, 0.0)
    return (H1 - H0).astype(complex)


# ---------------------------------------------------------------- core FS
def block_fs(B, E, V, f=0.5):
    """Per-level g_n in the central window of one block, plus the pieces
    needed for the local-scale surrogate."""
    M = B.conj().T @ (V @ B)                       # V in the eigenbasis
    M = 0.5 * (M + M.conj().T)
    n = len(E)
    lo, hi = int((1 - f) / 2 * n), int((1 + f) / 2 * n)
    dE = E[:, None] - E[None, :]
    np.fill_diagonal(dE, np.inf)
    A2 = np.abs(M) ** 2
    G = (A2 / dE ** 2).sum(axis=1)                 # g_n, all n
    return G[lo:hi], M, E, (lo, hi)


def smoothed_variance(M, E, lo, hi, nbins=40):
    """<|V_mn|^2> as a smooth function of omega, from the window rows."""
    om = np.abs(E[lo:hi, None] - E[None, :]).ravel()
    a2 = (np.abs(M[lo:hi, :]) ** 2).ravel()
    keep = om > 1e-9
    om, a2 = om[keep], a2[keep]
    edges = np.quantile(om, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.digitize(om, edges) - 1, 0, nbins - 1)
    prof = np.array([a2[idx == b].mean() for b in range(nbins)])
    cent = 0.5 * (edges[1:] + edges[:-1])
    return cent, prof


def gbar_from_profile(E, lo, hi, cent, prof):
    """Local scale: sum over m of s(|E_m-E_n|)/(E_m-E_n)^2 with actual levels."""
    out = []
    for n in range(lo, hi):
        om = np.abs(E - E[n]); om[n] = np.inf
        s = np.interp(np.minimum(om, cent[-1]), cent, prof)
        s[n] = 0.0
        out.append((s / om ** 2).sum())
    return np.array(out)


def surrogate_eth(E, lo, hi, cent, prof, nrep=4):
    """RMT/ETH surrogate: real-Gaussian numerators with the measured s(omega)
    at the ACTUAL levels (denominators = true spectrum)."""
    xs = []
    n = len(E)
    for _ in range(nrep):
        om = np.abs(E[:, None] - E[None, :]); np.fill_diagonal(om, np.inf)
        s = np.interp(np.minimum(om, cent[-1]), cent, prof)
        np.fill_diagonal(s, 0.0)
        Z = rng.standard_normal((n, n)); Z = 0.5 * (Z + Z.T) * np.sqrt(2)
        A2 = s * Z ** 2
        G = (A2 / om ** 2).sum(axis=1)
        gb = (s / om ** 2).sum(axis=1)
        xs.append((G / gb)[lo:hi])
    return np.concatenate(xs)


def surrogate_goe(D=800, nrep=6, f=0.5):
    """Pure GOE: H, V both real-symmetric Gaussian; x = g/gbar."""
    xs = []
    lo, hi = int((1 - f) / 2 * D), int((1 + f) / 2 * D)
    for _ in range(nrep):
        H = rng.standard_normal((D, D)); H = (H + H.T) / np.sqrt(2 * D)
        V = rng.standard_normal((D, D)); V = (V + V.T) / np.sqrt(2 * D)
        E, U = la.eigh(H)
        M = U.T @ V @ U
        om = np.abs(E[:, None] - E[None, :]); np.fill_diagonal(om, np.inf)
        G = (M ** 2 / om ** 2).sum(axis=1)
        gb = (M.var() / om ** 2).sum(axis=1)     # flat variance
        xs.append((G / gb)[lo:hi])
    return np.concatenate(xs)


def tail_exponent(x, q=0.9):
    """MLE tail index for P(x) ~ x^{-(1+alpha)} above the q-quantile."""
    xm = np.quantile(x, q)
    t = x[x > xm]
    alpha = len(t) / np.sum(np.log(t / xm))
    return 1 + alpha, alpha / np.sqrt(len(t))    # exponent 1+alpha, its error


def summarize(name, x, g=None):
    ex, err = tail_exponent(x)
    s = (f"  {name:>26}: n={len(x):6d}  <x>={x.mean():.3f}  med={np.median(x):.3f}"
         f"  P(x>5)={np.mean(x>5):.4f}  P(x>20)={np.mean(x>20):.5f}"
         f"  tail exp={ex:.2f}({err:.2f})")
    if g is not None:
        s += f"  | <g>={g.mean():.3e} med g={np.median(g):.3e}"
    print(s)


# ---------------------------------------------------------------- driver
def run(L):
    t0 = time.time()
    print(f"\n================= L = {L} =================")
    Vu = nnn_untwisted(L)
    Vt = nnn_twisted(L)
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    print(f"  setup {time.time()-t0:.0f}s; untw blocks {len(ublocks)}, "
          f"tw blocks {len(tblocks)}")

    res = {}
    # ---- untwisted W+, W- ----
    for tag, lab in (("p", "W+"), ("m", "W-")):
        gs, xs, Ds = [], [], []
        for k, ub in sorted(ublocks.items()):
            B, E = ub["B" + tag], ub["E" + tag]
            if len(E) < 12:
                continue
            g, M, E, (lo, hi) = block_fs(B, E, Vu)
            cent, prof = smoothed_variance(M, E, lo, hi)
            gb = gbar_from_profile(E, lo, hi, cent, prof)
            gs.append(g); xs.append(g / gb); Ds.append(len(E))
            res[(lab, k)] = (g, E[lo:hi])
        g = np.concatenate(gs); x = np.concatenate(xs)
        summarize(f"{lab} (D~{int(np.mean(Ds))})", x, g)
        res[lab] = (g, x)
    # ---- twisted W1, W2, W3 ----
    for i, lab in ((1, "W1"), (2, "W2"), (3, "W3")):
        gs, xs, Ds = [], [], []
        for (j, m), b in sorted(tblocks.items()):
            if j != i:
                continue
            B, E = b["B"], b["E"]
            if len(E) < 12:
                continue
            g, M, E, (lo, hi) = block_fs(B, E, Vt)
            cent, prof = smoothed_variance(M, E, lo, hi)
            gb = gbar_from_profile(E, lo, hi, cent, prof)
            gs.append(g); xs.append(g / gb); Ds.append(len(E))
            res[(lab, m)] = (g, E[lo:hi])
        g = np.concatenate(gs); x = np.concatenate(xs)
        summarize(f"{lab} (D~{int(np.mean(Ds))})", x, g)
        res[lab] = (g, x)

    # ---- ETH surrogate through the same pipeline (one representative block) ----
    k0 = sorted(ublocks)[len(ublocks) // 2]
    B, E = ublocks[k0]["Bm"], ublocks[k0]["Em"]
    g, M, E, (lo, hi) = block_fs(B, E, Vu)
    cent, prof = smoothed_variance(M, E, lo, hi)
    xs_eth = surrogate_eth(E, lo, hi, cent, prof)
    summarize("ETH-surrogate (real spectrum)", xs_eth)
    xs_goe = surrogate_goe(D=max(400, len(E)))
    summarize("pure GOE surrogate", xs_goe)

    # ---- doublet identity: W- (untw, k) vs W1 (tw, m=5k) level by level ----
    print("  doublet FS identity  max|g_untw - g_tw|/g  (matched blocks):")
    for k, ub in sorted(ublocks.items()):
        key = (1, (5 * k) % (5 * L))
        if key not in tblocks:
            continue
        gu, Eu = res.get(("W-", k), (None, None))
        gt, Et = res.get(("W1", key[1]), (None, None))
        if gu is None or gt is None or len(gu) != len(gt):
            continue
        dE = np.abs(Eu - Et).max()
        rel = np.abs(gu - gt).max() / gu.mean()
        print(f"     k={k:2d}: isospectral {dE:.1e}, FS rel.dev {rel:.1e}")

    # ---- scaling summary ----
    print("  scaling: <g> per sector (should grow ~ D * |f(0)|^2 with the block size):")
    for lab in ("W+", "W-", "W1", "W2", "W3"):
        g, x = res[lab]
        print(f"     {lab}: <g> = {g.mean():.3e}   (n levels {len(g)})")
    print(f"  done {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or [14, 16]
    for L in Ls:
        run(L)
