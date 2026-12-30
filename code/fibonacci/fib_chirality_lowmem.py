"""
Memory-frugal rectangular-channel driver for the chirality asymmetry
R_kin -- the large-L analog of the
windowed measurement in eth_copy_resolved.part1_lattice.

Physics (unchanged from eth_copy_resolved): the strength ratio for creating
the two chiral spins at the seam is a rectangular matrix element between an
untwisted W-source block (L sites) and the twisted target sectors 2, 3 at
momenta m = 5k+2, 5k+3 (M = L+1 sites), sandwiching the spin-graded seam
insertion O_s = (1/5L) sum_n e^{-2pi i s n/5L} T_t^n D T_u^{-n}.  Per source
momentum k:

    s_i(k) = mean_{window} | B_i^H (O_i Bu) |^2 ,   i = 2, 3
    R_kin  = jackknife_k [ s_2(k) / s_3(k) ]   (bare insertion, -> R_kin as
             the dynamical f_2/f_3 -> 1; the deformed insertion measures
             f_2/f_3 directly).

WHAT IS FRUGAL HERE (vs the dense part1_lattice, which SVD-diagonalizes the
twisted target and holds the FULL D x nb eigenvector array):

  1.  FRUGAL TWISTED TARGET.  The character basis Q (D_t x nb) is built by the
      chunked-sweep + CholeskyQR2 routine of fib_eth_twisted_lowmem
      (character_basis), NOT np.linalg.svd -- the SVD is the gesdd workspace
      that caps the dense script at L~22.

  2.  WINDOW-ONLY EIGENVECTORS.  We keep only the central-window columns in
      full space, B_win = Q U[:, lo:hi]  (D x n_win), and free Q immediately.
      Since the window is applied to BOTH eigenbases before the sandwich,
      B_win^H (O Bu_win) == ( B^H (O Bu) )[target win, source win] exactly, so
      the rectangular product is D x n_win, not D x nb.

  3.  SECTORS 2, 3 SEQUENTIALLY.  Never two dense Q live at once.  The graded
      seam O_s is ~66% DENSE at large L, so it is NEVER materialized: the
      sandwich B^H O_s Bu is applied MATRIX-FREE (matfree_graded_sandwiches)
      from sparse insertions, peak mem O(D n_win) -- no seam prebuild/cache.

Peak per (source k) ~ one twisted character basis Q (D_t x nb) + a few
D x n_win window arrays + the untwisted charge operator W (build_Wtau).  NB W
is returned DENSE (D_u x D_u): ~5 GB at L=22 (fits 64 GB), ~34 GB at L=24
(needs ~150 GB -- L=24 OOM'd at 64 GB), ~236 GB at L=26 (submit --mem=0 whole
node, or sparsify build_Wtau first).  W is the memory wall beyond L=24.

Validation: `python fib_chirality_lowmem.py validate L` diagonalizes the same
blocks and reproduces the dense part1_lattice windowed ratio.

Job-array (one source momentum k per task):
    FIB_L=26 SLURM_ARRAY_TASK_ID=$k python fib_chirality_lowmem.py
        -> chirality_L26_k{k}.npz  with s2b/s3b/s2d/s3d for that k;
    `python fib_chirality_lowmem.py reduce L` jackknifes the ratio over k.
"""

import numpy as np
import scipy.sparse as sp
import os
import sys
import time

# --- path shim: the charged-sector modules assume the old flat layout.  On
#     fir every dependency is staged FLAT beside this file, so _HERE (and the
#     CWD the job runs from) suffice; the repo-relative + dev-machine paths are
#     added ONLY when they exist (Mac checkout), never required.  This keeps the
#     driver importable from a bare scratch/chirality dir on the cluster. ---
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.getcwd(),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.join(_HERE, "..", "..", "exploration")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import phi, fib                                  # noqa: E402
from fib_chain_L22 import (build_H_sparse, momentum_orbits,       # noqa: E402
                           momentum_basis, wtau_split)
from twisted_sparse_stats import build_sparse                    # noqa: E402
from eth_boundary_ops import insertion_family                    # noqa: E402
from eth_charged_string import shift_perm                        # noqa: E402
from eth_string_multiplets import win                            # noqa: E402
from eth_junction_derivation import V2, V3                       # noqa: E402
from fib_eth_twisted_lowmem import character_basis, sparse_congruence  # noqa
from fib_eth_lowmem import eigh_lowmem                           # noqa: E402

LAMBDA = 1.25
PAD = 30                                    # probe columns above the block dim
R_KIN = (phi ** 2.5 + 2 * phi) / (phi ** 2.5 + 1)   # = 1.5163901879...


# ------------------------------------------------------------ per-L precompute

def build_insertions(ch_u, ch_t, L):
    """The three SPARSE insertion operators (D_t x D_u) whose graded orbit sums
    give the four seams: D_b = sum_mu fam[mu] (bare), D_2d = sum_mu V2[mu] fam[mu],
    D_3d = sum_mu V3[mu] fam[mu] (junction-deformed).  The graded seams O_s
    themselves are ~66% DENSE at large L (T_t^n D T_u^{-n} densifies, the 5L-term
    orbit sum unions to ~66%), so building/caching them OOMs beyond L~20; we NEVER
    form them -- the sandwich B^H O_s Bu is matrix-free (matfree_graded_sandwiches)
    from these sparse insertions."""
    fam = insertion_family(L, ch_u, ch_t)
    Db = sum(fam[mu] for mu in range(4)).tocsr()
    D2d = sum(V2[mu] * fam[mu] for mu in range(4)).tocsr()
    D3d = sum(V3[mu] * fam[mu] for mu in range(4)).tocsr()
    return Db, D2d, D3d


def matfree_graded_sandwiches(Ds, T_t, T_u, L, s, B_t, B_u):
    """[ B_t^H O_s^{(D)} B_u  for D in Ds ] with
    O_s^{(D)} = (1/5L) sum_n e^{-2pi i s n/5L} T_t^n D (T_u^T)^n
    (exactly eth_boundary_ops.graded_averages, whose inverse is Tu_inv = T_u.T),
    formed WITHOUT materializing the (~66%-dense) O_s:
        M = (1/5L) sum_n e^{-i th_s n} ((T_t^H)^n B_t)^H D ((T_u^T)^n B_u).
    Iterate p_n=(T_t^H)^n B_t and u_n=(T_u^T)^n B_u by one sparse apply per step;
    all Ds share the p,u iteration (D @ u is sparse-times-thin).  Peak memory
    O(D n_win) -- no full-space operator is stored."""
    fiveL = 5 * L
    th = 2.0 * np.pi * s / fiveL
    TtH = T_t.getH().tocsr()
    TuT = T_u.T.tocsr()
    p = np.ascontiguousarray(B_t, dtype=complex)
    u = np.ascontiguousarray(B_u, dtype=complex)
    Dc = [D.astype(complex).tocsr() for D in Ds]
    Ms = [np.zeros((p.shape[1], u.shape[1]), dtype=complex) for _ in Dc]
    for n in range(fiveL):
        ph = np.exp(-1j * th * n)
        for j, D in enumerate(Dc):
            Ms[j] += ph * (p.conj().T @ (D @ u))
        if n < fiveL - 1:
            p = TtH @ p
            u = TuT @ u
    return [M / fiveL for M in Ms]


def precompute(L, verbose=True, seam_dir=None):
    """Build everything shared across source momenta k: the untwisted source
    machinery (ch_u, H_u, T_u, W, orbits), the twisted target machinery
    (ch_t, T_t, H_t), and the three SPARSE insertions D_b, D_2d, D_3d.  The
    graded seams O_s are NOT built (they are ~66% dense -> OOM beyond L~20);
    they are applied matrix-free per source momentum.  seam_dir is accepted and
    IGNORED (back-compat with the old seam-cache call sites).  Returns a
    context dict."""
    t0 = time.time()
    import fib_syk_lib as _fsl
    ch_u = _fsl.Chain(L)
    H_u = build_H_sparse(L, LAMBDA, ch_u.states).astype(complex)
    T_u = shift_perm(L, ch_u.states, ch_u.index)
    W = __import__("fib_chain_L22").build_Wtau(L, ch_u.states, verbose=False
                                               ).astype(complex)
    orbits, _ = momentum_orbits(ch_u.states, L)

    ch_t, T_t, H_t = build_sparse(L, LAMBDA)
    if verbose:
        print(f"  [precompute] untw dim {ch_u.D}, tw dim {ch_t.D} "
              f"({time.time()-t0:.0f}s)", flush=True)

    Db, D2d, D3d = build_insertions(ch_u, ch_t, L)
    if verbose:
        print(f"  [precompute] sparse insertions built (nnz "
              f"{Db.nnz}/{D2d.nnz}/{D3d.nnz}); graded O_s applied matrix-free "
              f"({time.time()-t0:.0f}s)", flush=True)

    u2, u3 = np.conj(V2), np.conj(V3)
    return {"L": L, "ch_u": ch_u, "H_u": H_u, "W": W, "orbits": orbits,
            "ch_t": ch_t, "T_t": T_t, "T_u": T_u, "H_t": H_t,
            "Db": Db, "D2d": D2d, "D3d": D3d,
            "norm": {"s2d": abs(u2 @ V2) ** 2, "s3d": abs(u3 @ V3) ** 2,
                     "s2b": 1.0, "s3b": 1.0}}


# ---------------------------------------------- frugal window eigenbases

def twisted_target_window(ctx, m, rng):
    """Frugal (sector, m) twisted block: character basis -> Hb -> eigh, then
    the CENTRAL-WINDOW eigenvectors in FULL space, B_win = Q U[:, lo:hi]
    (D_t x n_win); Q is freed before returning."""
    L, ch_t, T_t, H_t = ctx["L"], ctx["ch_t"], ctx["T_t"], ctx["H_t"]
    ncols = fib(L) // L + PAD                     # sector 2,3 target dim + pad
    Q = character_basis(T_t, ch_t.D, L, m, ncols, rng)
    Hb = sparse_congruence(Q, H_t)
    Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = eigh_lowmem(Hb, overwrite_a=True)
    lo, hi = win(E)
    B_win = Q @ U[:, lo:hi]                        # D_t x n_win (materialized)
    del Q, Hb, U
    return E, B_win


def untwisted_source_window(ctx, k):
    """The untwisted W-source block at momentum k (sparse momentum basis,
    W_tau split), keeping the central-window eigenvectors Bu_win = Vp U[:,win]
    (D_u x n_win).  Mirrors eth_copy_resolved.part1_lattice: source = first
    W_tau slot."""
    import scipy.linalg as la
    V = momentum_basis(ctx["orbits"], k, ctx["L"], ctx["ch_u"].D)
    if V is None:
        return None
    Vp, _ = wtau_split(V, ctx["W"])               # source = first slot
    Hb = Vp.conj().T @ (ctx["H_u"] @ Vp)
    Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = la.eigh(np.asarray(Hb.todense()) if sp.issparse(Hb) else Hb)
    lo, hi = win(E)
    Bu_win = Vp @ U[:, lo:hi]                      # D_u x n_win
    return E, np.asarray(Bu_win)


# ------------------------------------------------------- strengths per source k

def strengths_for_k(ctx, k, rng=None):
    """The four windowed strengths s{2,3}{b,d}(k) = mean |B_win^H O_s Bu_win|^2
    for source momentum k, or None if the momentum block is empty.  The graded
    seam O_s is applied MATRIX-FREE (matfree_graded_sandwiches) from the sparse
    insertions; the bare (D_b) and junction (D_{2,3}d) sandwiches share the
    orbit-sum iteration for each target sector."""
    if rng is None:
        rng = np.random.default_rng(1_000_000 + k)
    src = untwisted_source_window(ctx, k)
    if src is None:
        return None
    _, Bu = src                                    # D_u x n_win_u
    L, fiveL = ctx["L"], 5 * ctx["L"]
    T_t, T_u = ctx["T_t"], ctx["T_u"]
    out = {}
    for sec, Dd in ((2, ctx["D2d"]), (3, ctx["D3d"])):
        mm = (5 * k + sec) % fiveL                   # sector 2 -> 5k+2, 3 -> 5k+3
        _, B = twisted_target_window(ctx, mm, rng)   # D_t x n_win_t
        Mb, Md = matfree_graded_sandwiches([ctx["Db"], Dd], T_t, T_u, L,
                                           sec, B, Bu)   # grade s = sec
        out[f"s{sec}b"] = float(np.mean(np.abs(Mb) ** 2))
        out[f"s{sec}d"] = float(np.mean(np.abs(Md) ** 2))
        del B
    return out


# ------------------------------------------------------------- jackknife ratio

def _jack(a, b):
    n = len(a)
    r = a.mean() / b.mean()
    jk = np.array([np.delete(a, i).mean() / np.delete(b, i).mean()
                   for i in range(n)])
    return r, float(np.sqrt((n - 1) * np.var(jk)))


def measure(L, ks=None, verbose=True):
    """All-in-one (validation / small-L) driver: loop the source momenta,
    accumulate strengths, jackknife the bare (-> R_kin) and deformed (-> f2/f3)
    ratios.  Returns the summary dict."""
    ctx = precompute(L, verbose=verbose)
    if ks is None:
        ks = [k for k in range(1, L) if 2 * k != L]
    rows = {t: [] for t in ("s2b", "s3b", "s2d", "s3d")}
    for k in ks:
        t0 = time.time()
        s = strengths_for_k(ctx, k)
        if s is None:
            continue
        for t in rows:
            rows[t].append(s[t])
        if verbose:
            print(f"  k={k:2d}: s2b/s3b={s['s2b']/s['s3b']:.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    nrm = ctx["norm"]
    s2b, s3b = np.array(rows["s2b"]), np.array(rows["s3b"])
    s2d = np.array(rows["s2d"]) / nrm["s2d"]
    s3d = np.array(rows["s3d"]) / nrm["s3d"]
    rb, eb = _jack(s2b, s3b)
    qw, eq = _jack(s2d, s3d)
    if verbose:
        print(f"\nL={L}: windowed bare ratio = {rb:.4f} +- {eb:.4f}  "
              f"[R_kin = {R_KIN:.4f}, 3/2 = 1.5]")
        print(f"L={L}: windowed q = f2/f3    = {qw:.4f} +- {eq:.4f}  "
              f"[1 = exact]")
    return {"r_win": (rb, eb), "q_win": (qw, eq), "nblocks": len(s2b)}


# -------------------------------------------------- job-array (fir) interface

def run_block(L, k, out_dir="."):
    """Job-array unit: ONE source momentum k.  precompute rebuilds the (cheap)
    sparse chain + insertions; the graded seam is applied matrix-free (no seam
    cache).  Writes chirality_L{L}_k{k}.npz."""
    ctx = precompute(L)
    fn = os.path.join(out_dir, f"chirality_L{L}_k{k}.npz")
    s = strengths_for_k(ctx, k)
    if s is None:
        np.savez(fn, empty=True, L=L, k=k)
        print(f"  k={k}: empty momentum block -> {fn}", flush=True)
        return
    np.savez(fn, L=L, k=k, s2b=s["s2b"], s3b=s["s3b"],
             s2d=s["s2d"], s3d=s["s3d"],
             norm2d=ctx["norm"]["s2d"], norm3d=ctx["norm"]["s3d"])
    print(f"  k={k}: s2b/s3b = {s['s2b']/s['s3b']:.4f} -> {fn}", flush=True)


def reduce_blocks(L, in_dir="."):
    """Collect chirality_L{L}_k*.npz and jackknife the bare (-> R_kin) and
    deformed (-> f2/f3) ratios over source momenta."""
    import glob
    rows = {t: [] for t in ("s2b", "s3b", "s2d", "s3d")}
    n2d = n3d = 1.0
    for fn in sorted(glob.glob(os.path.join(in_dir, f"chirality_L{L}_k*.npz"))):
        d = np.load(fn)
        if "empty" in d.files:
            continue
        for t in rows:
            rows[t].append(float(d[t]))
        n2d, n3d = float(d["norm2d"]), float(d["norm3d"])
    s2b, s3b = np.array(rows["s2b"]), np.array(rows["s3b"])
    s2d, s3d = np.array(rows["s2d"]) / n2d, np.array(rows["s3d"]) / n3d
    rb, eb = _jack(s2b, s3b)
    qw, eq = _jack(s2d, s3d)
    print(f"L={L}: R_kin(bare) = {rb:.4f} +- {eb:.4f}  (nblocks {len(s2b)}) "
          f"[R_kin = {R_KIN:.4f}, 3/2 = 1.5]")
    print(f"L={L}: q = f2/f3   = {qw:.4f} +- {eq:.4f}  [1 = exact]")
    return {"r_win": (rb, eb), "q_win": (qw, eq)}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "block"
    if mode == "measure":                       # all-k in one process (small L)
        measure(int(sys.argv[2]))
    elif mode == "validate":
        L = int(sys.argv[2])
        print(f"=== frugal chirality at L={L} (compare to "
              f"eth_copy_resolved part1_lattice) ===")
        measure(L)
    elif mode == "seam":                         # sanity build (no cache now)
        precompute(int(sys.argv[2]))
        print("  [seam] matrix-free driver: nothing to cache "
              "(chain+insertions rebuilt per task).", flush=True)
    elif mode == "reduce":                       # jackknife the banked k files
        reduce_blocks(int(sys.argv[2]))
    elif mode == "block":                        # fir job-array unit: one k
        L = (int(sys.argv[2]) if len(sys.argv) > 2
             else int(os.environ["FIB_L"]))
        k = (int(sys.argv[3]) if len(sys.argv) > 3
             else int(os.environ["SLURM_ARRAY_TASK_ID"]))
        run_block(L, k)
    else:
        raise SystemExit(f"unknown mode {mode!r} "
                         "(measure|validate|reduce|block)")
