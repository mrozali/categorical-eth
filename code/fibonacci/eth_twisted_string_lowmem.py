"""
Memory-frugal TWISTED-TO-TWISTED channel driver for the twisted charged
string -- the large-L analog of the
dense windowed measurement in eth_twisted_string.channel_stats.  Mirrors
fib_chirality_lowmem.py structurally; twisted->twisted instead of
untwisted->twisted.

Physics (unchanged from eth_twisted_string.py): the open tau-string on the
marked-defect (twisted) chain M = L+1, spin-graded by the twisted
translation T_tw = g0^{-1} tau_cyc into

    O_s = (1/5L) sum_n e^{-2pi i s n/5L} T_tw^n [(S+S^dag)/2] T_tw^{-n}.

On the defect chain the character momentum m ALREADY carries the tube sector
(m mod 5 in {0,2,3} <-> sector {1,2,3}), so s=0 is neutral (sector-diagonal)
and s in {1,2,3,4} is sector-changing, shifting m -> m+s.  Selection map
(measured + gated in eth_twisted_string.py to 1e-15):

    s=0 : 1->1, 2->2, 3->3  (neutral, within-sector)
    s=1 : 2->3        s=4 : 3->2      (charged chiral pair)
    s=2 : 1->2, 3->1
    s=3 : 1->3, 2->1

Per connected (sector i, grade s) -- the pair (i, j) is READ OFF the
selection map -- the observable is the rectangular
matrix element between the momentum-m block (sector i) and the
momentum-(m+s) block (sector j):

    M(m) = B_{m+s}^H (O_s @ B_m)  over the CENTRAL 50% window of BOTH
    blocks, pooled over all m in sector i (i.e. m % 5 == residue(i)) to give
    the Gamma statistic (-> pi/2 real-Gaussian/GOE) and the entropy-weighted
    strength e^{Sbar} mean|M|^2 -- exactly eth_twisted_string.channel_stats.

WHAT IS FRUGAL HERE (identical strategy to fib_chirality_lowmem.py, just
twisted->twisted instead of untwisted->twisted):

  1.  BOTH ends live on the SAME twisted chain (build_sparse(L, lam),
      M = L+1 sites) -- there is no cheap sparse untwisted source here, so
      EVERY block (source m and target m+s) goes through the FRUGAL
      character basis (chunked T-sweep + CholeskyQR2 of
      fib_eth_twisted_lowmem.character_basis), never a dense SVD.

  2.  WINDOW-ONLY EIGENVECTORS.  Exactly as fib_chirality_lowmem: keep only
      the central-window columns in full space, B_win = Q @ U[:, lo:hi], and
      free Q immediately.  Windowing BEFORE the sandwich == windowing AFTER
      (dense channel_stats windows a FULL sandwich; here the sandwich is
      already restricted to window columns on both sides) -- validated
      below to ~1e-8 in Gamma/strength, ~1e-10 in raw matrix elements.

  3.  MATRIX-FREE GRADED OPERATOR.  The spin-graded O_s is ~66% DENSE at
      large L (the twisted translation mixes labels via F/R-moves, so
      T^n Ssym T^{-n} densifies to 15-20% and the 5L-term orbit sum unions to
      ~66%), so materializing/caching the five O_s is infeasible (~320 GB at
      L=22, TBs beyond -- the original seam-prebuild OOM).  Instead the
      sandwich Bmt^H O_s Bm is formed MATRIX-FREE (matfree_sandwich) as the
      5L-term orbit sum applied to the thin window blocks:
      M = (1/5L) sum_n e^{-i th_s n} (T^{-n}Bmt)^H Ssym (T^{-n}Bm), peak mem
      O(D n_win).  No per-L seam prebuild -- each task rebuilds the (cheap)
      sparse chain + string itself.

Job-array unit: ONE (source momentum m, grade s) pair, for the CONNECTED
(i, s) combinations of the selection map (block_list(L) enumerates all of
them: 9 sector-pairs x L source momenta each).

Modes:
    measure L                 -- all (m, s) tasks in one process (small L;
                                  validation against the dense reference)
    seam L                    -- prebuild + cache the five O_s
    block L m s                  (or FIB_L/FIB_M/FIB_S env, or FIB_L env +
                                  SLURM_ARRAY_TASK_ID indexing block_list(L))
                               -- one (m, s) task -> eth_twstr_L{L}_m{m}_s{s}.npz
    reduce L                  -- collect the banked (m, s) files, pool per
                                  sector pair, print the same table as the
                                  dense reference

Validation: `python eth_twisted_string_lowmem.py measure L` must reproduce
`eth_twisted_string.channel_stats(L)` at L=10, 12 to ~1e-8 in Gamma/strength
(raw matrix elements to ~1e-10) -- see validate_eth_twisted_string_lowmem.py.
"""

import numpy as np
import scipy.sparse as sp
import os
import sys
import time

# --- path shim: mirrors fib_chirality_lowmem.py exactly -- on fir every
#     dependency is staged FLAT beside this file, so _HERE (and the CWD the
#     job runs from) suffice; the repo-relative + dev-machine paths are added
#     ONLY when they exist (Mac checkout), never required. ---
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.getcwd(),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.join(_HERE, "..", "..", "exploration")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import phi, fib                                  # noqa: E402
from twisted_sparse_stats import build_sparse                    # noqa: E402
from eth_charged_string import string_arc, window_pairs, small_omega  # noqa
from eth_string_multiplets import win                             # noqa: E402
from fib_eth_twisted_lowmem import character_basis, sparse_congruence  # noqa
from fib_eth_lowmem import eigh_lowmem                           # noqa: E402

LAMBDA = 1.25
PAD = 30                                    # probe columns above the block dim

# same selection map as eth_twisted_string.channel_stats
SEC_PAIRS = [(1, 1, 0), (2, 2, 0), (3, 3, 0),
             (2, 3, 1), (3, 2, 4),
             (1, 2, 2), (3, 1, 2),
             (1, 3, 3), (2, 1, 3)]
RES_OF = {1: 0, 2: 2, 3: 3}          # sector -> residue m mod 5
SEC_OF = {0: 1, 2: 2, 3: 3}          # residue -> sector
_SEAM_GRADES = (0, 1, 2, 3, 4)


def block_list(L):
    """Sorted (m, s, i, j) task list: for each (i, j, s) in the selection
    map, every source momentum m with m % 5 == residue(i).  9 * L tasks."""
    tasks = []
    for i, j, s in SEC_PAIRS:
        for m in range(RES_OF[i], 5 * L, 5):
            tasks.append((m, s, i, j))
    return tasks


# ------------------------------------------------------------ per-L precompute

def build_string(ch):
    """The single sparse symmetrized bare string Ssym = (S + S^dag)/2 on the
    twisted chain (S = string_arc: transparent body + point-like endpoint
    charge).  The spin-graded operators O_s are NEVER materialized: O_s is
    ~66% DENSE at large L (the twisted translation mixes labels via F/R-moves,
    so T^n Ssym T^{-n} densifies to 15-20% and the 5L-term orbit sum unions to
    ~66%), whence caching the five O_s costs ~320 GB at L=22 and TBs beyond
    (the seam-prebuild OOM).  Instead the sandwich Bmt^H O_s Bm is formed
    matrix-free from Ssym directly (matfree_sandwich), peak mem O(D n_win)."""
    r = max(2, ch.M // 3)
    a = 1
    S = string_arc(ch.M, ch.states, ch.index, a, r).astype(complex)
    return (0.5 * (S + S.getH())).tocsr()


def precompute(L, lam=LAMBDA, verbose=True, seam_dir=None):
    """Build everything shared across (m, s) tasks: the twisted chain
    (build_sparse, M = L+1), its unitary translation T with Tdag = T^{-1},
    and the single sparse symmetrized string Ssym.  seam_dir is accepted and
    IGNORED (back-compat with the old seam-cache call sites) -- there is no
    seam cache any more; the graded operators are applied matrix-free."""
    t0 = time.time()
    ch, T, H = build_sparse(L, lam)
    if verbose:
        print(f"  [precompute] twisted chain M={ch.M} dim={ch.D} "
              f"({time.time() - t0:.0f}s)", flush=True)
    Ssym = build_string(ch)
    Tdag = T.getH().tocsr()
    if verbose:
        print(f"  [precompute] string Ssym (nnz={Ssym.nnz}) + Tdag ready "
              f"({time.time() - t0:.0f}s)", flush=True)
    return {"L": L, "ch": ch, "T": T, "Tdag": Tdag, "H": H, "Ssym": Ssym}


def matfree_sandwich(ctx, s, Bm, Bmt):
    """M = Bmt^H O_s Bm with O_s = (1/5L) sum_n e^{-2pi i s n/5L} T^n Ssym T^{-n},
    formed WITHOUT ever building the (~66%-dense) O_s:

        M = (1/5L) sum_n e^{-i th_s n} (T^{-n} Bmt)^H Ssym (T^{-n} Bm),

    using T unitary => (T^n)^H = T^{-n}.  Iterate P_n = T^{-n} Bmt and
    R_n = T^{-n} Bm by ONE sparse Tdag (=T^{-1}) apply to the thin (D x n_win)
    window blocks per step; Ssym @ R_n is sparse-times-thin, the reduction
    P_n^H (Ssym R_n) is n_win x n_win.  Peak memory O(D n_win) -- no full-space
    operator is stored.  Exact up to the ~1e-13 threshold the dense reference
    (twisted_graded) applies to O_s."""
    L, Ssym, Tdag = ctx["L"], ctx["Ssym"], ctx["Tdag"]
    fiveL = 5 * L
    th = 2.0 * np.pi * s / fiveL
    P = np.ascontiguousarray(Bmt, dtype=complex)          # T^{-0} Bmt
    R = np.ascontiguousarray(Bm, dtype=complex)           # T^{-0} Bm
    M = np.zeros((P.shape[1], R.shape[1]), dtype=complex)
    for n in range(fiveL):
        M += np.exp(-1j * th * n) * (P.conj().T @ (Ssym @ R))
        if n < fiveL - 1:
            P = Tdag @ P
            R = Tdag @ R
    return M / fiveL


# ---------------------------------------------- frugal window eigenbasis

def block_window(ctx, m, rng):
    """Frugal (sector, m) twisted block: character basis -> Hb -> eigh, then
    the CENTRAL-WINDOW eigenvectors in FULL space, B_win = Q U[:, lo:hi]
    (D x n_win); Q is freed before returning.  Returns the FULL eigenvalue
    array E (needed for the rho/nspac/span bookkeeping -- basis-independent,
    cheap to keep), the WINDOWED sub-array Ew = E[lo:hi], and B_win."""
    L, ch, T, H = ctx["L"], ctx["ch"], ctx["T"], ctx["H"]
    i = SEC_OF[m % 5]
    n_target = (fib(L + 1) if i == 1 else fib(L)) // L
    ncols = min(n_target + PAD, ch.D)
    Q = character_basis(T, ch.D, L, m, ncols, rng)
    Hb = sparse_congruence(Q, H)
    Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = eigh_lowmem(Hb, overwrite_a=True)
    lo, hi = win(E)
    Ew = E[lo:hi]
    B_win = Q @ U[:, lo:hi]                        # D x n_win (materialized)
    del Q, Hb, U
    return E, Ew, B_win


# ------------------------------------------------------- per-task windowed data

def task_data(ctx, m, s, rng=None):
    """Windowed (om, o2) for ONE (source momentum m, grade s) task: build
    both blocks (m, m+s) frugally, sandwich O_s, both sides already
    window-restricted -- so window_pairs is called with wfrac=1.0 (no
    further slicing) purely to reuse its (om, o2, diag_skip) bookkeeping
    identically to the dense reference."""
    if rng is None:
        rng = np.random.default_rng(2_000_000 + 5 * m + s)
    fiveL = 5 * ctx["L"]
    mt = (m + s) % fiveL
    Em, Ewm, Bm = block_window(ctx, m, rng)
    Emt, Ewmt, Bmt = block_window(ctx, mt, rng)
    if len(Em) < 4 or len(Emt) < 4:
        return None
    Msand = matfree_sandwich(ctx, s, Bm, Bmt)       # (n_win_t, n_win_m), pre-windowed
    om, o2 = window_pairs(Ewmt, Ewm, Msand, wfrac=1.0, diag_skip=(s == 0))
    rA = 0.5 * len(Em) / (Em[int(0.75 * len(Em))] - Em[int(0.25 * len(Em))])
    rB = 0.5 * len(Emt) / (Emt[int(0.75 * len(Emt))] - Emt[int(0.25 * len(Emt))])
    return {"om": om, "o2": o2, "rho": float(np.sqrt(rA * rB)),
            "nspac": len(Emt), "span": float(Emt[-1] - Emt[0])}


# ------------------------------------------------------------- pooling / Gamma

def _pool_pair(rows):
    """rows: list of task_data dicts for ONE (i, j, s) sector pair -> Gamma,
    strength, npairs, IDENTICAL formula to eth_twisted_string.channel_stats."""
    if not rows:
        return {"gamma": np.nan, "strength": np.nan, "npairs": 0}
    om = np.concatenate([r["om"] for r in rows])
    o2 = np.concatenate([r["o2"] for r in rows])
    if len(om) == 0:
        return {"gamma": np.nan, "strength": np.nan, "npairs": 0}
    rho_bar = float(np.mean([r["rho"] for r in rows]))
    nspac = int(np.mean([r["nspac"] for r in rows]))
    span = float(np.mean([r["span"] for r in rows]))
    _, gam = small_omega(om, o2, nspac // 2, span / 2)
    return {"gamma": gam, "strength": rho_bar * float(np.nanmean(o2)),
            "npairs": len(om)}


def _print_table(results):
    print(f"\n  {'sector-pair':>11} | {'s':>2} | {'Gamma':>8} | "
          f"{'strength':>10} | npairs")
    for i, j, s in SEC_PAIRS:
        res = results[(i, j, s)]
        if res["npairs"] == 0:
            print(f"  {i}->{j:>9} | {s:>2} |    -- (no connected blocks)")
            continue
        print(f"  {i}->{j:>9} | {s:>2} | {res['gamma']:>8.4f} | "
              f"{res['strength']:>10.3e} | {res['npairs']}")


# -------------------------------------------------- all-in-one (measure)

def measure(L, verbose=True):
    """All-in-one (validation / small-L) driver: loop every (m, s) task in
    one process, pool per sector pair, print the Gamma/strength table
    (same layout as eth_twisted_string.channel_stats, for direct diffing)."""
    ctx = precompute(L, verbose=verbose)
    tasks = block_list(L)
    by_pair = {key: [] for key in SEC_PAIRS}
    for m, s, i, j in tasks:
        t0 = time.time()
        d = task_data(ctx, m, s)
        if d is not None:
            by_pair[(i, j, s)].append(d)
        if verbose:
            print(f"  m={m:3d} s={s} ({i}->{j}): "
                  f"{time.time() - t0:.1f}s", flush=True)
    results = {key: _pool_pair(rows) for key, rows in by_pair.items()}
    _print_table(results)
    return results


# -------------------------------------------------- job-array (fir) interface

def run_block(L, m, s, out_dir="."):
    """Job-array unit: ONE (source momentum m, grade s).  precompute rebuilds
    the (cheap) sparse chain + string; the graded operator is applied
    matrix-free (no seam cache).  Writes eth_twstr_L{L}_m{m}_s{s}.npz."""
    ctx = precompute(L)
    fn = os.path.join(out_dir, f"eth_twstr_L{L}_m{m}_s{s}.npz")
    d = task_data(ctx, m, s)
    if d is None:
        np.savez(fn, empty=True, L=L, m=m, s=s)
        print(f"  m={m} s={s}: empty block -> {fn}", flush=True)
        return
    np.savez(fn, L=L, m=m, s=s, om=d["om"], o2=d["o2"], rho=d["rho"],
             nspac=d["nspac"], span=d["span"])
    print(f"  m={m} s={s}: npairs={len(d['om'])} -> {fn}", flush=True)


def reduce_blocks(L, in_dir="."):
    """Collect eth_twstr_L{L}_m*_s*.npz, pool per (i, j, s) sector pair
    (i, j determined from m % 5 and s via the selection map), print the
    Gamma/strength table."""
    import glob
    pair_of = {}
    for i, j, s in SEC_PAIRS:
        for m in range(RES_OF[i], 5 * L, 5):
            pair_of[(m, s)] = (i, j, s)
    by_pair = {key: [] for key in SEC_PAIRS}
    for fn in sorted(glob.glob(os.path.join(in_dir,
                                            f"eth_twstr_L{L}_m*_s*.npz"))):
        d = np.load(fn)
        if "empty" in d.files:
            continue
        m, s = int(d["m"]), int(d["s"])
        key = pair_of[(m, s)]
        by_pair[key].append({"om": d["om"], "o2": d["o2"],
                             "rho": float(d["rho"]), "nspac": int(d["nspac"]),
                             "span": float(d["span"])})
    results = {key: _pool_pair(rows) for key, rows in by_pair.items()}
    _print_table(results)
    return results


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "block"
    if mode == "measure":                       # all (m,s) in one process
        measure(int(sys.argv[2]))
    elif mode == "seam":                         # sanity build (no cache now)
        precompute(int(sys.argv[2]))
        print("  [seam] matrix-free driver: nothing to cache "
              "(chain+string rebuilt per task).", flush=True)
    elif mode == "reduce":                       # pool the banked (m,s) files
        reduce_blocks(int(sys.argv[2]))
    elif mode == "block":                        # fir job-array unit
        L = (int(sys.argv[2]) if len(sys.argv) > 2
             else int(os.environ["FIB_L"]))
        if len(sys.argv) > 4:
            m, s = int(sys.argv[3]), int(sys.argv[4])
        elif "FIB_M" in os.environ and "FIB_S" in os.environ:
            m, s = int(os.environ["FIB_M"]), int(os.environ["FIB_S"])
        else:
            idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
            m, s, _, _ = block_list(L)[idx]
        run_block(L, m, s)
    else:
        raise SystemExit(f"unknown mode {mode!r} (measure|seam|reduce|block)")
