"""
Memory-frugal open tau-string driver
(the untwisted-only charged-sector ETH statistics: cross-channel W+<->W-
and within-channel W- -> W-, W+ -> W+ matrix elements of the open string,
the small-omega Gamma statistic -> pi/2, channel strengths).  Large-L analog
of eth_charged_string.run_L, targeting L ~ 28-30.

Physics (UNCHANGED from eth_charged_string.py): the open tau-string
S_[a,a+r-1] (bare endpoints), Hermitized and translation-orbit-averaged into
O_str(r) = (1/L) sum_n T^n [(S+S^T)/2] T^{-n}, commutes with T (momentum-
block-diagonal) but carries W_tau charge and connects the W=+phi ("+") and
W=-1/phi ("-") sectors.  Per momentum block k the statistics come from the
pm (cross), mm, pp (within) matrix elements of O_str in the energy
eigenbasis, windowed to the central 50% of each W-sector and pooled over k.

WHAT IS FRUGAL HERE (vs the dense eth_charged_string.py, which enumerates
states via itertools.product (O(2^L)), builds the FULL sparse W_tau via
build_Wtau, and materialises the FULL Vp, Vm = wtau_split(V, W) eigenvector
blocks before two separate dense eigh calls per k):

  1.  STATE ENUMERATION by DP (fib_eth_lowmem.fib_states_recursive, O(D))
      instead of the O(2^L) fib_states_int -- infeasible past L~24 (2^28
      alone is 2.7e8 Python-level admissibility checks).  Verified to give
      the IDENTICAL sorted state array as Chain(L).states at L=10..18.

  2.  NO FULL W_tau.  build_Wtau's nnz grows ~5.83x per +2L (~3.6 TB at
      L=30, fib_eth_lowmem's docstring) -- never construct it.  Instead the
      SPARSE momentum basis (momentum_basis_sparse) is diagonalized ONCE per
      k -- both W-sectors together, since [H, W_tau] = 0 so the generic
      (non-degenerate at lambda=1.25) H-eigenbasis is automatically a W_tau
      eigenbasis -- and sectors are split AFTER THE FACT by the cheap "flux
      label" trick (fib_eth_lowmem.flux_labels): the W_tau charge of every
      eigenvector from a SINGLE wtau_row lookup, no D x D operator ever
      built.  Confirmed clean (no ambiguous labels) at L=20,22,24,26.

  3.  WINDOW-ONLY EIGENVECTORS.  Per sector, only the central-50% window
      columns are mapped back to full space, B_win = V @ U[:, window]
      (D x n_win); the FULL per-sector eigenvalue arrays (nb floats each,
      trivial memory) are kept for the exact rho/span bookkeeping, so the
      window commutes with the sandwich exactly:
          B_win^H (O B_win) == (B^H (O B))[window, window]
      and pooled Gamma/strength reproduce the dense run to floating-point
      associativity (~1e-8 relative), not merely approximately.

  4.  O_str CACHED PER (L, r).  string_arc + orbit_average is r-dependent
      and reused across all k of a given L -- built once (`string` mode),
      saved to eth_string_O_L{L}_r{r}.npz, loaded by every k-task.  (In
      practice this precompute is cheap even uncached: ~110s at L=30,
      measured by extrapolating the L=14..20 timings -- unlike the analogous
      twisted-sector seam of fib_chirality_lowmem.py, it is NOT the bottleneck here.)

CORRECTED MEMORY SCALING (important -- see the sbatch comments and the
report): the note's "~15 GB/block at L=28" estimate is a significant
UNDERESTIMATE.  It used the untwisted dimension as the Fibonacci number
(317,811) when the true ring dimension is the LUCAS number (710,647 at
L=28 -- confirmed against fib_states_recursive/Chain(L).states), and it
assumed the window size n_win stays of order a few thousand regardless of
L, when in fact n_win = (central 50% of one W-sector of a momentum block)
grows GEOMETRICALLY with L at essentially the same ~phi^2-per-+2L rate as
the Hilbert space itself (measured: n_win(minus sector, k=1) = 272, 650,
1561, 3774 at L = 20, 22, 24, 26 -- ratios 2.39, 2.40, 2.40, i.e. the
"~3000, roughly L-independent" assumption in the note is simply wrong).
Direct measurement at L=26 (k=1): nb=10420, split +2871/-7549 (~72% minus,
stable across L), n_win(minus)=3774 -> B_win(minus) = 16.4 GB (matches the
extrapolation from L=20-24 to <1%).  Extrapolating the SAME measured
scaling to L=28: B_win(minus) ~ 105 GB, B_win(plus) ~ 40 GB, so a
peak-per-block (holding both windows + one O@B_win transient) of order
~250 GB -- a "fir standard node" job, NOT the "--mem=64G" the note
suggested.  L=30 extrapolates to nb=62017 (> the 46341 ILP64 threshold,
correctly triggering the ILP64 zheevr path) and B_win(minus) ~ 670 GB,
peak ~1.5-2 TB -- LARGEMEM territory, or a further chunked-window
optimization not implemented here.  See the sbatch file for the corrected
--mem guidance.

Validation: `python eth_string_lowmem.py validate L [r1 r2 ...]` runs BOTH
the dense eth_charged_string.run_L and this frugal pipeline at the SAME L
and diffs pooled Gamma/strength per (r, channel).

Modes:
    measure   L [r1 r2 ...]     -- all-k in one process (small/medium L)
    string    L [r1 r2 ...]     -- prebuild + cache O_str(r) only
    block     L r k             -- job-array unit: one momentum k
    reduce    L r                -- pool the banked k-files, print Gamma/strength
    validate  L [r1 r2 ...]     -- frugal vs dense at small L, diff table

Run from ETH/code/ (or anywhere -- the path shim below is __file__-relative,
same as fib_chirality_lowmem.py):
    python eth_string_lowmem.py validate 16
"""

import numpy as np
import scipy.sparse as sp
import os
import sys
import time

# --- path shim: the charged-sector modules assume the old flat layout.  On
#     fir every dependency is staged FLAT beside this file, so _HERE (and the
#     CWD the job runs from) suffice; the repo-relative + dev-machine paths
#     are added ONLY when they exist (Mac checkout), never required. ---
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.getcwd(),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.join(_HERE, "..", "..", "exploration")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_chain_L22 import build_H_sparse                          # noqa: E402
from fib_eth_lowmem import (fib_states_recursive, momentum_orbits,  # noqa: E402
                            momentum_basis_sparse, flux_labels,
                            eigh_lowmem)
from eth_charged_string import (string_arc, shift_perm,           # noqa: E402
                                orbit_average, small_omega)
from eth_string_multiplets import win                             # noqa: E402

LAMBDA = 1.25
CHANNELS = ("pm", "mm", "pp")


# ------------------------------------------------------------ per-L precompute

def precompute(L, verbose=True):
    """States (DP enumeration, O(D)), sparse H, momentum orbits, shift perm --
    everything shared across momentum blocks and r.  Cheap (seconds through
    L=30, see module docstring); rebuilt fresh by every job-array task since
    none of it needs caching (unlike the twisted-sector seam of fib_chirality_lowmem.py)."""
    t0 = time.time()
    states = fib_states_recursive(L)
    N = states.size
    index = {int(s): i for i, s in enumerate(states)}
    H = build_H_sparse(L, LAMBDA, states).astype(complex)
    orbits, _ = momentum_orbits(states, L)
    T = shift_perm(L, states, index)
    if verbose:
        print(f"  [precompute] L={L} D={N} ({time.time()-t0:.1f}s)", flush=True)
    return {"L": L, "states": states, "index": index, "N": N,
            "H": H, "orbits": orbits, "T": T}


def get_Ostr(ctx, r, cache_dir=None, verbose=True):
    """The bare-endpoint open tau-string S_[0,r-1], Hermitized + translation-
    orbit-averaged (eth_charged_string.string_arc + orbit_average).  r-
    dependent, reused by every k -- cached to disk when cache_dir is given."""
    L = ctx["L"]
    fn = (os.path.join(cache_dir, f"eth_string_O_L{L}_r{r}.npz")
          if cache_dir else None)
    if fn and os.path.exists(fn):
        O = sp.load_npz(fn).astype(complex)
        if verbose:
            print(f"  [O_str] L={L} r={r} loaded from cache", flush=True)
        return O
    t0 = time.time()
    S = string_arc(L, ctx["states"], ctx["index"], 0, r)
    O = orbit_average(S, ctx["T"], L).astype(complex)
    if fn:
        os.makedirs(cache_dir, exist_ok=True)
        sp.save_npz(fn, O)
    if verbose:
        print(f"  [O_str] L={L} r={r} built ({time.time()-t0:.2f}s)", flush=True)
    return O


# ---------------------------------------------------- frugal per-k block

def momentum_block_window(ctx, k, wfrac=0.5):
    """ONE momentum block, frugally: sparse momentum basis -> dense Hb ->
    ONE eigh (both W-sectors together) -> flux-label split -> per-sector FULL
    eigenvalue array (cheap, kept for exact rho/span bookkeeping) + CENTRAL-
    WINDOW eigenvectors mapped back to full space, B_win = V @ U[:, window]
    (D x n_win).  Mirrors eth_charged_string.channel_data's Ep/Em/Bp/Bm but
    without ever building the full W_tau operator."""
    L, states, N = ctx["L"], ctx["states"], ctx["N"]
    V, row_col, row_amp = momentum_basis_sparse(ctx["orbits"], k, L, N)
    if V is None:
        return None
    Vh = V.conj().T.tocsr()
    Hb = (Vh @ (ctx["H"] @ V)).toarray()
    Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = eigh_lowmem(Hb, overwrite_a=True)
    del Hb
    sec, clean, nfree, wvals = flux_labels(V, U, states, L, row_col, row_amp)
    if not clean:
        bad = int(np.sum(sec == 0))
        print(f"    WARNING k={k}: flux labels not clean, "
              f"{bad}/{len(sec)} ambiguous", flush=True)
    out = {}
    for lab, tag in ((+1, "p"), (-1, "m")):
        idx = np.where(sec == lab)[0]
        if idx.size < 4:
            out[tag] = None
            continue
        Es = E[idx]
        order = np.argsort(Es)
        Es_sorted = Es[order]
        lo, hi = win(Es_sorted, wfrac)
        win_cols = idx[order][lo:hi]
        B_win = np.asarray(V @ U[:, win_cols])
        out[tag] = {"E_full": Es_sorted, "E_win": Es_sorted[lo:hi],
                    "B_win": B_win}
    del U
    return out


def channel_matrix_elements(blk, O):
    """pm/mm/pp windowed (omega, |M|^2), mirroring
    eth_charged_string.window_pairs (diag_skip on the square mm/pp blocks).
    O @ B_win is built once per sector and reused for both channels sharing
    that ket (mm and pm both use O @ Bm; pp uses O @ Bp)."""
    out = {}
    Bp = blk["p"]["B_win"] if blk["p"] else None
    Bm = blk["m"]["B_win"] if blk["m"] else None
    Ep = blk["p"]["E_win"] if blk["p"] else None
    Em = blk["m"]["E_win"] if blk["m"] else None
    if Bm is not None:
        OBm = O @ Bm
        if Bp is not None:
            M = Bp.conj().T @ OBm
            om = np.abs(Ep[:, None] - Em[None, :])
            out["pm"] = (om.ravel(), (np.abs(M) ** 2).ravel())
        Mmm = Bm.conj().T @ OBm
        n = len(Em)
        mask = ~np.eye(n, dtype=bool)
        om = np.abs(Em[:, None] - Em[None, :])
        out["mm"] = (om[mask], (np.abs(Mmm) ** 2)[mask])
        del OBm
    if Bp is not None:
        OBp = O @ Bp
        Mpp = Bp.conj().T @ OBp
        n = len(Ep)
        mask = ~np.eye(n, dtype=bool)
        om = np.abs(Ep[:, None] - Ep[None, :])
        out["pp"] = (om[mask], (np.abs(Mpp) ** 2)[mask])
        del OBp
    return out


def block_meta(blk):
    """rho ingredients + the (sector -) nb/span reference used by
    small_omega -- eth_charged_string.run_L always references the MINUS
    sector's full length/span for the omega cutoff scale, regardless of
    channel; mirrored exactly here (not "fixed")."""
    def spanfrac(Ef):
        n = len(Ef)
        return Ef[int(0.75 * n)] - Ef[int(0.25 * n)]
    Ep_full = blk["p"]["E_full"] if blk["p"] else None
    Em_full = blk["m"]["E_full"] if blk["m"] else None
    rho = {}
    if Ep_full is not None and Em_full is not None:
        rA = 0.5 * len(Ep_full) / spanfrac(Ep_full)
        rB = 0.5 * len(Em_full) / spanfrac(Em_full)
        rho["pm"] = float(np.sqrt(rA * rB))
    if Em_full is not None:
        rho["mm"] = float(0.5 * len(Em_full) / spanfrac(Em_full))
    if Ep_full is not None:
        rho["pp"] = float(0.5 * len(Ep_full) / spanfrac(Ep_full))
    meta = {"nb_m": (len(Em_full) if Em_full is not None else 0),
            "span_m": (float(Em_full[-1] - Em_full[0])
                      if Em_full is not None else np.nan)}
    return rho, meta


def compute_k(ctx, O, k, wfrac=0.5):
    """One source momentum k: window-solve + channel sandwich + rho/meta."""
    blk = momentum_block_window(ctx, k, wfrac=wfrac)
    if blk is None:
        return None
    chans = channel_matrix_elements(blk, O)
    rho, meta = block_meta(blk)
    return {"chans": chans, "rho": rho, "meta": meta}


# ------------------------------------------------------------- pooling over k

def pool_results(results):
    """Pool per-k channel data exactly like eth_charged_string.run_L:
    concatenate (omega, |M|^2), average rho over k, and feed small_omega the
    MINUS-sector nb/span (same reference for every channel)."""
    pooled = {}
    for chn in CHANNELS:
        oms = [r["chans"][chn][0] for r in results if chn in r["chans"]]
        o2s = [r["chans"][chn][1] for r in results if chn in r["chans"]]
        rhos = [r["rho"][chn] for r in results if chn in r["rho"]]
        if not oms:
            continue
        om = np.concatenate(oms)
        o2 = np.concatenate(o2s)
        rbar = float(np.mean(rhos))
        nspac = int(np.mean([r["meta"]["nb_m"] for r in results]))
        spans = float(np.mean([r["meta"]["span_m"] for r in results]))
        s2, gam = small_omega(om, o2, nspac // 2, spans / 2)
        pooled[chn] = {"rho": rbar, "s2": s2, "gamma": gam,
                       "strength": rbar * float(np.nanmean(o2)),
                       "npairs": int(om.size)}
    return pooled


# --------------------------------------------------------- measure (all-k)

def measure(L, r_list, ks=None, cache_dir=None, verbose=True):
    """All-in-one (validation / small-medium L) driver: loop the source
    momenta for each r, pool the bare + strength statistics."""
    ctx = precompute(L, verbose=verbose)
    if ks is None:
        ks = [k for k in range(1, (L + 1) // 2) if 2 * k != L]
    scan = {}
    for r in r_list:
        O = get_Ostr(ctx, r, cache_dir=cache_dir, verbose=verbose)
        t0 = time.time()
        results = []
        for k in ks:
            res = compute_k(ctx, O, k)
            if res is not None:
                results.append(res)
        pooled = pool_results(results)
        scan[r] = pooled
        if verbose:
            msg = "  ".join(
                f"{chn}: Gamma={pooled[chn]['gamma']:.4f} "
                f"strength={pooled[chn]['strength']:.3e}"
                for chn in CHANNELS if chn in pooled)
            print(f"  L={L} r={r}: {msg}  ({time.time()-t0:.0f}s)", flush=True)
    return scan


# -------------------------------------------------- job-array (fir) interface

def prebuild_string(L, r_list, out_dir="."):
    """`string` mode: prebuild + cache O_str(r) for every r, once per L."""
    ctx = precompute(L, verbose=True)
    for r in r_list:
        get_Ostr(ctx, r, cache_dir=out_dir, verbose=True)


def run_block(L, r, k, out_dir="."):
    """`block` mode: ONE (r, k) job-array unit.  Loads the O_str cache (or
    builds+saves it if this is the first task to need it), computes the
    windowed channel data, writes eth_string_L{L}_r{r}_k{k}.npz."""
    ctx = precompute(L, verbose=True)
    O = get_Ostr(ctx, r, cache_dir=out_dir, verbose=True)
    fn = os.path.join(out_dir, f"eth_string_L{L}_r{r}_k{k}.npz")
    t0 = time.time()
    res = compute_k(ctx, O, k)
    if res is None:
        np.savez(fn, empty=True, L=L, r=r, k=k)
        print(f"  k={k}: empty momentum block -> {fn}", flush=True)
        return
    payload = {"L": L, "r": r, "k": k,
              "nb_m": res["meta"]["nb_m"], "span_m": res["meta"]["span_m"]}
    for chn, (om, o2) in res["chans"].items():
        payload[f"om_{chn}"] = om
        payload[f"o2_{chn}"] = o2
    for chn, v in res["rho"].items():
        payload[f"rho_{chn}"] = v
    np.savez_compressed(fn, **payload)
    print(f"  k={k}: saved -> {fn} ({time.time()-t0:.0f}s)", flush=True)


def reduce_blocks(L, r, in_dir="."):
    """`reduce` mode: collect eth_string_L{L}_r{r}_k*.npz and pool exactly
    like `measure`/pool_results, print the Gamma/strength summary."""
    import glob
    results = []
    for fn in sorted(glob.glob(
            os.path.join(in_dir, f"eth_string_L{L}_r{r}_k*.npz"))):
        d = np.load(fn)
        if "empty" in d.files:
            continue
        chans = {chn: (d[f"om_{chn}"], d[f"o2_{chn}"]) for chn in CHANNELS
                 if f"om_{chn}" in d.files}
        rho = {chn: float(d[f"rho_{chn}"]) for chn in CHANNELS
               if f"rho_{chn}" in d.files}
        meta = {"nb_m": int(d["nb_m"]), "span_m": float(d["span_m"])}
        results.append({"chans": chans, "rho": rho, "meta": meta})
    pooled = pool_results(results)
    print(f"L={L} r={r}: nblocks={len(results)}  (pi/2 = {np.pi/2:.4f})")
    for chn in CHANNELS:
        if chn in pooled:
            p = pooled[chn]
            print(f"  {chn}: Gamma={p['gamma']:.4f}  "
                  f"strength={p['strength']:.4e}  npairs={p['npairs']}")
    return pooled


# ------------------------------------------------------------------ validate

def validate(L, r_list=None, tol=1e-6):
    """Frugal vs dense: run BOTH eth_charged_string.run_L (dense) and this
    module's `measure` (frugal) at the SAME L, r_list, and diff the pooled
    Gamma/strength per (r, channel).  Prints the diff table; does not claim
    success unless every entry is within tol."""
    import eth_charged_string as ecs
    if r_list is None:
        r_list = {16: (2, 3, 4, 5, 6, 7, 8),
                  18: (2, 3, 4, 5, 6, 7, 8, 9)}.get(L, (2, 3, 4, 5, 6))
    r_list = list(r_list)
    r_show = 6 if 6 in r_list else r_list[len(r_list) // 2]

    print(f"=== DENSE reference: eth_charged_string.run_L(L={L}) ===")
    dense_scan, _ = ecs.run_L(L, r_list, r_show)

    print(f"\n=== FRUGAL: eth_string_lowmem.measure(L={L}) ===")
    frugal_scan = measure(L, r_list, cache_dir=None, verbose=True)

    print(f"\n=== dense vs frugal diff table (L={L}, tol={tol:.0e}) ===")
    header = (f"{'r':>3} {'chn':>4} {'dense Gam':>10} {'frug Gam':>10} "
              f"{'|dGam|':>10} {'dense str':>11} {'frug str':>11} "
              f"{'|rel str|':>10}  ok")
    print(header)
    all_ok = True
    for r in r_list:
        for chn in CHANNELS:
            dg = dense_scan[r][chn]["gamma"]
            fg = frugal_scan[r][chn]["gamma"]
            ds = dense_scan[r][chn]["strength"]
            fs = frugal_scan[r][chn]["strength"]
            gdiff = abs(dg - fg)
            rel = abs(ds - fs) / abs(ds) if ds != 0 else abs(ds - fs)
            ok = (gdiff < tol) and (rel < tol)
            all_ok &= ok
            print(f"{r:>3} {chn:>4} {dg:>10.6f} {fg:>10.6f} {gdiff:>10.2e} "
                  f"{ds:>11.4e} {fs:>11.4e} {rel:>10.2e}  "
                  f"{'OK' if ok else 'FAIL'}")
    print(f"\n{'ALL MATCH -- frugal reproduces dense' if all_ok else 'MISMATCH DETECTED -- DO NOT TRUST FRUGAL'} "
          f"(tol={tol:.0e})")
    return all_ok, dense_scan, frugal_scan


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "block"
    if mode == "measure":
        L = int(sys.argv[2])
        r_list = [int(a) for a in sys.argv[3:]] or [6]
        measure(L, r_list, cache_dir=".")
    elif mode == "string":
        L = int(sys.argv[2])
        r_list = [int(a) for a in sys.argv[3:]] or [6]
        prebuild_string(L, r_list, out_dir=".")
    elif mode == "block":
        L = (int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ["FIB_L"]))
        r = (int(sys.argv[3]) if len(sys.argv) > 3
             else int(os.environ.get("FIB_R", 6)))
        k = (int(sys.argv[4]) if len(sys.argv) > 4
             else int(os.environ["SLURM_ARRAY_TASK_ID"]))
        run_block(L, r, k)
    elif mode == "reduce":
        L = int(sys.argv[2])
        r = int(sys.argv[3]) if len(sys.argv) > 3 else 6
        reduce_blocks(L, r)
    elif mode == "validate":
        L = int(sys.argv[2])
        r_list = [int(a) for a in sys.argv[3:]] or None
        validate(L, r_list)
    else:
        raise SystemExit(f"unknown mode {mode!r} "
                         "(measure|string|block|reduce|validate)")
