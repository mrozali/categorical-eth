"""Fidelity susceptibility, UNTWISTED sectors, frugal per-momentum-block driver
for the Fir job arrays (large L: 22-26).  Mirrors eth_string_lowmem.py.

  g_n = sum_{m != n} |<m|V|n>|^2 / (E_m - E_n)^2,    V = H_NNN = dH/dlambda,

computed per (k, W+-) block with ALL block levels as denominators (the FS
needs the whole block, not a window; only the REPORTED n are windowed).
Everything stays inside the D_k-dimensional momentum block: the momentum
basis is sparse, Hb and Vb are dense D_k x D_k, ONE eigh, V sandwiched in the
eigenbasis -- no map-back to the full D-dimensional space (cheaper than the
string job).  Per-block payload is small (per-level g_n, local scale gbar_n,
energies, and the diagonal/off-diagonal variance profile for the ETH surrogate).

Memory per task ~ 3 dense D_k x D_k complex matrices; D_k ~ D/L:
  L=22 (D~39603): D_k ~ 1.8e3 -> ~0.2 GB;   L=24: D_k ~ 4.3e3 -> ~1 GB;
  L=26: D_k ~ 1.0e4 -> ~5 GB;  L=28: D_k ~ 2.5e4 -> ~30 GB (needs big-mem node).

Usage (block mode, one task per k; k = SLURM_ARRAY_TASK_ID or arg):
  FIB_L=24 python eth_fs_lowmem.py block            # k from SLURM_ARRAY_TASK_ID
  python eth_fs_lowmem.py block 24 7                # explicit L k
  python eth_fs_lowmem.py all 22                    # serial, all k (Mac test)
  python eth_fs_lowmem.py merge 24 [dir]            # merge per-k npz -> summary
Output: eth_fs_L{L}_lam{lam}_k{k}.npz in --out (default cwd).
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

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
from eth_string_multiplets import win                             # noqa: E402

LAMBDA = float(os.environ.get("FIB_LAM", "1.25"))
OUT = os.environ.get("FIB_OUT", ".")
WFRAC = 0.5
NBINS = 40


# ------------------------------------------------------------ per-L precompute
def precompute(L, lam=LAMBDA, verbose=True):
    t0 = time.time()
    states = fib_states_recursive(L)
    N = states.size
    H = build_H_sparse(L, lam, states).astype(complex)
    # V = dH/dlambda (build_H_sparse is exactly linear in lambda, checked 1e-15)
    V = (build_H_sparse(L, 1.0, states) - build_H_sparse(L, 0.0, states)).astype(complex)
    orbits, _ = momentum_orbits(states, L)
    if verbose:
        print(f"  [precompute] L={L} D={N} lam={lam} ({time.time()-t0:.1f}s)",
              flush=True)
    return {"L": L, "states": states, "N": N, "H": H, "V": V, "orbits": orbits,
            "lam": lam}


# ------------------------------------------------------------ one block
def fs_block(ctx, k, wfrac=WFRAC, nbins=NBINS, verbose=True):
    """One momentum block: eigh inside the block, sandwich V, split by flux
    label, per-sector FS of every level with all block levels as denominators."""
    L, states, N = ctx["L"], ctx["states"], ctx["N"]
    t0 = time.time()
    Vm, row_col, row_amp = momentum_basis_sparse(ctx["orbits"], k, L, N)
    if Vm is None:
        return None
    Vh = Vm.conj().T.tocsr()
    Hb = (Vh @ (ctx["H"] @ Vm)).toarray(); Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = eigh_lowmem(Hb, overwrite_a=True)
    del Hb
    Vb = (Vh @ (ctx["V"] @ Vm)).toarray(); Vb = 0.5 * (Vb + Vb.conj().T)
    M = U.conj().T @ (Vb @ U)                     # V in the block eigenbasis
    del Vb
    M = 0.5 * (M + M.conj().T)
    sec, clean, nfree, wvals = flux_labels(Vm, U, states, L, row_col, row_amp)
    del U
    out = {"k": k, "Dk": len(E), "clean": bool(clean)}
    for lab, tag in ((+1, "p"), (-1, "m")):
        idx = np.where(sec == lab)[0]
        if idx.size < 12:
            continue
        Es = E[idx]; order = np.argsort(Es); idx = idx[order]; Es = Es[order]
        Ms = M[np.ix_(idx, idx)]                  # sector-diagonal by symmetry
        A2 = np.abs(Ms) ** 2
        dE = Es[:, None] - Es[None, :]; np.fill_diagonal(dE, np.inf)
        g_all = (A2 / dE ** 2).sum(axis=1)
        lo, hi = win(Es, wfrac)
        # local-scale profile from the window rows
        om = np.abs(dE[lo:hi, :]).ravel(); a2 = A2[lo:hi, :].ravel()
        keep = np.isfinite(om) & (om > 1e-12)
        om, a2 = om[keep], a2[keep]
        edges = np.quantile(om, np.linspace(0, 1, nbins + 1))
        bidx = np.clip(np.digitize(om, edges) - 1, 0, nbins - 1)
        prof = np.array([a2[bidx == b].mean() if np.any(bidx == b) else 0.0
                         for b in range(nbins)])
        cent = 0.5 * (edges[1:] + edges[:-1])
        gbar = np.empty(hi - lo)
        for ii, n in enumerate(range(lo, hi)):
            omn = np.abs(Es - Es[n]); omn[n] = np.inf
            s = np.interp(np.minimum(omn, cent[-1]), cent, prof); s[n] = 0.0
            gbar[ii] = (s / omn ** 2).sum()
        # sector leakage check: V should be block-diagonal in the flux label
        other = np.where(sec == -lab)[0]
        leak = (np.abs(M[np.ix_(idx, other)]).max() if other.size else 0.0)
        out[tag] = {"E_full": Es, "g_full": g_all, "lo": lo, "hi": hi,
                    "g_win": g_all[lo:hi], "gbar_win": gbar,
                    "prof_cent": cent, "prof_val": prof,
                    "ndeg": int(np.sum(np.diff(Es) < 1e-9)),
                    "leak": float(leak), "n": int(idx.size)}
    if verbose:
        npl = out.get("p", {}).get("n", 0); nmi = out.get("m", {}).get("n", 0)
        print(f"    k={k}: Dk={len(E)} (W+ {npl}, W- {nmi}), clean={clean}, "
              f"{time.time()-t0:.1f}s", flush=True)
    return out


def save_block(ctx, k, blk, out_dir=OUT):
    L, lam = ctx["L"], ctx["lam"]
    fn = os.path.join(out_dir, f"eth_fs_L{L}_lam{lam}_k{k}.npz")
    if blk is None:
        np.savez(fn, empty=True, L=L, lam=lam, k=k); return fn
    payload = {"L": L, "lam": lam, "k": k, "Dk": blk["Dk"], "clean": blk["clean"]}
    for tag in ("p", "m"):
        if tag in blk:
            for key, val in blk[tag].items():
                payload[f"{tag}_{key}"] = val
    np.savez_compressed(fn, **payload)
    return fn


# ------------------------------------------------------------ merge/summary
def tail_exponent(x, q=0.9):
    xm = np.quantile(x, q); t = x[x > xm]
    if len(t) < 5:
        return np.nan, np.nan
    alpha = len(t) / np.sum(np.log(t / xm))
    return 1 + alpha, alpha / np.sqrt(len(t))


def merge(L, lam=LAMBDA, d="."):
    import glob
    files = sorted(glob.glob(os.path.join(d, f"eth_fs_L{L}_lam{lam}_k*.npz")))
    print(f"merge: {len(files)} block files for L={L} lam={lam}")
    for tag, lab in (("p", "W+"), ("m", "W-")):
        g, x, D, ndeg, leak = [], [], [], 0, 0.0
        for f in files:
            z = np.load(f)
            if "empty" in z.files or f"{tag}_g_win" not in z.files:
                continue
            g.append(z[f"{tag}_g_win"]); x.append(z[f"{tag}_g_win"] / z[f"{tag}_gbar_win"])
            D.append(int(z[f"{tag}_n"])); ndeg += int(z[f"{tag}_ndeg"])
            leak = max(leak, float(z[f"{tag}_leak"]))
        if not g:
            continue
        g = np.concatenate(g); x = np.concatenate(x)
        ex, err = tail_exponent(x)
        y = x / np.median(x)
        print(f"  {lab}: blocks={len(D)} D~{np.mean(D):.0f}  n={len(g)}  <g>={g.mean():.3e} "
              f"med g={np.median(g):.3e}  <x>={x.mean():.3f} med x={np.median(x):.3f}  "
              f"P(y>5)={np.mean(y>5):.4f} P(y>20)={np.mean(y>20):.5f}  "
              f"tail exp={ex:.2f}({err:.2f})  exact-degen={ndeg}  max leak={leak:.1e}")
    print("  (Sierant GOE law, y=x/med: P(y>5)=0.0974, P(y>20)=0.0228, tail exp=2)")


# ------------------------------------------------------------ main
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "block"
    if mode == "block":
        L = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ["FIB_L"])
        k = (int(sys.argv[3]) if len(sys.argv) > 3
             else int(os.environ["SLURM_ARRAY_TASK_ID"]))
        ctx = precompute(L)
        blk = fs_block(ctx, k)
        fn = save_block(ctx, k, blk)
        print(f"  saved {fn}", flush=True)
    elif mode == "all":
        L = int(sys.argv[2])
        ctx = precompute(L)
        for k in range(1, L // 2 + 1):
            blk = fs_block(ctx, k)
            save_block(ctx, k, blk)
        merge(L, ctx["lam"], OUT)
    elif mode == "merge":
        L = int(sys.argv[2])
        d = sys.argv[3] if len(sys.argv) > 3 else OUT
        merge(L, LAMBDA, d)
    else:
        raise SystemExit(f"unknown mode {mode}")
