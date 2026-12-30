"""
ETH matrix elements in the untwisted Fibonacci chain (the note, supplementary/note/categorical_eth_note.tex).

Per (momentum k, W_tau) block at k != 0, L/2 (no parity subtlety; k and -k
are PK-copies, so only k = 1..L/2-1 are kept as independent data):
eigenvectors of the block Hamiltonian, then matrix elements of the three
orbit-averaged observables {eps, c2, j} from eth_lib.

Runs lambda = 1.25 (chaotic) for L in ETH_SIZES and lambda = 0 (integrable
golden chain) at the largest size as the contrast.  Saves one npz per
(L, lambda) with per-block E / diagonals / off-diagonal (omega, |O|^2)
samples, for eth_plots.py.

Gates: [W, O] = 0 and block leakage of H and O (exact); GOE pipeline
sanity (ratio 2, Gamma = pi/2) once per run.

Run from fib_chain/:  python eth_untwisted.py
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from fib_syk_lib import Chain
from fib_chain_L22 import (build_H_sparse, build_Wtau, fib_states_int,
                           momentum_orbits, momentum_basis, wtau_split)
from eth_lib import (untwisted_observables, block_record, goe_pipeline_sanity)

ETH_SIZES = (14, 16, 18, 20)
LAMBDA = 1.25
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def W_apply(W, X, chunk=512):
    """W (real sparse) @ X (complex dense), chunked, WITHOUT the complex
    upcast copy of W's data (25 GB at L = 24: 1.5e9 nnz)."""
    out = np.empty(X.shape, dtype=complex)
    for c0 in range(0, X.shape[1], chunk):
        sl = slice(c0, min(X.shape[1], c0 + chunk))
        out[:, sl] = W @ np.ascontiguousarray(X[:, sl].real) \
            + 1j * (W @ np.ascontiguousarray(X[:, sl].imag))
    return out


def wtau_split_real(V, W):
    """wtau_split with W kept real (memory-safe at L >= 24)."""
    WV = W_apply(W, V)
    Wb = V.conj().T @ WV
    WV = None
    Wb = 0.5 * (Wb + Wb.conj().T)
    w, U = la.eigh(Wb)
    return V @ U[:, w > 0], V @ U[:, w <= 0]


def run_L(L, lam, out_prefix="eth_untw"):
    t0 = time.time()
    ch = Chain(L)
    states = ch.states
    N = ch.D
    print(f"\n=== untwisted L = {L}, lambda = {lam}: dim = {N} ===")
    H = build_H_sparse(L, lam, states).astype(complex)
    Wpath = f"Wtau_L{L}.npz"
    W = sp.load_npz(Wpath) if os.path.exists(Wpath) else build_Wtau(L, states)
    obs = untwisted_observables(ch)

    # gates: observables commute with W, don't commute with H
    rng = np.random.default_rng(7)
    Z = rng.standard_normal((N, 4)) + 1j * rng.standard_normal((N, 4))
    for name, O in obs.items():
        gate(f"[W, {name}] = 0",
             np.linalg.norm(W_apply(W, O @ Z) - O @ W_apply(W, Z))
             / np.linalg.norm(O @ Z))
        nc = np.linalg.norm(H @ (O @ Z) - O @ (H @ Z)) / np.linalg.norm(O @ Z)
        print(f"  [info] ||[H, {name}]Z|| / ||{name}Z|| = {nc:.3f} "
              f"(must be O(1): not conserved)")

    orbits, idx = momentum_orbits(states, L)
    data = {}
    kept = 0
    for k_idx in range(1, (L + 1) // 2):
        if 2 * k_idx == L:
            continue
        V = momentum_basis(orbits, k_idx, L, N)
        if V is None:
            continue
        Vplus, Vminus = wtau_split_real(V, W)
        V = None                    # free the D x n_k basis (7 GB at L=24)
        for Vs, wlab in ((Vplus, "W+"), (Vminus, "W-")):
            nb = Vs.shape[1]
            if nb < 20:
                continue
            HV = H @ Vs
            Hb = Vs.conj().T @ HV
            leak = np.linalg.norm(HV - Vs @ Hb) / np.linalg.norm(Hb)
            del HV                  # free D x nb before block_record
            if leak > 1e-9:
                FAILS.append(f"L={L} k={k_idx} {wlab} H-leak {leak:.1e}")
            E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
            lab = f"k{k_idx}{wlab}"
            data[f"{lab}|E"] = E
            for name, O in obs.items():
                rec = block_record(E, U, Vs, O, rng=rng)
                if rec["leak"] > 1e-9:
                    FAILS.append(f"L={L} {lab} {name} O-leak {rec['leak']:.1e}")
                if rec["imag_diag"] > 1e-9:
                    FAILS.append(f"L={L} {lab} {name} imag diag")
                data[f"{lab}|{name}|diag"] = rec["diag"]
                data[f"{lab}|{name}|om"] = rec["om"]
                data[f"{lab}|{name}|o2"] = rec["o2"]
                data[f"{lab}|{name}|win"] = np.array(rec["window"])
            kept += nb
        print(f"  k = {k_idx} done ({time.time()-t0:.0f}s)")
    fname = f"{out_prefix}_L{L}_lam{lam}.npz"
    np.savez_compressed(fname, **data)
    print(f"  kept {kept} states in {len(data)} arrays -> {fname} "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ratio, gam = goe_pipeline_sanity()
    print(f"GOE pipeline sanity: Sigma2_d/Sigma2_od = {ratio:.3f} (expect 2), "
          f"Gamma = {gam:.4f} (expect pi/2 = {np.pi/2:.4f})")
    # ratio has an O(1/n) upward bias + noise for the projector observable
    if abs(ratio - 2) > 0.45 or abs(gam - np.pi / 2) > 0.12:
        FAILS.append("GOE pipeline sanity")

    if len(sys.argv) > 1:               # explicit sizes: lambda=1.25 only
        for L in [int(a) for a in sys.argv[1:]]:
            run_L(L, LAMBDA)
    else:
        for L in ETH_SIZES:
            run_L(L, LAMBDA)
        run_L(max(ETH_SIZES), 0.0)      # integrable contrast
        run_L(max(ETH_SIZES) - 2, 0.0)  # (for size trend of the contrast)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
