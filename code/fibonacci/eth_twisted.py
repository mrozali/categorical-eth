"""
ETH matrix elements in the canonical twisted sectors (the note, supplementary/note/categorical_eth_note.tex).

Per (canonical tube sector, momentum) block of H_tw^cat(lambda = 1.25) on
the marked-defect chain (M = L+1 links): Z_{5L} character projection as in
twisted_sparse_stats.py (m mod 5 = 0/2/3 <-> sectors 1/2/3),
now keeping eigenvectors, then matrix elements of the T_tw-orbit-averaged
observables {eps, c2, j} from eth_lib.

Gates: [T, O] = 0 (monodromy transparency), [W, O] = 0, block leakage of
H and O, sector dims (F_{L+1}, F_L, F_L), completeness sum(nb) = dim.

Run from fib_chain/:  python eth_twisted.py
"""

import numpy as np
import scipy.sparse as sp
import os, sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "exploration")
from fib_syk_lib import fib
from fib_chain_L22 import build_Wtau
from twisted_sparse_stats import build_sparse
from eth_lib import twisted_observables, block_record

ETH_SIZES = (12, 14, 16, 18)
LAMBDA = 1.25
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def run_L(L, lam, do_W=True, out_prefix="eth_tw"):
    t0 = time.time()
    ch, T, H = build_sparse(L, lam)
    D = ch.D
    FL, FL1 = fib(L), fib(L + 1)
    print(f"\n=== twisted L = {L}, lambda = {lam}: dim = {D} ===")
    obs = twisted_observables(ch, T, L)

    rng = np.random.default_rng(11)
    Z = rng.standard_normal((D, 4)) + 1j * rng.standard_normal((D, 4))
    for name, O in obs.items():
        gate(f"[T, {name}] = 0", np.linalg.norm(T @ (O @ Z) - O @ (T @ Z))
             / np.linalg.norm(O @ Z))
        nc = np.linalg.norm(H @ (O @ Z) - O @ (H @ Z)) / np.linalg.norm(O @ Z)
        print(f"  [info] ||[H_tw, {name}]Z|| / ||{name}Z|| = {nc:.3f}")
    if do_W:
        W = build_Wtau(L + 1, ch.states, verbose=False).astype(complex)
        for name, O in obs.items():
            gate(f"[W, {name}] = 0", np.linalg.norm(W @ (O @ Z) - O @ (W @ Z))
                 / np.linalg.norm(O @ Z))

    fiveL = 5 * L
    sector_of = {0: 1, 2: 2, 3: 3}
    data = {}
    dims = {1: 0, 2: 0, 3: 0}
    tot = 0
    t1 = time.time()
    for m in range(fiveL):
        if m % 5 not in sector_of:
            continue
        i = sector_of[m % 5]
        n_target = (FL1 if i == 1 else FL) // L
        ncols = n_target + 30
        Zb = (rng.standard_normal((D, ncols))
              + 1j * rng.standard_normal((D, ncols)))
        theta = 2 * np.pi * m / fiveL
        acc = np.zeros_like(Zb)
        cur = Zb
        for n in range(fiveL):
            acc += np.exp(-1j * theta * n) * cur
            if n < fiveL - 1:
                cur = T @ cur
        Zb = cur = None            # free 2 x (D x ncols) before orthon.
        # CholeskyQR2-style orthonormalization: memory-lean replacement
        # for the SVD (whose gesdd workspace killed the L = 24 run);
        # rank cut on Gram eigenvalues = squared singular values.
        Gm = acc.conj().T @ acc
        wg, Vg = np.linalg.eigh(0.5 * (Gm + Gm.conj().T))
        nb = int(np.sum(wg > 1e-14 * wg[-1]))
        Q = acc @ (Vg[:, -nb:] / np.sqrt(wg[-nb:]))
        acc = None
        G2 = Q.conj().T @ Q
        Q = Q @ np.linalg.inv(np.linalg.cholesky(
            0.5 * (G2 + G2.conj().T)).conj().T)
        HQ = H @ Q
        Hb = Q.conj().T @ HQ
        leak = np.linalg.norm(HQ - Q @ Hb) / np.linalg.norm(Hb)
        if leak > 1e-8:
            FAILS.append(f"L={L} m={m} H-leak {leak:.1e}")
        E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
        lab = f"s{i}m{m}"
        data[f"{lab}|E"] = E
        for name, O in obs.items():
            rec = block_record(E, U, Q, O, rng=rng)
            if rec["leak"] > 1e-8:
                FAILS.append(f"L={L} {lab} {name} O-leak {rec['leak']:.1e}")
            if rec["imag_diag"] > 1e-8:
                FAILS.append(f"L={L} {lab} {name} imag diag")
            data[f"{lab}|{name}|diag"] = rec["diag"]
            data[f"{lab}|{name}|om"] = rec["om"]
            data[f"{lab}|{name}|o2"] = rec["o2"]
            data[f"{lab}|{name}|win"] = np.array(rec["window"])
        dims[i] += nb
        tot += nb
    print(f"  blocks done in {time.time()-t1:.0f}s; total = {tot} (dim {D}); "
          f"sector dims {dims} (predict ({FL1}, {FL}, {FL}))")
    if tot != D:
        FAILS.append(f"L={L} completeness {tot} != {D}")
    if (dims[1], dims[2], dims[3]) != (FL1, FL, FL):
        FAILS.append(f"L={L} sector dims {dims}")
    fname = f"{out_prefix}_L{L}_lam{lam}.npz"
    np.savez_compressed(fname, **data)
    print(f"  -> {fname} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    for L in ETH_SIZES:
        run_L(L, LAMBDA, do_W=(L <= 16))
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
