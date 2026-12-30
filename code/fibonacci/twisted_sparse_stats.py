"""
Sparse port of the categorically complete twisted chain: converged
per-sector level statistics at L_phys = 18, 20 (22 optional).

Structure exploited:
  * H_tw(lambda) = sum_n T^n h_0 T^{-n} built by SPARSE conjugation
    iteration (each term stays local; only the seam-crossing terms pick
    up braid fill) -- no dense objects at any point;
  * T_tw generates Z_{5L} exactly (T^L = Pi_1 + e^{4pi i/5} Pi_2
    + e^{-4pi i/5} Pi_3 and z_i^5 = 1), so the (sector, momentum) blocks
    are character projectors P_theta = (1/5L) sum_n e^{-i n theta} T^n
    with theta = 2 pi m / (5L); the sector is m mod 5 (0 -> sector 1,
    2 -> sector 2, 3 -> sector 3; m = 1, 4 mod 5 empty);
  * block bases from P_theta applied to random batches (one T-sweep per
    block), rank-revealed by SVD; H projected per block, eigh, gap
    ratios.

Gates: sparse H == dense orbit H at L = 8, 10 (machine precision);
[T, H] and [W, H] via matvec sampling; block completeness sum(n_b) = dim;
per-block leakage ||H Q - Q H_b||; sector dims = (F_{L+1}, F_L, F_L);
sigma(2) == sigma(3).

References: <r>_GOE = 0.5307, GUE = 0.5996, Poisson = 0.3863.
"""

import numpy as np
import scipy.sparse as sp
import os, sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fib_syk_lib import Chain, phi, fib
from fib_chain_L22 import build_Wtau

FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def tau_cyc_sparse(ch):
    D, M = ch.D, ch.M
    rows = np.empty(D, dtype=np.int64)
    for col in range(D):
        s = ch.cfg[col]
        t = 0
        for b in range(M):
            t |= int(s[(b - 1) % M]) << b
        rows[col] = ch.index[t]
    return sp.csr_matrix((np.ones(D), (rows, np.arange(D))), shape=(D, D))


def build_sparse(L, lam):
    """Sparse T_tw and H_tw(lambda) on the marked-defect chain M = L+1."""
    ch = Chain(L + 1)
    tau = tau_cyc_sparse(ch)
    T = (ch.g(0).getH() @ tau).tocsr()
    P1 = (ch.e(1) / phi).tocsr()
    P2 = (ch.e(2) / phi).tocsr()
    h0 = (-P1 + 0.5 * lam * (P1 @ P2 + P2 @ P1)).tocsr().astype(complex)
    H = sp.csr_matrix((ch.D, ch.D), dtype=complex)
    X = h0.copy()
    Th = T.getH().tocsr()
    for n in range(L):
        H = H + X
        X = (T @ X @ Th).tocsr()
        # prune floating-point junk outside the true (local) support --
        # without this the exact zeros never cancel and nnz explodes
        X.data[np.abs(X.data) < 1e-13 * np.abs(X.data).max()] = 0
        X.eliminate_zeros()
    H = 0.5 * (H + H.getH())
    H = H.tocsr()
    H.data[np.abs(H.data) < 1e-14 * np.abs(H.data).max()] = 0
    H.eliminate_zeros()
    return ch, T.astype(complex), H.tocsr()


def ratios(E, drop=0.05):
    E = np.sort(E)
    n = len(E)
    lo, hi = int(drop * n), n - int(drop * n)
    s = np.diff(E[lo:hi])
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r[np.isfinite(r)]


def analyze(L, lam=1.25, rng=np.random.default_rng(4), do_W=True):
    t0 = time.time()
    FL, FL1 = fib(L), fib(L + 1)
    ch, T, H = build_sparse(L, lam)
    D = ch.D
    print(f"\n=== L = {L}: dim = {D}, H nnz = {H.nnz} "
          f"({time.time()-t0:.0f}s build) ===")

    # matvec gates
    Z = rng.standard_normal((D, 8)) + 1j * rng.standard_normal((D, 8))
    gate("[T, H] = 0 (matvec)", np.linalg.norm(T @ (H @ Z) - H @ (T @ Z))
         / np.linalg.norm(H @ Z))
    if do_W:
        W = build_Wtau(L + 1, ch.states, verbose=False).astype(complex)
        gate("[W, H] = 0 (matvec)", np.linalg.norm(W @ (H @ Z) - H @ (W @ Z))
             / np.linalg.norm(H @ Z))

    # (sector, momentum) blocks via Z_{5L} characters
    fiveL = 5 * L
    sector_of = {0: 1, 2: 2, 3: 3}
    spectra = {1: [], 2: [], 3: []}
    rstats = {1: [], 2: [], 3: []}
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
        # rank-revealed basis
        U, s, _ = np.linalg.svd(acc, full_matrices=False)
        nb = int(np.sum(s > 1e-7 * s[0]))
        Q = U[:, :nb]
        HQ = H @ Q
        Hb = Q.conj().T @ HQ
        leak = np.linalg.norm(HQ - Q @ Hb) / np.linalg.norm(Hb)
        if leak > 1e-8:
            FAILS.append(f"L={L} m={m} leakage {leak:.1e}")
        E = np.linalg.eigvalsh(0.5 * (Hb + Hb.conj().T))
        spectra[i].append(E)
        rstats[i].append(ratios(E))
        tot += nb
    print(f"  blocks built+diagonalized in {time.time()-t1:.0f}s; "
          f"total states = {tot} (dim {D})")
    if tot != D:
        FAILS.append(f"L={L} completeness {tot} != {D}")
    dims = {i: sum(len(E) for E in spectra[i]) for i in (1, 2, 3)}
    print(f"  sector dims: {dims}  (predict ({FL1}, {FL}, {FL}))")
    if (dims[1], dims[2], dims[3]) != (FL1, FL, FL):
        FAILS.append(f"L={L} sector dims {dims}")
    d23 = np.abs(np.sort(np.concatenate(spectra[2]))
                 - np.sort(np.concatenate(spectra[3]))).max()
    gate("sigma(2) == sigma(3)", float(d23), tol=1e-8)
    out = {}
    for i in (1, 2, 3):
        r = np.concatenate(rstats[i])
        out[i] = (r.mean(), r.std() / np.sqrt(len(r)), len(r), r)
        print(f"  sector ({i}): <r> = {out[i][0]:.4f} +- {out[i][1]:.4f} "
              f"({out[i][2]} ratios)")
    print(f"  [GOE 0.5307, GUE 0.5996, Poisson 0.3863]   "
          f"total {time.time()-t0:.0f}s")
    return out


if __name__ == "__main__":
    # validation against the dense construction
    from twisted_tube_complete import build_T_tau, build_H_tw
    for L in (8, 10):
        ch, T, H = build_sparse(L, 1.25)
        chd = Chain(L + 1)
        Td = build_T_tau(chd, dagger=True)
        Hd = build_H_tw(chd, Td, 1.25, L)
        print(f"L = {L}: ||H_sparse - H_dense|| = "
              f"{np.linalg.norm(H.toarray() - Hd):.2e}, "
              f"||T_sparse - T_dense|| = {np.linalg.norm(T.toarray() - Td):.2e}")

    results = {}
    for L in (18, 20):
        results[L] = analyze(L, do_W=(L <= 18))
    import os
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "twisted_sparse_stats.npz"),
             **{f"r_L{L}_s{i}": results[L][i][3]
                for L in results for i in (1, 2, 3)})
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
