"""
CSB-completion with a deviation dial: the two extended observables of
Chandran-Schulz-Burnell (1607.00388) that our battery had not measured,
each upgraded from a single check to an interpolation family in the
support length l:

  (A) interval fusion-charge projector  Pi^1_[0..l-1]
      (CSB eq 23 at l = L/2), built exactly by the F-move zip
      block_vacuum_projector; endpoint l -> L is the conserved charge
      itself: Pi^1_tot = (W + 1/phi)/sqrt(5).
  (B) transported (braided) pair projector Pi_{0,l} = U^dag Pb U,
      U = g_{l-2}...g_0 (CSB eq 10 distant braid: B_{0,l} is affine in
      Pi_{0,l}, so its diagonal ETH is this projector's).

Both are neutral elements of A_loc for every l < L ([W, O] = 0 gates),
so per-sector ETH applies at each l; what the dial probes is
SECTOR-BLINDNESS: the W+/W- dome splitting Delta(l) must grow from
wrapping-suppressed to O(1) as the complementary arc L - l shrinks
(expected ~ phi^{-(L-l)}), while the per-sector fluctuation Sigma_d
sqrt(D_b) must crash from its ETH plateau to 0 at the superselection
endpoint. Orbit-averaged observables, generic-k (k, W) blocks,
lambda = 1.25.
Run: python csb_dials.py [L]  (L=16 ~1min)
Output: csb_dials_L{L}.json
"""

import json
import os, sys
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from fib_syk_lib import Chain, block_vacuum_projector
from fib_chain_L22 import (build_H_sparse, momentum_orbits, momentum_basis,
                           wtau_split)

L = int(sys.argv[1]) if len(sys.argv) > 1 else 16
LAM = 1.25
phi = (1 + np.sqrt(5)) / 2
t0 = time.time()

ch = Chain(L)
D = ch.D
H = build_H_sparse(L, LAM, ch.states).astype(complex)
W = sp.load_npz(f"Wtau_L{L}.npz").astype(complex)

# translation permutation (col -> row), as in fib_scars_canonical
perm = np.empty(D, dtype=np.int64)
for col in range(D):
    s = int(ch.states[col])
    perm[col] = ch.index[((s << 1) | (s >> (L - 1))) & ((1 << L) - 1)]
# inverse permutation arrays for T^n conjugation by indexing
ip = np.empty(D, dtype=np.int64)
ip[perm] = np.arange(D)


def orbit_avg(Xd):
    """(1/L) sum_n T^n X T^-n via index gymnastics (no matmuls)."""
    acc = np.zeros_like(Xd)
    idx = np.arange(D)
    for _ in range(L):
        acc += Xd[np.ix_(idx, idx)]
        idx = ip[idx]
    return acc / L


# gate the orbit machinery against the library eps
from eth_lib import untwisted_observables
obs = untwisted_observables(ch)
eps_ref = obs["eps"].toarray()
eps_try = orbit_avg((ch.e(0) / phi).toarray().astype(complex))
g0 = np.max(np.abs(eps_ref - eps_try))
print(f"[gate] orbit_avg reproduces eps: {g0:.1e}")
assert g0 < 1e-12

# block eigenbases at lambda = 1.25, generic k
orbits, idx0 = momentum_orbits(ch.states, L)
blocks = []
for k_idx in range(1, (L + 1) // 2):
    if 2 * k_idx == L:
        continue
    V = momentum_basis(orbits, k_idx, L, D)
    for Vw, wlab in zip(wtau_split(V, W), ("W+", "W-")):
        if Vw.shape[1] < 20:
            continue
        Hb = Vw.conj().T @ (H @ Vw)
        E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
        blocks.append({"k": k_idx, "W": wlab, "E": E, "psis": Vw @ U})
print(f"[setup] {len(blocks)} blocks, {time.time()-t0:.0f}s")


def diag_all(Od):
    out = []
    for b in blocks:
        Op = Od @ b["psis"]
        out.append(np.real(np.einsum("dn,dn->n", b["psis"].conj(), Op)))
    return out


def analyze(diags):
    """dome splitting Delta (paired per k, central bins) and pooled
    Sigma_d sqrt(D_b) (running-mean detrended, central band)."""
    ds, sf = [], []
    byk = {}
    for b, d in zip(blocks, diags):
        byk.setdefault(b["k"], {})[b["W"]] = (b["E"], d)
        n = len(d)
        lo, hi = int(0.3 * n), int(0.7 * n)
        dd = d[lo:hi]
        w = max(9, len(dd) // 6) | 1
        tr = np.array([np.mean(dd[max(0, i - w // 2):i + w // 2 + 1])
                       for i in range(len(dd))])
        sf.append(np.std(dd - tr) * np.sqrt(n))
    for k, two in byk.items():
        if "W+" not in two or "W-" not in two:
            continue
        (Ep, dp), (Em, dm) = two["W+"], two["W-"]
        lo = max(Ep.min(), Em.min())
        hi = min(Ep.max(), Em.max())
        nb = max(4, min(10, min(len(dp), len(dm)) // 8))
        edges = np.linspace(lo, hi, nb + 1)
        for bi in range(nb // 4, nb - nb // 4):
            a = dp[(np.digitize(Ep, edges) - 1) == bi]
            c = dm[(np.digitize(Em, edges) - 1) == bi]
            if len(a) > 5 and len(c) > 5:
                ds.append(a.mean() - c.mean())
    return float(np.mean(np.abs(ds))) if ds else float("nan"), \
        float(np.mean(sf))


results = {"L": L, "lam": LAM, "interval": {}, "braid": {}}
print(f"\n{'l':>3} {'family':>9} {'[W,O]':>8} {'Delta(l)':>10} "
      f"{'x phi^(L-l)':>11} {'Sig_d*sqD':>10}")
for ell in range(2, L):
    # (A) interval charge projector, anyons [1 .. ell] (base position is
    # irrelevant after the orbit average; p >= 1 per the zip convention)
    Pi = block_vacuum_projector(ch, 1, ell).toarray().astype(complex)
    gP = np.max(np.abs(Pi @ Pi - Pi))
    O = orbit_avg(Pi)
    gW = np.linalg.norm(W @ O - O @ W)
    dl, sf = analyze(diag_all(O))
    results["interval"][ell] = [dl, sf, float(gW), float(gP)]
    print(f"{ell:>3} {'interval':>9} {gW:>8.1e} {dl:>10.4f} "
          f"{dl * phi**(L - ell):>11.3f} {sf:>10.4f}")
    # (B) transported pair projector (distant braid content)
    if ell <= L - 3:
        # transported pair (1, 1+ell): U moves anyon 1 next to anyon 1+ell
        U = sp.identity(D, format="csr", dtype=complex)
        for m in range(1, ell):
            U = (ch.g(m) @ U).tocsr()
        Pb = block_vacuum_projector(ch, ell, ell + 1).astype(complex)
        Pi2 = (U.getH() @ (Pb @ U)).toarray()
        Pi2 = 0.5 * (Pi2 + Pi2.conj().T)
        gP2 = np.max(np.abs(Pi2 @ Pi2 - Pi2))
        O2 = orbit_avg(Pi2)
        gW2 = np.linalg.norm(W @ O2 - O2 @ W)
        dl2, sf2 = analyze(diag_all(O2))
        results["braid"][ell] = [dl2, sf2, float(gW2), float(gP2)]
        print(f"{ell:>3} {'braid':>9} {gW2:>8.1e} {dl2:>10.4f} "
              f"{dl2 * phi**(L - ell):>11.3f} {sf2:>10.4f}")

json.dump(results, open(f"csb_dials_L{L}.json", "w"), indent=1)
print(f"-> csb_dials_L{L}.json  ({time.time()-t0:.0f}s)")
