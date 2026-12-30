"""
Single braided non-adjacent-pair impurity on the integrable golden chain.

Question (2026-07-20 discussion): adding to the lambda = 0 chain ONE
projector of NON-adjacent anyons -- an operator that requires braiding
(routing) to define -- does the model become non-integrable, and in
which symmetry class?

Model:  H(g) = H0 + sum_a g_a V_a,   H0 = -sum_i P^(1)_i  (PBC, A4 RSOS
integrable point), V_a = P^(1)_{i_a, i_a+2} with fixed 'over' routing:
    V(i) = g_i^dag  Pb(i+1, i+2)  g_i
(fib_syk_lib conventions: chain.g = braid, block_vacuum_projector = Pb;
identical to P1_subset(chain, {i, i+2}, over=True), gated below).
V is complex in the fusion basis; V_under = conj(V_over).

Predictions being tested:
  A. single impurity, g sweep:      Poisson -> GOE (NOT GUE) despite the
     chiral routing, because reflection about the impurity center
     composed with complex conjugation (RK) is an antiunitary symmetry
     with (RK)^2 = +1.
  B. TWO impurities, same routing, EQUAL couplings, generic positions:
     still GOE -- the midpoint reflection *K survives (falsifiable
     symmetry prediction; naive expectation would be GUE).
  C. same two impurities, UNEQUAL couplings: no antiunitary survives ->
     GUE.
  D. control: routing-symmetrized single impurity (V+ + V-)/2 (planar-
     equivalent, real) -> GOE trivially.

Gates: V herm + projector + genuinely complex; V_under = conj(V_over);
[W_tau, V] = 0 (superselection: local anyonic operator); sparse V ==
dense P1_subset reference (L = 14); explicit scan of all L ring
reflections, unitary and antiunitary, per config (A/B: >= 1 antiunitary,
0 unitary; C: none survive).  r-stats per W_tau sector (only remaining
unitary symmetry; translation is broken by the impurity).

Run:  python impurity_braided_stats.py
      [--L20]   (heavy L = 20 confirmation of A(g=1) and C)
Output: impurity_braided_results.json, impurity_braided_fig.pdf/.png
"""

import json
import os
import sys
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

sys.path.insert(0, ".")
from fib_syk_lib import (Chain, P1_subset, block_vacuum_projector,
                         build_Wtau, r_stat)
from fib_chain_L22 import build_H_sparse

FAILS = []
T0 = time.time()


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(f"{name} = {val:.2e}")


def V_pair_sparse(chain, i, over=True):
    """Sparse braided pair projector P^(1)_{i,i+2}, routing fixed.
    over=True: anyon i braided over anyon i+1 (g_i); False: under."""
    g = chain.g(i)
    if not over:
        g = g.getH().tocsr()
    Pb = block_vacuum_projector(chain, i + 1, i + 2).astype(np.complex128)
    V = (g.getH() @ (Pb @ g)).tocsr()
    V = 0.5 * (V + V.getH())
    V.eliminate_zeros()
    return V


def reflection_perm(chain, c):
    """Permutation p (col -> row) for link reflection j -> (c - j) mod M."""
    M = chain.M
    p = np.empty(chain.D, dtype=np.int64)
    for col in range(chain.D):
        s = int(chain.states[col])
        t = 0
        for j in range(M):
            if (s >> ((c - j) % M)) & 1:
                t |= 1 << j
        p[col] = chain.index[t]
    return p


def sym_scan(chain, H):
    """All L ring reflections: which are unitary / antiunitary (*K) syms."""
    D = chain.D
    uni, anti = [], []
    for c in range(chain.M):
        p = reflection_perm(chain, c)
        R = sp.csr_matrix((np.ones(D), (p, np.arange(D))), shape=(D, D))
        HR = (R @ H @ R.T).tocsr()
        du = abs(HR - H).max()
        da = abs(HR - H.conj()).max()   # R H R^T = H*  <=>  R H* R^T = H
        if du < 1e-10:
            uni.append(c)
        if da < 1e-10:
            anti.append(c)
    return uni, anti


def load_W(L, chain):
    f = f"Wtau_L{L}.npz"
    if os.path.exists(f):
        return sp.load_npz(f).astype(np.float64)
    W = build_Wtau(chain)
    sp.save_npz(f, W)
    return W


def sector_bases(W, D):
    """Orthonormal bases (Q+, Q-) of the W_tau = +phi / -1/phi sectors."""
    w, U = la.eigh(W.toarray())
    return U[:, w > 0], U[:, w <= 0]


def sector_r(H, Q):
    """<r> +- sem in one W sector; also H-block leak (gate)."""
    HQ = H @ Q
    Hb = Q.conj().T @ HQ
    leak = np.linalg.norm(HQ - Q @ Hb) / np.linalg.norm(Hb)
    E = la.eigvalsh(0.5 * (Hb + Hb.conj().T))
    r = r_stat(E, drop=0.05)
    return float(np.mean(r)), float(np.std(r) / np.sqrt(len(r))), float(leak)


def main(L20=False):
    results = {"meta": {
        "model": "H0(lambda=0) + g V_over({i,i+2}) impurities, PBC",
        "refs": {"Poisson": 0.3863, "GOE": 0.5307, "GUE": 0.5996}}}

    # ---------------- construction gates at L = 14 ----------------
    print("=== gates (L = 14) ===")
    ch = Chain(14)
    Vs = V_pair_sparse(ch, 0, over=True)
    Vd = P1_subset(ch, [0, 2], over=True)
    gate("sparse V == P1_subset({0,2}, over)", abs(Vs - sp.csr_matrix(Vd)).max())
    gate("V hermitian", abs(Vs - Vs.getH()).max())
    gate("V projector (V^2 = V)", abs(Vs @ Vs - Vs).max())
    Vu = V_pair_sparse(ch, 0, over=False)
    gate("V_under == conj(V_over)", abs(Vu - Vs.conj()).max())
    im = abs(Vs.imag).max()
    print(f"  [info] max |Im V| = {im:.4f} (chiral: must be O(0.1))")
    if im < 1e-3:
        FAILS.append("V not complex -- routing phases missing")
    W14 = load_W(14, ch)
    Z = np.random.default_rng(1).standard_normal((ch.D, 4))
    gate("[W_tau, V] = 0 (superselection)",
         np.linalg.norm(W14 @ (Vs @ Z) - Vs @ (W14 @ Z))
         / np.linalg.norm(Vs @ Z))

    # ---------------- symmetry scans at L = 14 ----------------
    print("=== reflection scan (L = 14) ===")
    H0 = build_H_sparse(14, 0.0, ch.states).astype(np.complex128)
    s2 = 14 // 2 - 2
    V2 = V_pair_sparse(ch, s2, over=True)
    for tag, Hc in (("A: H0 + 1.0 V(0)", H0 + Vs),
                    ("B: H0 + 1.0 V(0) + 1.0 V(s)", H0 + Vs + V2),
                    ("C: H0 + 1.0 V(0) + 0.6 V(s)", H0 + Vs + 0.6 * V2)):
        uni, anti = sym_scan(ch, Hc.tocsr())
        print(f"  {tag}: unitary refl {uni}, antiunitary (refl*K) {anti}")
        results.setdefault("sym_scan_L14", {})[tag[0]] = {
            "unitary": uni, "antiunitary": anti}
        if uni:
            FAILS.append(f"config {tag[0]}: unexpected unitary reflection")
        if tag[0] in "AB" and not anti:
            FAILS.append(f"config {tag[0]}: RK antiunitary NOT found")
        if tag[0] == "C" and anti:
            FAILS.append("config C: antiunitary survived (should be none)")

    # ---------------- r-statistics sweep ----------------
    GS = [0.0, 0.05, 0.15, 0.3, 0.6, 1.0, 1.5]
    Ls = [14, 16, 18] + ([20] if L20 else [])
    for L in Ls:
        ch = Chain(L)
        print(f"=== L = {L} (dim {ch.D}) === [{time.time()-T0:.0f}s]")
        H0 = build_H_sparse(L, 0.0, ch.states).astype(np.complex128)
        V0 = V_pair_sparse(ch, 0, over=True)
        s2 = L // 2 - 2
        V2 = V_pair_sparse(ch, s2, over=True)
        Qp, Qm = sector_bases(load_W(L, ch), ch.D)
        print(f"  W sectors: dim(+) = {Qp.shape[1]}, dim(-) = {Qm.shape[1]}"
              f"  [{time.time()-T0:.0f}s]")
        res_L = {}
        configs = ([(f"A g={g}", H0 + g * V0) for g in GS] if L < 20
                   else [("A g=1.0", H0 + V0)])
        configs += [("B equal pair", H0 + V0 + V2),
                    ("C unequal pair", H0 + V0 + 0.6 * V2)]
        if L == 18:
            Vsym = 0.5 * (V0 + V_pair_sparse(ch, 0, over=False))
            configs.append(("D symmetrized g=1.0", H0 + Vsym))
        for tag, Hc in configs:
            out = {}
            for wlab, Q in (("W+", Qp), ("W-", Qm)):
                rbar, sem, leak = sector_r(Hc.tocsr(), Q)
                if leak > 1e-9:
                    FAILS.append(f"L={L} {tag} {wlab} leak {leak:.1e}")
                out[wlab] = [rbar, sem]
            print(f"  {tag:22s}: W+ <r> = {out['W+'][0]:.4f}({out['W+'][1]:.4f})"
                  f"  W- <r> = {out['W-'][0]:.4f}({out['W-'][1]:.4f})"
                  f"  [{time.time()-T0:.0f}s]")
            res_L[tag] = out
        results[f"L{L}"] = res_L

    tag = "ALL GATES PASS" if not FAILS else "FAILURES: " + "; ".join(FAILS)
    results["gates"] = tag
    fname = "impurity_braided_results.json"
    if L20 and os.path.exists(fname):        # merge L20 into existing json
        old = json.load(open(fname))
        old.update({k: v for k, v in results.items() if k == "L20"})
        old["gates_L20"] = tag
        results = old
    json.dump(results, open(fname, "w"), indent=1)
    print(f"\n{tag}\n-> {fname}  [{time.time()-T0:.0f}s]")


if __name__ == "__main__":
    main(L20="--L20" in sys.argv)
