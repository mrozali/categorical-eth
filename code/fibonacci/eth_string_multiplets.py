"""
Endpoint multiplets of the open tau-string from ETH Gram matrices
(the note, supplementary/note/categorical_eth_note.tex, section on charged operators).

The bare string of eth_charged_string.py is one point in the full local
space of endpoint dressings.  At the left endpoint (body link a) the local
data is (x_{a-1}; x_a -> y_a), with four admissible types
    (0; 1->1), (1; 0->1), (1; 1->0), (1; 1->1),
and likewise on the right: a 16-dimensional operator family O(w),
LINEAR in the dressing weights w.  Per channel (a, b) in
{(+,-), (-,+), (-,-), (+,+)} the ETH strength is a quadratic form

    Q_ab(w) = w^dag G_ab w,
    G_ab[mu, nu] = e^{Sbar_ab} * mean_(m,n) conj(M^mu_mn) M^nu_mn,

accumulated over central windows of all (k, W) block pairs.  If the
fusion-category Wigner-Eckart structure holds, the dressing space splits
into endpoint-charge multiplets on which all channels share one reduced
random amplitude, so the generalized eigenvalues of (G_{+-}, G_{--}) are
QUANTIZED at categorical ratios (powers of phi), independent of arc
length r and size L, and the eigenvectors identify the canonical
definite-charge endpoint junctions variationally.

Run from fib_chain/:  python eth_string_multiplets.py
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from fib_syk_lib import Chain, phi
from fib_chain_L22 import (build_H_sparse, build_Wtau,
                           momentum_orbits, momentum_basis, wtau_split)
from eth_charged_string import string_arc, shift_perm

F = np.array([[1 / phi, 1 / np.sqrt(phi)],
              [1 / np.sqrt(phi), -1 / phi]])
TYPES = {(0, 1, 1): 0, (1, 0, 1): 1, (1, 1, 0): 2, (1, 1, 1): 3}
FAILS = []
LAMBDA = 1.25


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def string_family(L, states, index, a, r):
    """16 sparse operators indexed by (typeL, typeR); their sum with unit
    weights equals the bare string_arc(L, ..., a, r)."""
    buckets = {(i, j): ([], [], []) for i in range(4) for j in range(4)}
    b = a + r - 1
    assert a >= 1 and b + 1 <= L - 1, "arc must not wrap"
    body = list(range(a, b + 1))
    sites = list(range(a + 1, b + 1))          # interior couplings
    for ci, s in enumerate(states):
        x = np.array([(int(s) >> i) & 1 for i in range(L)], dtype=np.int8)
        free = [i for i in body if x[i] == 1]
        for mask in range(1 << len(free)):
            y = x.copy()
            for i in body:
                if x[i] == 0:
                    y[i] = 1
            for t, i in enumerate(free):
                y[i] = (mask >> t) & 1
            ok = True
            for i in range(L):
                if y[i] == 0 and y[(i + 1) % L] == 0:
                    ok = False
                    break
            if not ok:
                continue
            y_int = 0
            for i in range(L):
                y_int |= int(y[i]) << i
            ri = index.get(y_int)
            if ri is None:
                continue
            val = 1.0
            for i in sites:
                if x[i - 1] == 1 and y[i] == 1:
                    val *= F[x[i], y[i - 1]]
            tL = TYPES[(int(x[a - 1]), int(x[a]), int(y[a]))]
            tR = TYPES[(int(x[b]), int(y[b]), int(x[b + 1]))]
            rows, cols, vals = buckets[(tL, tR)]
            rows.append(ri)
            cols.append(ci)
            vals.append(val)
    N = len(states)
    return {key: sp.csr_matrix((v, (rw, cl)), shape=(N, N))
            for key, (rw, cl, v) in buckets.items()}


def orbit_avg(S, T, L):
    acc = sp.csr_matrix(S.shape)
    X = S.tocsr()
    Th = T.T.tocsr()
    for n in range(L):
        acc = acc + X
        if n < L - 1:
            X = (T @ X @ Th).tocsr()
    return (acc / L).tocsr()


def build_blocks(L):
    """Eigen-solved (k, W±) blocks, once per L."""
    ch = Chain(L)
    states, index, N = ch.states, ch.index, ch.D
    H = build_H_sparse(L, LAMBDA, states).astype(complex)
    Wp_ = f"Wtau_L{L}.npz"
    W = (sp.load_npz(Wp_) if os.path.exists(Wp_)
         else build_Wtau(L, states, verbose=False)).astype(complex)
    T = shift_perm(L, states, index)
    orbits, _ = momentum_orbits(states, L)
    blocks = {}
    for k in range(1, (L + 1) // 2):
        if 2 * k == L:
            continue
        V = momentum_basis(orbits, k, L, N)
        if V is None:
            continue
        Vp, Vm = wtau_split(V, W)
        Hp = Vp.conj().T @ (H @ Vp)
        Hm = Vm.conj().T @ (H @ Vm)
        Ep, Up = la.eigh(0.5 * (Hp + Hp.conj().T))
        Em, Um = la.eigh(0.5 * (Hm + Hm.conj().T))
        blocks[k] = {"Bp": Vp @ Up, "Bm": Vm @ Um, "Ep": Ep, "Em": Em}
    return ch, states, index, T, blocks


def win(E, f=0.5):
    lo, hi = int((1 - f) / 2 * len(E)), int((1 + f) / 2 * len(E))
    return lo, hi


def gram_matrices(L, blocks, ops):
    """16x16 Gram per channel, e^{Sbar}-weighted, pooled over k blocks."""
    nb = len(ops)
    keys = sorted(ops)
    G = {c: np.zeros((nb, nb), dtype=complex) for c in ("pm", "mp", "mm", "pp")}
    npairs = {c: 0 for c in G}
    rhow = {c: [] for c in G}
    for k, b in blocks.items():
        lp, hp = win(b["Ep"])
        lm, hm = win(b["Em"])
        rho_p = (hp - lp) / (b["Ep"][hp - 1] - b["Ep"][lp])
        rho_m = (hm - lm) / (b["Em"][hm - 1] - b["Em"][lm])
        Mch = {c: [] for c in G}
        for key in keys:
            O = ops[key]
            OBm = O @ b["Bm"]
            OBp = O @ b["Bp"]
            Mch["pm"].append((b["Bp"].conj().T @ OBm)[lp:hp, lm:hm].ravel())
            Mch["mp"].append((b["Bm"].conj().T @ OBp)[lm:hm, lp:hp].ravel())
            mm = (b["Bm"].conj().T @ OBm)[lm:hm, lm:hm]
            np.fill_diagonal(mm, 0)
            Mch["mm"].append(mm.ravel())
            pp = (b["Bp"].conj().T @ OBp)[lp:hp, lp:hp]
            np.fill_diagonal(pp, 0)
            Mch["pp"].append(pp.ravel())
        for c in G:
            Mstack = np.array(Mch[c])
            G[c] += Mstack.conj() @ Mstack.T
            npairs[c] += Mstack.shape[1]
        rhow["pm"].append(np.sqrt(rho_p * rho_m))
        rhow["mp"].append(np.sqrt(rho_p * rho_m))
        rhow["mm"].append(rho_m)
        rhow["pp"].append(rho_p)
    for c in G:
        G[c] = 0.5 * (G[c] + G[c].conj().T) * np.mean(rhow[c]) / npairs[c]
    return G, keys


def gen_eigs(GA, GB, cut=1e-8):
    """Generalized eigenvalues of (GA, GB) on the numerical range of GB."""
    w, U = la.eigh(GB)
    keep = w > cut * w.max()
    Ub = U[:, keep] / np.sqrt(w[keep])
    A = Ub.conj().T @ GA @ Ub
    return np.sort(la.eigvalsh(0.5 * (A + A.conj().T)))[::-1], int(keep.sum())


def phi_match(lam):
    if lam <= 0:
        return "-", np.inf
    cands = {f"phi^{n}": phi ** n for n in range(-6, 7)}
    cands.update({f"phi^{n}/5^.5": phi ** n / np.sqrt(5) for n in range(-3, 6)})
    cands.update({f"2phi^{n}": 2 * phi ** n for n in range(-4, 4)})
    best, dev = min(((nm, abs(lam / v - 1)) for nm, v in cands.items()),
                    key=lambda t: t[1])
    return best, dev


def run(L, r_list):
    print(f"\n=== endpoint multiplets, L = {L} ===")
    t0 = time.time()
    ch, states, index, T, blocks = build_blocks(L)
    print(f"  blocks built ({time.time()-t0:.0f}s)")
    out = {}
    for r in r_list:
        fam = string_family(L, states, index, 1, r)
        bare = sum(fam.values())
        Sref = string_arc(L, states, index, 1, r)
        gate(f"family sums to bare string (r={r})",
             sp.linalg.norm(bare - Sref) / sp.linalg.norm(Sref))
        ops = {key: orbit_avg(S, T, L).astype(complex)
               for key, S in fam.items()}
        G, keys = gram_matrices(L, blocks, ops)
        ranks = {c: int(np.sum(la.eigvalsh(G[c]) >
                               1e-8 * la.eigvalsh(G[c]).max()))
                 for c in G}
        lam_pm, nkeep = gen_eigs(G["pm"], G["mm"])
        lam_pp, _ = gen_eigs(G["pp"], G["mm"])
        out[r] = {"lam_pm": lam_pm, "lam_pp": lam_pp, "ranks": ranks,
                  "G": G, "keys": keys}
        print(f"  r = {r}: ranks {ranks} (support dim {nkeep})  "
              f"({time.time()-t0:.0f}s)")
        # print the FULL spectrum: the tier structure (10 near unity,
        # 3 at 0.25-0.35, 2 zeros) was originally missed by truncation
        print("    gen-eig (+-)/(--): "
              + ", ".join(f"{x:.4f}" for x in lam_pm))
        print("    gen-eig (++)/(--): "
              + ", ".join(f"{x:.4f}" for x in lam_pp))
        for x in lam_pm[:6]:
            nm, dev = phi_match(x)
            print(f"      lam = {x:.4f}  ~  {nm} ({100*dev:.1f}%)")
    return out


if __name__ == "__main__":
    results = {}
    for L, r_list in ((16, (4, 5, 6)), (18, (5, 6))):
        results[L] = run(L, r_list)
    # r/L stability summary
    print("\n=== stability of the (+-)/(--) spectrum across r, L ===")
    for L in results:
        for r in results[L]:
            lam = results[L][r]["lam_pm"]
            print(f"  L={L} r={r}: " + ", ".join(f"{x:.4f}" for x in lam[:6]))
    np.savez_compressed(
        "eth_string_multiplets.npz",
        **{f"L{L}|r{r}|{q}": results[L][r][q]
           for L in results for r in results[L]
           for q in ("lam_pm", "lam_pp")})
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
