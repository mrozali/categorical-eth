"""
Boundary-changing (defect-creation) operators: the spin-graded rectangular
channel of the charged-operator program (the note, supplementary/note/categorical_eth_note.tex).

Construction: local seam insertions D_mu : H_untw(L links) -> H_tw(L+1
links), y_0 = inserted link, y_j = x_{j-1} for j = 1..L, unit weight on
each admissible local type mu = (x_{L-1}, y_0, x_0).  The type (0,1,0)
would need x_{L-1} = x_0 = 0, inadmissible in the periodic source chain,
so the family is 4-dimensional -- the same endpoint module V_end as the
open-string ends: one endpoint of a tau-line running off in time.

Spin grading: the Z_{5L} graded orbit average
    O_s = (1/5L) sum_n e^{-2 pi i s n/(5L)} T_tw^n D T_u^{-n}
reaches twisted sector i ONLY for the spin classes s mod 5 in {0, 2, 3}
(the T_tw^L monodromy phases = topological spins of Z(Fib)); the classes
s mod 5 in {1, 4} -- spins e^{+-2 pi i/5}, absent from Z(Fib) -- must
annihilate every insertion identically.  Defect-creation operators carry
fractional lattice momentum: the lattice remnant of conformal spin.

MOMENTUM LABELS: T_u of this module moves P_i -> P_(i-1) and T_tw moves P_i -> P_(i+1), so T_u is the
inverse of the translation T of the paper. The spin classes s mod 5 are not affected (T_u^L = 1), but the
graded average O_s pairs the periodic-chain block k with the twisted block of the opposite momentum. In
the block pairs of class s = 0 the momentum transfer of the paper, T_tw D T^-1 = e^{ip} D, is p = 2k and not 0.
The pairs matched by the intertwiner have p = 0, see code/checks/check_doublet_omega0.py.

Gates: bulk intertwining P^tw_j D = D P^untw_{j-1} at machine precision
(the boundary-changing analogue of string-body transparency); empty spin
classes exactly zero; per (source k, target sector) exactly ONE twisted
momentum block is populated (measured pairing map).  NOTE: no chiral
pairing gate -- P_D K maps the fixed-chirality insertion D to its MIRROR,
not to itself, and indeed the measured (2)/(3) strengths differ (a
genuine chirality asymmetry of defect creation, ratio ~1.5 from the
vacuum block).  Per-block statistics (L=16 auxiliary run): W- -> chiral
Gamma = 1.58(4)/1.57(3) ~ pi/2 (Gaussian per block; pooled Gamma is
inflated by a genuine source-momentum-dependent form factor, strength
spread ~0.7); W- -> (1): Gamma = 1.44(2) < pi/2, partially coherent
(rigid Mat_2/intertwiner component); W+ channels too small for clean
per-block statistics at L = 16-18.

Measurements: per (source W+-, target sector) channel -- Gram ranks of
the 5-dim insertion family (charge content), Gamma statistics and
entropy-weighted strengths of the rectangular blocks (the genuinely new
spin-carrying chiral channels).

Run from fib_chain/:  python eth_boundary_ops.py
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    _HERE,
    os.path.join(_HERE, "..", "..", "common", "code"),
    os.path.join(_HERE, "..", "..", "exploration"),
    os.path.dirname(os.path.abspath(__file__)),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import Chain, fib
from fib_chain_L22 import (build_H_sparse, build_Wtau,
                           momentum_orbits, momentum_basis, wtau_split)
from twisted_sparse_stats import build_sparse
from eth_string_multiplets import win
from eth_charged_string import shift_perm

# NOTE: (0,1,0) would need x_{L-1} = x_0 = 0, inadmissible in the periodic
# source chain -- the insertion family is 4-dimensional, the same endpoint
# module V_end as the open-string ends (eth_string_multiplets.py).
TYPES = [(0, 1, 1), (1, 1, 0), (1, 1, 1), (1, 0, 1)]
FAILS = []
LAMBDA = 1.25
SECTOR_CLASS = {1: 0, 2: 2, 3: 3}      # s mod 5 per target sector


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def untwisted_blocks_full(L):
    """All (k, W+-) blocks with eigenvectors, k != 0, L/2."""
    ch = Chain(L)
    H = build_H_sparse(L, LAMBDA, ch.states).astype(complex)
    Wp_ = f"Wtau_L{L}.npz"
    W = (sp.load_npz(Wp_) if os.path.exists(Wp_)
         else build_Wtau(L, ch.states, verbose=False)).astype(complex)
    T = shift_perm(L, ch.states, ch.index)
    orbits, _ = momentum_orbits(ch.states, L)
    blocks = {}
    for k in range(1, L):
        if 2 * k == L:
            continue
        V = momentum_basis(orbits, k, L, ch.D)
        if V is None:
            continue
        Vp, Vm = wtau_split(V, W)
        out = {}
        for tag, Vs in (("p", Vp), ("m", Vm)):
            Hb = Vs.conj().T @ (H @ Vs)
            E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
            out["B" + tag] = Vs @ U
            out["E" + tag] = E
        blocks[k] = out
    return ch, T, blocks


def twisted_blocks_vec(L, rng=np.random.default_rng(5)):
    """Canonical (sector, m) blocks of H_tw with eigenvectors."""
    ch_t, T_t, H_t = build_sparse(L, LAMBDA)
    D = ch_t.D
    fiveL = 5 * L
    sector_of = {0: 1, 2: 2, 3: 3}
    blocks = {}
    for m in range(fiveL):
        if m % 5 not in sector_of:
            continue
        i = sector_of[m % 5]
        n_target = (fib(L + 1) if i == 1 else fib(L)) // L
        Z = (rng.standard_normal((D, n_target + 25))
             + 1j * rng.standard_normal((D, n_target + 25)))
        theta = 2 * np.pi * m / fiveL
        acc = np.zeros_like(Z)
        cur = Z
        for n in range(fiveL):
            acc += np.exp(-1j * theta * n) * cur
            if n < fiveL - 1:
                cur = T_t @ cur
        U0, sv, _ = np.linalg.svd(acc, full_matrices=False)
        nb = int(np.sum(sv > 1e-7 * sv[0]))
        Q = U0[:, :nb]
        Hb = Q.conj().T @ (H_t @ Q)
        E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
        blocks[(i, m)] = {"B": Q @ U, "E": E}
    return ch_t, T_t, blocks


def insertion_family(L, ch_u, ch_t):
    fam = {mu: ([], [], []) for mu in range(len(TYPES))}
    tindex = {t: i for i, t in enumerate(TYPES)}
    for ci, s in enumerate(ch_u.states):
        s = int(s)
        xl = (s >> (L - 1)) & 1
        x0 = s & 1
        for y0 in (0, 1):
            key = (xl, y0, x0)
            if key not in tindex:
                continue
            ri = ch_t.index.get((s << 1) | y0)
            if ri is None:
                continue
            mu = tindex[key]
            fam[mu][0].append(ri)
            fam[mu][1].append(ci)
            fam[mu][2].append(1.0)
    return {mu: sp.csr_matrix((v, (r, c)), shape=(ch_t.D, ch_u.D))
            for mu, (r, c, v) in fam.items()}


def graded_averages(D, T_t, T_u, L, classes=(0, 1, 2, 3, 4)):
    fiveL = 5 * L
    acc = {s: sp.csr_matrix(D.shape, dtype=complex) for s in classes}
    X = D.astype(complex).tocsr()
    Tu_inv = T_u.T.tocsr()
    for n in range(fiveL):
        for s in classes:
            acc[s] = acc[s] + np.exp(-2j * np.pi * s * n / fiveL) * X
        if n < fiveL - 1:
            X = (T_t @ X @ Tu_inv).tocsr()
            if X.nnz:
                X.data[np.abs(X.data) < 1e-13 * np.abs(X.data).max()] = 0
                X.eliminate_zeros()
    return {s: (A / fiveL).tocsr() for s, A in acc.items()}


def run(L):
    print(f"\n=== boundary-changing operators, L = {L} ===")
    t0 = time.time()
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    fiveL = 5 * L
    print(f"  bases built: untw dim {ch_u.D}, tw dim {ch_t.D} "
          f"({time.time()-t0:.0f}s)")
    fam = insertion_family(L, ch_u, ch_t)
    Dbare = sum(fam.values())

    # gate (i): bulk intertwining
    worst = 0.0
    for j in (2, 3, L // 2, L - 2):
        diff = (ch_t.e(j) @ Dbare) - (Dbare @ ch_u.e(j - 1))
        worst = max(worst, sp.linalg.norm(diff) / sp.linalg.norm(Dbare))
    gate("bulk intertwining P^tw_j D = D P^u_{j-1}", worst)

    # graded averages, all 5 spin classes, per family member
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L) for mu in fam}
    print(f"  graded averages done ({time.time()-t0:.0f}s)")

    # gate (ii): empty spin classes
    for s_empty in (1, 4):
        worst = max(sp.linalg.norm(Og[mu][s_empty]) for mu in fam)
        gate(f"empty spin class s = {s_empty} (no such anyon in Z(Fib))",
             worst, tol=1e-9)

    # gate (iii): sector selection via random vectors
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((ch_u.D, 3))
    for i, sc in SECTOR_CLASS.items():
        OZ = Og[3][sc] @ Z
        nOZ = np.linalg.norm(OZ)
        for j in SECTOR_CLASS:
            if j == i:
                continue
            Pj = sum(b["B"] @ (b["B"].conj().T @ OZ)
                     for (jj, m), b in tblocks.items() if jj == j)
            gate(f"Pi_{j} O_(class {sc}) = 0", np.linalg.norm(Pj) / nOZ,
                 tol=1e-8)

    # measured momentum-pairing map: (k, i) -> unique m
    Obare = {sc: sum(Og[mu][sc] for mu in fam) for sc in (0, 2, 3)}
    pair = {}
    for k, ub in ublocks.items():
        OB = {sc: Obare[sc] @ ub["Bm"] for sc in (0, 2, 3)}
        for i, sc in SECTOR_CLASS.items():
            norms = {m: np.linalg.norm(b["B"].conj().T @ OB[sc])
                     for (jj, m), b in tblocks.items() if jj == i}
            ms = sorted(norms, key=norms.get, reverse=True)
            top, second = norms[ms[0]], norms[ms[1]]
            if second > 1e-8 * max(top, 1e-300):
                FAILS.append(f"L={L} k={k} sector {i}: pairing not unique "
                             f"({second/top:.1e})")
            pair[(k, i)] = ms[0]
    # the measured map should be linear: m = (slope*k + off_i) mod 5L
    ks = sorted(ublocks)
    k0 = ks[0]
    slope = ((pair[(ks[1], 1)] - pair[(k0, 1)]) // (ks[1] - k0)) % fiveL
    offs = {i: (pair[(k0, i)] - slope * k0) % fiveL for i in SECTOR_CLASS}
    lin_ok = all(pair[(k, i)] == (slope * k + offs[i]) % fiveL
                 for k in ks for i in SECTOR_CLASS)
    print(f"  measured pairing: m = ({slope} * k + off_i) mod {fiveL}, "
          f"off_i = {offs}, linear over all k: {lin_ok}")
    if not lin_ok:
        FAILS.append(f"L={L} pairing map not linear")

    # channel statistics
    print("  --- channels: Gram rank / Gamma / strength (bare insertion) ---")
    results = {}
    for i, sc in SECTOR_CLASS.items():
        for wlab in ("p", "m"):
            Ms = {mu: [] for mu in fam}
            oms, rhos = [], []
            for k, ub in ublocks.items():
                tb = tblocks[(i, pair[(k, i)])]
                Bu, Eu = ub["B" + wlab], ub["E" + wlab]
                Et = tb["E"]
                lu, hu = win(Eu)
                lt, ht = win(Et)
                for mu in fam:
                    M = (tb["B"].conj().T @ (Og[mu][sc] @ Bu))[lt:ht, lu:hu]
                    Ms[mu].append(M.ravel())
                oms.append(np.abs(Et[lt:ht, None]
                                  - Eu[None, lu:hu]).ravel())
                rho_u = (hu - lu) / (Eu[hu - 1] - Eu[lu])
                rho_t = (ht - lt) / (Et[ht - 1] - Et[lt])
                rhos.append(np.sqrt(rho_u * rho_t))
            Mstack = np.array([np.concatenate(Ms[mu]) for mu in sorted(Ms)])
            G = Mstack.conj() @ Mstack.T / Mstack.shape[1]
            ev = la.eigvalsh(0.5 * (G + G.conj().T))
            rank = int(np.sum(ev > 1e-8 * ev.max())) if ev.max() > 0 else 0
            Mbare = np.ones(len(TYPES)) @ Mstack
            o2 = np.abs(Mbare) ** 2
            gam = (np.mean(o2) / np.mean(np.sqrt(o2)) ** 2
                   if o2.mean() > 0 else np.nan)
            strength = np.mean(rhos) * np.mean(o2)
            results[(i, wlab)] = {"rank": rank, "gamma": gam,
                                  "strength": strength,
                                  "om": np.concatenate(oms), "o2": o2}
            print(f"    W{'+' if wlab == 'p' else '-'} -> sector ({i}): "
                  f"rank {rank}/{len(TYPES)}, Gamma = {gam:.4f}, "
                  f"e^S<|M|^2> = {strength:.3e}")

    # chirality asymmetry: P_D K maps the fixed-chirality insertion to its
    # MIRROR, so no exact (2)<->(3) pairing is expected for D itself; the
    # measured vacuum-source strength ratio quantifies the asymmetry.
    r23 = (results[(2, "p")]["strength"] / results[(3, "p")]["strength"]
           if (2, "p") in results and (3, "p") in results else np.nan)
    print(f"  chirality asymmetry (vacuum source): "
          f"strength(2)/strength(3) = {r23:.3f}")
    print(f"  total {time.time()-t0:.0f}s")
    return results


if __name__ == "__main__":
    all_res = {}
    for L in (16, 18):
        all_res[L] = run(L)
    print("\n=== summary ===")
    for L in all_res:
        for (i, wlab), r in sorted(all_res[L].items()):
            print(f"  L={L}: W{'+' if wlab == 'p' else '-'} -> ({i}): "
                  f"rank {r["rank"]}/{len(TYPES)}, Gamma {r['gamma']:.4f}, "
                  f"strength {r['strength']:.3e}")
    np.savez_compressed(
        "eth_boundary_data.npz",
        **{f"L{L}|{i}{w}|{q}": all_res[L][(i, w)][q]
           for L in all_res for (i, w) in all_res[L]
           for q in ("om", "o2")})
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
