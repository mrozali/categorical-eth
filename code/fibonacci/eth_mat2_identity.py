"""
Cross-sector matrix-element identities from the tube algebra
(the note, supplementary/note/categorical_eth_note.tex).

(A) Noncentral Mat_2 identity: the untwisted W = -1/phi block and twisted
    canonical sector (1) are the two multiplicity slots of the same
    Z(Fib) anyon (tau, taubar); the spectra agree exactly
    (noncentral_tube.py).  Tested here: do the MATRIX ELEMENTS of the
    corresponding orbit-averaged observables {eps, c2, j} also agree,
    |O^untw_mn| = |O^tw_mn|, block by momentum block?  If yes, ETH data in
    the two sectors are not merely statistically similar but identical --
    an exact categorical degeneracy of ETH functions R * f(E, omega).

(B) Chiral pair: |O_mn| in twisted sector (2) at momentum m equals sector
    (3) at the P_D K partner momentum (5L - m).

Method: dense at L = 8, 10.  Untwisted (k, W-) momentum blocks vs twisted
sector-1 Z_{5L} character blocks (m = 0 mod 5); blocks paired by spectrum
matching; elementwise comparison of |O_mn| in the sorted eigenbasis
(moduli are eigenvector-phase-free; blocks checked non-degenerate first).

Run from fib_chain/:  python eth_mat2_identity.py
"""

import numpy as np
import scipy.sparse as sp
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    _HERE,
    os.path.join(_HERE, "..", "..", "common", "code"),
    os.path.join(_HERE, "..", "..", "exploration"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import Chain, fib
from fib_chain_L22 import (build_H_sparse, build_Wtau,
                           momentum_orbits, momentum_basis, wtau_split)
from twisted_sparse_stats import build_sparse
from eth_lib import untwisted_observables, twisted_observables

LAMBDA = 1.25
FAILS = []
OBS = ("eps", "c2", "j")


def block_eig_obs(H, Vs, obs):
    Hb = Vs.conj().T @ (H @ Vs)
    E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
    mats = {}
    for name, O in obs.items():
        Ob = U.conj().T @ (Vs.conj().T @ (O @ Vs)) @ U
        mats[name] = Ob
    return E, mats


def untwisted_blocks(L, lam):
    """(k, W-) blocks: E, obs matrices in eigenbasis."""
    ch = Chain(L)
    H = build_H_sparse(L, lam, ch.states).astype(complex)
    W = build_Wtau(L, ch.states, verbose=False).astype(complex)
    obs = untwisted_observables(ch)
    orbits, idx = momentum_orbits(ch.states, L)
    out = {}
    for k in range(L):
        V = momentum_basis(orbits, k, L, ch.D)
        if V is None:
            continue
        _, Vm = wtau_split(V, W)
        if Vm.shape[1] == 0:
            continue
        E, mats = block_eig_obs(H, Vm, obs)
        out[k] = (E, mats)
    return out


def twisted_blocks(L, lam, want_sectors=(1, 2, 3)):
    """(sector, m) character blocks: E, obs matrices in eigenbasis."""
    ch, T, H = build_sparse(L, lam)
    D = ch.D
    obs = twisted_observables(ch, T, L)
    fiveL = 5 * L
    sector_of = {0: 1, 2: 2, 3: 3}
    rng = np.random.default_rng(3)
    out = {}
    for m in range(fiveL):
        if m % 5 not in sector_of or sector_of[m % 5] not in want_sectors:
            continue
        i = sector_of[m % 5]
        n_target = (fib(L + 1) if i == 1 else fib(L)) // L
        Zb = (rng.standard_normal((D, n_target + 25))
              + 1j * rng.standard_normal((D, n_target + 25)))
        theta = 2 * np.pi * m / fiveL
        acc = np.zeros_like(Zb)
        cur = Zb
        for n in range(fiveL):
            acc += np.exp(-1j * theta * n) * cur
            if n < fiveL - 1:
                cur = T @ cur
        U0, s, _ = np.linalg.svd(acc, full_matrices=False)
        nb = int(np.sum(s > 1e-7 * s[0]))
        Q = U0[:, :nb]
        E, mats = block_eig_obs(H, Q, obs)
        out[(i, m)] = (E, mats)
    return out


def min_gap(E):
    return np.min(np.diff(np.sort(E))) if len(E) > 1 else np.inf


def compare(EA, matsA, EB, matsB, tag):
    dE = np.max(np.abs(np.sort(EA) - np.sort(EB)))
    line = f"    {tag}: dim {len(EA)}, max|dE| = {dE:.1e}"
    if min(min_gap(EA), min_gap(EB)) < 1e-10:
        print(line + "  [degenerate block, moduli comparison skipped]")
        return dE, {}
    devs = {}
    for name in OBS:
        dev = np.max(np.abs(np.abs(matsA[name]) - np.abs(matsB[name])))
        devs[name] = dev
    print(line + "".join(f"  |{n}|: {devs[n]:.1e}" for n in OBS))
    return dE, devs


def run(L):
    print(f"\n=== L = {L}: Mat_2 identity (untwisted W- vs twisted sector 1) ===")
    ub = untwisted_blocks(L, LAMBDA)
    tb = twisted_blocks(L, LAMBDA)
    tb1 = {m: v for (i, m), v in tb.items() if i == 1}

    worst = {n: 0.0 for n in OBS}
    worst_E = 0.0
    for m, (Et, matst) in sorted(tb1.items()):
        # pair with the untwisted momentum block by spectrum
        best_k, best = None, np.inf
        for k, (Eu, matsu) in ub.items():
            if len(Eu) != len(Et):
                continue
            d = np.max(np.abs(np.sort(Eu) - np.sort(Et)))
            if d < best:
                best, best_k = d, k
        if best_k is None:
            FAILS.append(f"L={L} m={m}: no untwisted block of dim {len(Et)}")
            continue
        Eu, matsu = ub[best_k]
        dE, devs = compare(Eu, matsu, Et, matst,
                           f"tw(1, m={m:2d}) <-> untw(k={best_k})")
        worst_E = max(worst_E, dE)
        for n, d in devs.items():
            worst[n] = max(worst[n], d)
    print(f"  WORST over blocks: max|dE| = {worst_E:.1e}, "
          + ", ".join(f"|{n}|: {worst[n]:.1e}" for n in OBS))
    for n in OBS:
        if worst[n] > 1e-8:
            FAILS.append(f"L={L} Mat2 identity fails for {n}: {worst[n]:.1e}")
    if worst_E > 1e-8:
        FAILS.append(f"L={L} Mat2 isospectrality {worst_E:.1e}")

    print(f"--- chiral pair: sector (2, m) vs (3, 5L - m) ---")
    fiveL = 5 * L
    worst2 = {n: 0.0 for n in OBS}
    for (i, m), (E2, mats2) in sorted(tb.items()):
        if i != 2:
            continue
        partner = (3, (fiveL - m) % fiveL)
        if partner not in tb:
            FAILS.append(f"L={L} missing partner {partner}")
            continue
        E3, mats3 = tb[partner]
        dE, devs = compare(E2, mats2, E3, mats3,
                           f"tw(2, m={m:2d}) <-> tw(3, m={partner[1]:2d})")
        for n, d in devs.items():
            worst2[n] = max(worst2[n], d)
    print(f"  WORST chiral pair: "
          + ", ".join(f"|{n}|: {worst2[n]:.1e}" for n in OBS))
    for n in OBS:
        if worst2[n] > 1e-8:
            FAILS.append(f"L={L} chiral pair fails for {n}: {worst2[n]:.1e}")


if __name__ == "__main__":
    for L in ([int(a) for a in sys.argv[1:]] or (8, 10)):    # sizes from the command line
        run(L)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
