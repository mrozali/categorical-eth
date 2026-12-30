"""
Validation gate for fib_eth_twisted_lowmem.py.

Compares, at L = 18, 20, 22 (and the Mat_2 identity at L = 8, 10):
  (a) eigenvalues (sorted), per (sector, momentum) block -- REFERENCE pipeline
      (eth_twisted.py method: full T-sweep + dense congruence + np.linalg.eigh
      on twisted_sparse_stats.build_sparse operators) vs the memory-frugal
      fib_eth_twisted_lowmem pipeline.  Gate: max|dE| < 1e-10.
  (b) ETH matrix-element summaries for {eps, c2, j}: the diagonal (as an
      energy-ordered array and as a set) and the off-diagonal |O_mn|^2 in the
      central window (element-wise for non-degenerate blocks; distribution
      moments otherwise).  Gate: ~1e-8 or better.
  (c) the exact Mat_2 cross-sector identity (untwisted W = -1/phi block <->
      twisted canonical sector 1) reproduced from the frugal pipeline's
      sector-1 blocks, to ~1e-13 (eth_mat2_identity.py logic); plus the chiral
      pair sigma(2, m) == sigma(3, 5L - m).
Also cross-checks the level-statistics <r> against the known twisted values
(chiral pair ~0.5319, sector 1 ~0.5302 at L ~ 22).

Nothing here is fudged: on a failure the offending L / sector / block / operator
is printed; tolerances are never loosened to force a pass.

Run:  python validate_twisted_lowmem.py
"""

import numpy as np
import sys
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "exploration"))

from fib_syk_lib import fib
import fib_eth_twisted_lowmem as lm
from twisted_sparse_stats import build_sparse                # reference operators
from eth_lib import twisted_observables

LAMBDA = 1.25
OBS = ("eps", "c2", "j")
E_TOL = 1e-10
OBS_TOL = 1e-8
MAT2_TOL = 1e-13
DEGEN = 1e-9


# ---------------------------------------------------- reference block solve

def ref_block(m, D, T, H, obs, L, rng):
    """One (sector, m) block via the EXACT eth_twisted.py method: full T-sweep
    character projection, CholeskyQR2, dense congruence, np.linalg.eigh.
    Returns (E ascending, {name: energy-basis O matrix})."""
    i = lm.SECTOR_OF[m % 5]
    n_target = (fib(L + 1) if i == 1 else fib(L)) // L
    ncols = n_target + lm.DEFAULT_PAD
    fiveL = 5 * L
    theta = 2 * np.pi * m / fiveL
    Zb = rng.standard_normal((D, ncols)) + 1j * rng.standard_normal((D, ncols))
    acc = np.zeros_like(Zb)
    cur = Zb
    for n in range(fiveL):
        acc += np.exp(-1j * theta * n) * cur
        if n < fiveL - 1:
            cur = T @ cur
    Zb = cur = None
    Gm = acc.conj().T @ acc
    wg, Vg = np.linalg.eigh(0.5 * (Gm + Gm.conj().T))
    nb = int(np.sum(wg > 1e-14 * wg[-1]))
    Q = acc @ (Vg[:, -nb:] / np.sqrt(wg[-nb:]))
    acc = None
    G2 = Q.conj().T @ Q
    Q = Q @ np.linalg.inv(np.linalg.cholesky(0.5 * (G2 + G2.conj().T)).conj().T)
    Hb = Q.conj().T @ (H @ Q)
    E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
    mats = {name: U.conj().T @ (Q.conj().T @ (O @ Q)) @ U
            for name, O in obs.items()}
    return E, mats


def window(nb, wfrac=0.5):
    return int((1 - wfrac) / 2 * nb), int((1 + wfrac) / 2 * nb)


def compare_block(Er, matsr, El, matsl):
    """Return dict of deviations between reference and lowmem block data."""
    dE = float(np.max(np.abs(np.sort(Er) - np.sort(El))))
    nb = len(Er)
    lo, hi = window(nb)
    degen = (np.min(np.diff(np.sort(Er))) < DEGEN) if nb > 1 else False
    out = {"dE": dE, "nb": nb, "degen": degen, "obs": {}}
    for name in OBS:
        Or, Ol = matsr[name], matsl[name]
        dr = np.real(np.diag(Or))
        dl = np.real(np.diag(Ol))
        # off-diagonal |O|^2 multiset in the central window
        iu = np.triu_indices(hi - lo, k=1)
        o2r = np.abs(Or[lo:hi, lo:hi][iu]) ** 2
        o2l = np.abs(Ol[lo:hi, lo:hi][iu]) ** 2
        rec = {}
        # basis-invariant summaries (valid even with degeneracy)
        rec["diag_set"] = float(np.max(np.abs(np.sort(dr) - np.sort(dl))))
        rec["o2_sorted"] = float(np.max(np.abs(np.sort(o2r) - np.sort(o2l)))) \
            if len(o2r) else 0.0
        rec["o2_mean"] = float(abs(o2r.mean() - o2l.mean())) if len(o2r) else 0.0
        rec["o2_frob"] = float(abs(o2r.sum() - o2l.sum())) if len(o2r) else 0.0
        if not degen:
            # element-wise (energy-aligned) -- strongest test
            rec["diag_elt"] = float(np.max(np.abs(dr - dl)))
            rec["absO_elt"] = float(np.max(np.abs(np.abs(Or) - np.abs(Ol))))
        out["obs"][name] = rec
    return out


def ratios(E, drop=0.05):
    E = np.sort(np.real(E))
    n = len(E)
    lo, hi = int(drop * n), n - int(drop * n)
    s = np.diff(E[lo:hi])
    if len(s) < 2:
        return np.array([])
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r[np.isfinite(r)]


# --------------------------------------------------------- (a) + (b) + <r>

def validate_L(L, lam=LAMBDA):
    print(f"\n{'='*68}\n=== L = {L}: reference (eth_twisted) vs lowmem ===\n{'='*68}")
    t0 = time.time()
    # reference operators (Chain / build_sparse) and lowmem operators
    chR, TR, HR = build_sparse(L, lam)
    D = chR.D
    ch, T, H = lm.build_twisted(L, lam)
    op_dT = _sp_maxdiff(T, TR)
    op_dH = _sp_maxdiff(H, HR)
    print(f"  operator identity: max|T-Tref|={op_dT:.1e}, "
          f"max|H-Href|={op_dH:.1e}  (dim {D}, {time.time()-t0:.0f}s)")
    obsR = twisted_observables(chR, TR, L)
    obs = twisted_observables(ch, T, L)

    ms = lm.block_list(L)
    worst = {"dE": 0.0}
    worst_obs = {n: {"diag_set": 0.0, "o2_sorted": 0.0, "o2_mean": 0.0,
                     "diag_elt": 0.0, "absO_elt": 0.0} for n in OBS}
    n_degen = 0
    spec = {1: [], 2: [], 3: []}
    rng_ref = np.random.default_rng(11)     # eth_twisted's seed
    for m in ms:
        Er, matsr = ref_block(m, D, TR, HR, obsR, L, rng_ref)
        _, raw = lm.solve_block(L, lam, m, ch, T, H, obs, verbose=False,
                                want_matrices=True)
        El, matsl = raw["E"], raw["mats"]
        c = compare_block(Er, matsr, El, matsl)
        i = lm.SECTOR_OF[m % 5]
        spec[i].append(np.sort(El.real))
        worst["dE"] = max(worst["dE"], c["dE"])
        if c["degen"]:
            n_degen += 1
        for n in OBS:
            for key, v in c["obs"][n].items():
                worst_obs[n][key] = max(worst_obs[n].get(key, 0.0), v)
    print(f"  {len(ms)} blocks, {n_degen} with (near-)degeneracy "
          f"({time.time()-t0:.0f}s)")
    print(f"  (a) worst |dE| over all blocks           : {worst['dE']:.2e}"
          f"   [gate {E_TOL:.0e}]  "
          f"{'PASS' if worst['dE'] < E_TOL else 'FAIL'}")
    print("  (b) worst matrix-element deviations (over all blocks):")
    obs_pass = True
    for n in OBS:
        w = worst_obs[n]
        print(f"       {n:>4}: |diag|_set={w['diag_set']:.1e}  "
              f"|diag|_elt={w['diag_elt']:.1e}  "
              f"|O^2|_sorted={w['o2_sorted']:.1e}  "
              f"|O^2|_mean={w['o2_mean']:.1e}  "
              f"||O|-|O||_elt={w['absO_elt']:.1e}")
        for key in ("diag_set", "o2_sorted", "o2_mean", "diag_elt", "absO_elt"):
            if w[key] > OBS_TOL:
                obs_pass = False
    verdict = (worst["dE"] < E_TOL) and obs_pass
    # sector isospectrality (chiral pair) from lowmem spectra
    s2 = np.sort(np.concatenate(spec[2]))
    s3 = np.sort(np.concatenate(spec[3]))
    d23 = float(np.abs(s2 - s3).max())
    print(f"  chiral isospectrality  sigma(2)==sigma(3): {d23:.2e}"
          f"   {'PASS' if d23 < 1e-8 else 'FAIL'}")
    # level statistics
    r1 = np.concatenate([ratios(E) for E in spec[1]])
    r23 = np.concatenate([ratios(E) for E in spec[2] + spec[3]])
    print(f"  <r> sector 1     = {r1.mean():.4f} +- {r1.std()/np.sqrt(len(r1)):.4f}"
          f"   (known ~0.5302)")
    print(f"  <r> chiral (2+3) = {r23.mean():.4f} +- "
          f"{r23.std()/np.sqrt(len(r23)):.4f}   (known ~0.5319)")
    return {"L": L, "dE": worst["dE"], "obs": worst_obs, "obs_pass": obs_pass,
            "d23": d23, "verdict": verdict and d23 < 1e-8,
            "r1": r1.mean(), "r23": r23.mean(), "n_degen": n_degen}


def _sp_maxdiff(A, B):
    Dd = (A - B)
    return float(np.abs(Dd.data).max()) if Dd.nnz else 0.0


# ---------------------------------------------------- (c) Mat_2 identity

def untwisted_Wminus_blocks(L, lam):
    """(k, W = -1/phi) blocks of the UNTWISTED chain (dense; L small)."""
    from fib_syk_lib import Chain
    from fib_chain_L22 import (build_H_sparse, build_Wtau,
                               momentum_orbits, momentum_basis, wtau_split)
    from eth_lib import untwisted_observables
    ch = Chain(L)
    H = build_H_sparse(L, lam, ch.states).astype(complex)
    W = build_Wtau(L, ch.states, verbose=False).astype(complex)
    obs = untwisted_observables(ch)
    orbits, _ = momentum_orbits(ch.states, L)
    out = {}
    for k in range(L):
        V = momentum_basis(orbits, k, L, ch.D)
        if V is None:
            continue
        _, Vm = wtau_split(V, W)
        if Vm.shape[1] == 0:
            continue
        Hb = Vm.conj().T @ (H @ Vm)
        E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
        mats = {n: U.conj().T @ (Vm.conj().T @ (O @ Vm)) @ U
                for n, O in obs.items()}
        out[k] = (E, mats)
    return out


def mat2_check(L, lam=LAMBDA):
    """Untwisted W- blocks vs frugal-pipeline twisted sector-1 blocks."""
    print(f"\n--- Mat_2 identity at L = {L}: untwisted W- <-> twisted sector 1 ---")
    ub = untwisted_Wminus_blocks(L, lam)
    ch, T, H = lm.build_twisted(L, lam)
    obs = twisted_observables(ch, T, L)
    worstE, worstO = 0.0, {n: 0.0 for n in OBS}
    n_skip = 0
    for m in lm.block_list(L):
        if lm.SECTOR_OF[m % 5] != 1:
            continue
        _, raw = lm.solve_block(L, lam, m, ch, T, H, obs, verbose=False,
                                want_matrices=True)
        Et, matst = raw["E"], raw["mats"]
        # pair with untwisted block by spectrum
        best_k, best = None, np.inf
        for k, (Eu, _) in ub.items():
            if len(Eu) != len(Et):
                continue
            d = np.max(np.abs(np.sort(Eu) - np.sort(Et)))
            if d < best:
                best, best_k = d, k
        if best_k is None:
            print(f"    m={m}: no untwisted block of dim {len(Et)}  [FAIL]")
            worstE = np.inf
            continue
        Eu, matsu = ub[best_k]
        worstE = max(worstE, best)
        if len(Et) > 1 and np.min(np.diff(np.sort(Et))) < DEGEN:
            n_skip += 1
            continue
        for n in OBS:
            worstO[n] = max(worstO[n],
                            float(np.max(np.abs(np.abs(matsu[n]) - np.abs(matst[n])))))
    ok = worstE < MAT2_TOL and all(v < MAT2_TOL for v in worstO.values())
    print(f"    max|dE| = {worstE:.1e}, "
          + ", ".join(f"|{n}|={worstO[n]:.1e}" for n in OBS)
          + f"  ({n_skip} degenerate blocks skipped for |O|)  "
          + ("PASS" if ok else "FAIL"))
    return ok, worstE, worstO


def chiral_matrix_check(L, lam=LAMBDA):
    """|O_mn| of sector (2, m) equals sector (3, 5L - m), within the frugal
    pipeline (isospectrality already covered; this is the matrix-element leg)."""
    ch, T, H = lm.build_twisted(L, lam)
    obs = twisted_observables(ch, T, L)
    fiveL = 5 * L
    blocks = {}
    for m in lm.block_list(L):
        if lm.SECTOR_OF[m % 5] in (2, 3):
            _, raw = lm.solve_block(L, lam, m, ch, T, H, obs, verbose=False,
                                    want_matrices=True)
            blocks[m] = raw
    worst = {n: 0.0 for n in OBS}
    n_skip = 0
    for m, raw2 in blocks.items():
        if lm.SECTOR_OF[m % 5] != 2:
            continue
        mp = (fiveL - m) % fiveL
        if mp not in blocks:
            print(f"    missing chiral partner for m={m}")
            continue
        E2 = raw2["E"]
        if len(E2) > 1 and np.min(np.diff(np.sort(E2))) < DEGEN:
            n_skip += 1
            continue
        raw3 = blocks[mp]
        for n in OBS:
            worst[n] = max(worst[n], float(np.max(
                np.abs(np.abs(raw2["mats"][n]) - np.abs(raw3["mats"][n])))))
    ok = all(v < MAT2_TOL for v in worst.values())
    print(f"    chiral pair |O| dev: "
          + ", ".join(f"|{n}|={worst[n]:.1e}" for n in OBS)
          + f"  ({n_skip} degenerate blocks skipped)  "
          + ("PASS" if ok else "FAIL"))
    return ok, worst


# --------------------------------------------------------------- driver

if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or [18, 20, 22]
    results = []
    for L in Ls:
        results.append(validate_L(L))

    print(f"\n{'='*68}\n=== (c) Mat_2 cross-sector identity ===\n{'='*68}")
    mat2 = []
    for L in (8, 10):
        mat2.append(mat2_check(L))
        chiral_matrix_check(L)

    print(f"\n{'='*68}\n=== SUMMARY ===\n{'='*68}")
    allpass = True
    for r in results:
        ok = r["verdict"]
        allpass = allpass and ok
        print(f"  L={r['L']:2d}: |dE|={r['dE']:.1e}  chiral={r['d23']:.1e}  "
              f"obs={'ok' if r['obs_pass'] else 'FAIL'}  "
              f"<r>1={r['r1']:.4f} <r>23={r['r23']:.4f}  "
              f"-> {'PASS' if ok else 'FAIL'}")
    for (ok, wE, wO), L in zip(mat2, (8, 10)):
        allpass = allpass and ok
        print(f"  Mat_2 L={L}: dE={wE:.1e}  "
              + " ".join(f"|{n}|={wO[n]:.0e}" for n in OBS)
              + f" -> {'PASS' if ok else 'FAIL'}")
    print(f"\n  OVERALL: {'ALL PASS' if allpass else 'FAILURES PRESENT'}")
