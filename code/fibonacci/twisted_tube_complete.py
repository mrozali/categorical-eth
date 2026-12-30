"""
Categorically complete twisted sector + tube-algebra representation for the
NON-INTEGRABLE Fibonacci chain (the note, supplementary/note/categorical_eth_note.tex, Hamiltonian of section 'The model'):

    H(lambda) = - sum_i P_i^(1) + (lambda/2) sum_i (P_i P_{i+1} + h.c.),

at the chaotic point lambda = 1.25, on the marked-defect Hilbert space
H_tau (M = L+1 links, dim Lucas(L+1)).  This fixes the two points that a naive
construction leaves open: the canonical
L^{tau tau}_tau (the 2^{F_L} sign ambiguity) and the categorically
complete H_tw (the omitted seam term).

Construction (new ingredients, both R-symbol based):

* Twisted translation  T_tau = g_0^dag tau_cyc : one cyclic link shift
  followed by ONE braid at the seam, returning the defect to its slot
  while translating the L physical anyons by one site.  (Ansaetze of the form
  "translation x F-move x diagonal phase" miss the braid = R-symbol, exactly
  as in the AMF Ising U_sigma whose CZ factor is the R-matrix part.)  Verified:
  unitary, [T,W]=0, T e_j T^dag = e_{j+1} in the bulk.

* Twisted Hamiltonian = T_tau-orbit sum of the untwisted density
      h_0 = -P_1 + (lambda/2)(P_1 P_2 + P_2 P_1),
      H_tw(lambda) = sum_{n=0}^{L-1} T^n h_0 T^{-n}.
  Bulk terms reproduce the untwisted densities verbatim; the two
  defect-crossing terms come out braid-dressed with a consistent
  chirality automatically.  [H_tw, T] = [H_tw, W] = 0 by construction,
  verified at machine precision; lambda = 0 reproduces the
  Sinha/golden-(1,3) categorical twisted spectrum (affine normalization
  map) -- external validation across independent constructions.

* Canonical tube projectors Pi_1, Pi_2, Pi_3 (dims F_{L+1}, F_L, F_L):
  invariant blocks of the chirality-consistent symmetric algebra,
  extracted from two generic dressed-disordered realizations
  (the chirality class must match T_tau's, which is self-diagnosed
  by the [Pi_i, H_tw] gate).  Pi_2 = (W + 1/phi)/(phi + 1/phi) exactly.

* Tube representation:  W = phi Pi_2 - (1/phi)(Pi_1 + Pi_3),
  L^{tt}_t = lam_1 Pi_1 + lam_2 Pi_2 + lam_3 Pi_3  (FvR eigenvalues,
  note eq. (30)); closure of {1, W, L}; T^L = pure tube element
  (the defect monodromy): T^L in span{Pi_i} with per-sector phases.

Run from fib_chain/:  ../.venv/bin/python or the sci venv,
    python code/fibonacci/twisted_tube_complete.py
"""

import numpy as np
import sys
import time

from fib_syk_lib import (Chain, phi, build_Wtau, canonical_tube_projectors,
                         fib, LAM1, LAM2, LAM3)
from fib_chain_L22 import build_H_sparse, fib_states_int
from fib_chain_twisted import build_H_twisted

np.set_printoptions(precision=5, suppress=True, linewidth=130)
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def check(name, cond, info=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{': ' + info if info else ''}")
    if not cond:
        FAILS.append(name)


def tau_cyc(ch):
    """Cyclic link shift a_j -> a_{j+1}; tau e_j tau^-1 = e_{j+1}."""
    D, M = ch.D, ch.M
    T = np.zeros((D, D))
    for col in range(D):
        s = ch.cfg[col]
        t = 0
        for b in range(M):
            t |= int(s[(b - 1) % M]) << b
        T[ch.index[t], col] = 1.0
    return T


def build_T_tau(ch, dagger=True):
    """Twisted translation T = g_0^(dag) tau_cyc: translate all L physical
    anyons by one site, defect returned to its slot by one seam braid."""
    g0 = ch.g(0).toarray()
    return (g0.conj().T if dagger else g0) @ tau_cyc(ch)


def build_H_tw(ch, T, lam, L):
    """H_tw(lambda) = sum_{n=0}^{L-1} T^n h_0 T^{-n} with the untwisted
    Hermitian density h_0 = -P_1 + (lam/2)(P_1 P_2 + P_2 P_1)."""
    P1 = ch.e(1).toarray() / phi
    P2 = ch.e(2).toarray() / phi
    h0 = -P1 + 0.5 * lam * (P1 @ P2 + P2 @ P1)
    H = np.zeros((ch.D, ch.D), dtype=complex)
    Tn = np.eye(ch.D, dtype=complex)
    for n in range(L):
        H += Tn @ h0 @ Tn.conj().T
        Tn = T @ Tn
    return 0.5 * (H + H.conj().T)


def seam_dressed_pair(ch, dagger=True):
    """Chirality-consistent dressed defect-crossing pair projectors
    (class selectable)."""
    M = ch.M
    g0 = ch.g(0).toarray()
    gM = ch.g(M - 1).toarray()
    if dagger:      # class of T = g0^dag tau_cyc
        et1 = g0.conj().T @ ch.e(M - 1).toarray() @ g0
        et2 = gM @ ch.e(0).toarray() @ gM.conj().T
    else:
        et1 = g0 @ ch.e(M - 1).toarray() @ g0.conj().T
        et2 = gM.conj().T @ ch.e(0).toarray() @ gM
    return et1, et2


def sector_basis(P, rk):
    ev, V = np.linalg.eigh(P)
    return V[:, np.argsort(ev)[::-1][:rk]]


def sector_spectrum(H, P, rk):
    V = sector_basis(P, rk)
    return np.linalg.eigvalsh(V.conj().T @ H @ V)


def run(L, lam_chaotic=1.25, verbose_compare=True):
    M = L + 1
    FL, FL1 = fib(L), fib(L + 1)
    ch = Chain(M)
    print(f"\n{'='*70}\n=== L_phys = {L}: twisted dim = {ch.D} = Lucas({L+1}); "
          f"sectors ({FL1}, {FL}, {FL}) ===")
    W = build_Wtau(ch)
    I_D = np.eye(ch.D)

    # ---------- 0. untwisted anchor: our H(lambda) == project's H ----------
    ch_u = Chain(L)
    states_u = fib_states_int(L)
    assert np.array_equal(states_u, ch_u.states)
    H_ref = build_H_sparse(L, lam_chaotic, states_u).toarray()
    P_u = [ch_u.e(j).toarray() / phi for j in range(L)]
    H_mine = sum(-P_u[i] + 0.5 * lam_chaotic
                 * (P_u[i] @ P_u[(i + 1) % L] + P_u[(i + 1) % L] @ P_u[i])
                 for i in range(L))
    gate("untwisted H(lam) == fib_chain_L22.build_H_sparse",
         np.linalg.norm(H_mine - H_ref))

    # ---------- 1. twisted translation ----------
    T = build_T_tau(ch, dagger=True)
    gate("T_tau unitary", np.linalg.norm(T @ T.conj().T - I_D))
    gate("[T_tau, W_tau] = 0", np.linalg.norm(T @ W - W @ T))
    gate("bulk covariance T e_j T^dag = e_{j+1} (j = 1..L-2)",
         max(np.linalg.norm(T @ ch.e(j).toarray() @ T.conj().T
                            - ch.e(j + 1).toarray()) for j in range(1, L - 1)))

    # ---------- 2. twisted Hamiltonians ----------
    Htw = {lam: build_H_tw(ch, T, lam, L) for lam in (0.0, 0.8, lam_chaotic)}
    for lam, H in Htw.items():
        gate(f"lam={lam}: [H_tw, T_tau] = 0", np.linalg.norm(H @ T - T @ H))
        gate(f"lam={lam}: [H_tw, W_tau] = 0", np.linalg.norm(H @ W - W @ H))
    print(f"  [INFO] max |Im H_tw(1.25)| = "
          f"{np.abs(Htw[lam_chaotic].imag).max():.4f} (chiral defect dressing)")

    # ---------- 3. canonical tube projectors from T^L ----------
    # T^L is the defect monodromy = a PURE tube element: its eigenvalues on
    # the three sectors are the center-anyon monodromy phases
    # {1, e^{4 pi i/5}, e^{-4 pi i/5}} (topological spins of (tau,tau-bar),
    # (tau,1), (1,tau-bar)).  Its eigenprojectors ARE the canonical Pi_i.
    TL = np.linalg.matrix_power(T, L)
    evT, VT = np.linalg.eig(TL)
    targets = {1: 1.0 + 0j, 2: np.exp(4j * np.pi / 5), 3: np.exp(-4j * np.pi / 5)}
    Pi = {}
    for i, zt in targets.items():
        idx = np.where(np.abs(evT - zt) < 1e-6)[0]
        Q, _ = np.linalg.qr(VT[:, idx])
        Pi[i] = Q @ Q.conj().T
    check("T^L eigenvalues cluster on {1, e^{+-4 pi i/5}} with dims "
          f"(F_{L+1}, F_L, F_L)",
          [int(round(np.trace(Pi[i]).real)) for i in (1, 2, 3)] == [FL1, FL, FL],
          str([int(round(np.trace(Pi[i]).real)) for i in (1, 2, 3)]))
    # polish: exact kinematic Pi_2, isometry-purified Pi_3, remainder Pi_1
    Pi2 = (W + I_D / phi) / (phi + 1 / phi)
    gate("Pi_2(T^L) == (W + 1/phi)/(phi + 1/phi)",
         np.linalg.norm(Pi[2] - Pi2), tol=1e-8)
    V3 = sector_basis(Pi[3], FL)
    Pi3 = V3 @ V3.conj().T
    V1 = sector_basis(I_D - Pi2 - Pi3, FL1)
    Pi1 = V1 @ V1.conj().T
    gate("completeness + orthogonality",
         np.linalg.norm(Pi1 + Pi2 + Pi3 - I_D)
         + max(np.linalg.norm(Pi1 @ Pi2), np.linalg.norm(Pi1 @ Pi3),
               np.linalg.norm(Pi2 @ Pi3)))
    # independent-construction cross-check: canonical projectors from the
    # k=4 chiral disordered ensemble + consistent seam dressing (class-(B)
    # route) agree with the T^L eigenprojectors
    if L == 8:
        from fib_syk_lib import all_subsets, couplings, syk_hamiltonians
        et1, et2 = seam_dressed_pair(ch, dagger=True)
        subs = all_subsets(L, 4)
        Js = [couplings(L, 4, len(subs), seed=1000 + r) for r in range(2)]
        HB = syk_hamiltonians(ch, subs, Js)
        rngB = np.random.default_rng(7)
        HB = [Hb + rngB.standard_normal() * et1 / phi
              + rngB.standard_normal() * et2 / phi for Hb in HB]
        PisB, ncB = canonical_tube_projectors(HB[0], HB[1], W)
        agree = None
        if ncB == 3:
            P3B = [s['P'] for s in PisB
                   if s['dim'] == FL and abs(s['w'] - phi) > 1e-6][0]
            agree = np.linalg.norm(P3B - Pi3)
            gate("Pi_3(T^L monodromy) == Pi_3(k=4 disordered ensemble)",
                 agree, tol=1e-8)
        else:
            check("SYK-ensemble cross-check produced 3 blocks", False,
                  f"got {ncB}")
        # every chirality-consistent operator preserves the canonical split,
        # including random-coefficient k=2 combinations (direct commutator
        # gate).  NOTE: the two-realization block METHOD still reports 2
        # blocks for such linear-in-generators Hamiltonians -- not because
        # sectors mix, but because linear elements have EXACT (2),(3)
        # degeneracies (cross-sector gaps ~1e-16) that confound the method;
        # see the note's "which interactions preserve the three sectors".
        rng2 = np.random.default_rng(9)
        def rand_k2():
            Hr = sum(rng2.standard_normal() * ch.e(j).toarray().astype(complex)
                     for j in range(1, L)) \
                + rng2.standard_normal() * et1 + rng2.standard_normal() * et2
            return 0.5 * (Hr + Hr.conj().T)
        Hk2 = rand_k2()
        gate("random k=2 + seam preserves canonical sectors (direct)",
             max(np.linalg.norm(P @ Hk2 - Hk2 @ P)
                 for P in (Pi1, Pi2, Pi3)), tol=1e-9)
        _, nc2 = canonical_tube_projectors(rand_k2(), rand_k2(), W)
        print(f"  [INFO] block METHOD on linear k=2+seam pairs: {nc2} blocks "
              f"(exact (2),(3) degeneracy of linear elements, not mixing)")
    # THE key gates: canonical projectors commute with the non-integrable
    # twisted Hamiltonian at every lambda, and with T_tau
    for lam, H in Htw.items():
        gate(f"lam={lam}: [Pi_i, H_tw] = 0",
             max(np.linalg.norm(P @ H - H @ P) for P in (Pi1, Pi2, Pi3)))
    gate("[Pi_i, T_tau] = 0",
         max(np.linalg.norm(P @ T - T @ P) for P in (Pi1, Pi2, Pi3)))

    # ---------- 4. tube-algebra representation ----------
    Lop = LAM1 * Pi1 + LAM2 * Pi2 + LAM3 * Pi3
    mu = (-1 / phi, phi, -1 / phi)
    lamv = (LAM1, LAM2, LAM3)
    gate("W == phi Pi_2 - (1/phi)(Pi_1+Pi_3)",
         np.linalg.norm(W - sum(m * P for m, P in zip(mu, (Pi1, Pi2, Pi3)))))
    for lam, H in Htw.items():
        gate(f"lam={lam}: [L^tt_t, H_tw] = 0",
             np.linalg.norm(Lop @ H - H @ Lop))
    gate("[L^tt_t, W] = 0", np.linalg.norm(Lop @ W - W @ Lop))
    for name, Op, coef in [("W L", W @ Lop, [m * l for m, l in zip(mu, lamv)]),
                           ("L^2", Lop @ Lop, [l * l for l in lamv])]:
        rec = sum(c * P for c, P in zip(coef, (Pi1, Pi2, Pi3)))
        gate(f"closure {name} in span{{Pi_i}}", np.linalg.norm(Op - rec))

    # T^L is a pure tube element (defect monodromy): scalars on sectors
    TL = np.linalg.matrix_power(T, L)
    z = [np.trace(P @ TL) / np.trace(P) for P in (Pi1, Pi2, Pi3)]
    gate("T^L in span{Pi_i} (pure tube element)",
         np.linalg.norm(TL - sum(zi * P for zi, P in zip(z, (Pi1, Pi2, Pi3)))))
    print(f"  [INFO] T^L sector scalars: z_1 = {z[0]:.5f}, z_2 = {z[1]:.5f}, "
          f"z_3 = {z[2]:.5f}")
    print(f"  [INFO] |z_i| = {[f'{abs(zi):.5f}' for zi in z]},  "
          f"arg/pi = {[f'{np.angle(zi)/np.pi:+.4f}' for zi in z]}")
    print(f"  [INFO] compare theta_tau^{{-1}} = e^{{-4 pi i/5}}: "
          f"arg/pi = -0.8000; ratio z2/z3 arg/pi = "
          f"{np.angle(z[1]/z[2])/np.pi:+.4f}")

    print("\n  representation table (canonical, all verified):")
    print(f"    sector   dim        W_tau       T^L (monodromy)      L^tt_t")
    for i, (d, m, zi, l) in enumerate(zip((FL1, FL, FL), mu, z, lamv)):
        print(f"    ({i+1})    {d:5d}    {m:+.5f}   {zi:.5f}   {l:.5f}")

    # ---------- 5. spectral structure of the chaotic twisted model ----------
    H = Htw[lam_chaotic]
    E2 = sector_spectrum(H, Pi2, FL)
    E3 = sector_spectrum(H, Pi3, FL)
    E1 = sector_spectrum(H, Pi1, FL1)
    gate("sigma(2) == sigma(3) exactly (RK: P_D * K preserves the class)",
         float(np.abs(np.sort(E2) - np.sort(E3)).max()), tol=1e-9)
    d12 = np.abs(E1[:, None] - E2[None, :]).min(axis=1)
    print(f"  [INFO] sector (1) vs (2): min level distance = {d12.min():.4f} "
          f"(O(1): sector (1) unrelated, unlike the seam-skipped model)")
    # momentum resolution inside sectors: T eigenphases
    V2 = sector_basis(Pi2, FL)
    T2 = V2.conj().T @ T @ V2
    H2 = V2.conj().T @ H @ V2
    gate("[T, H]|_(2) = 0 (momentum good in-sector)",
         np.linalg.norm(T2 @ H2 - H2 @ T2))
    ph = np.sort(np.angle(np.linalg.eigvals(T2)) / np.pi)
    print(f"  [INFO] sector-(2) T_tau eigenphases/pi (fractional momenta): "
          f"{ph[:min(6, len(ph))]}...")

    # ---------- 6. comparison with the note's seam-skipped H_tw ----------
    if verbose_compare:
        H_old = build_H_twisted(L, lam_chaotic, ch.states).toarray()
        c_old = max(np.linalg.norm(P @ H_old - H_old @ P)
                    for P in (Pi1, Pi2, Pi3))
        print(f"\n  [INFO] note's seam-skipped H_tw: max||[Pi_i, H_old]|| = "
              f"{c_old:.4f}")
        print(f"         (nonzero -> the omitted-projector H_tw does NOT "
              f"commute with the canonical tube projectors;")
        print(f"          its doublet structure is the accidental 2V_1 "
              f"multiplicity)")
    return dict(ch=ch, W=W, T=T, Htw=Htw, Pi=(Pi1, Pi2, Pi3), z=z)


if __name__ == "__main__":
    t0 = time.time()
    res4 = run(4)
    res8 = run(8)
    res10 = run(10, verbose_compare=False)
    print(f"\n{'='*70}")
    print(f"total {time.time()-t0:.0f}s -- "
          f"{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
