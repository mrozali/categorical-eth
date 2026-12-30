"""Exact cross-sector identities of the Fibonacci chain, phases included, and the antiunitary map between W_2 and W_3.
Letter, section "Neutral operators in the Fibonacci chain", subsection "Exact cross-sector identities" (text and footnote).
  A  W_1 (twisted) against W_- (periodic) at the same momentum: one phase per eigenvector makes every matrix element of seven
     observables equal (eps, c2, j, the three-site products w3a, w3b and the correlators c3, c4 of range 3 and 4), over all blocks.
     At opposite momenta the magnitudes agree, by reflection, but no phases align the matrix elements (j changes sign).
  B  W_2 at momentum k against the complex conjugate of W_3 at momentum -k, with j -> -j: the same alignment.
  C  the map behind B, L = 6 and 7: the equations V conj(P_i) = P_i V for all L transported projectors P_i of the twisted chain have a
     unitary solution V, so V K (K = complex conjugation) commutes with every projector. It also commutes with the Hamiltonian and with
     the twisted translation, and it maps W_1 to W_1 and exchanges W_2 and W_3. conj(P_i) = P_i away from the seam, so V only
     restores the crossing convention at the seam.
The phases in A and B are read off along a spanning tree of the largest matrix elements, and the residual is the largest deviation over all
elements of all observables. Everything is built from the Hamiltonians, no data are read.
Usage (repository root): python code/checks/check_mat2_phase_alignment.py     (about 10 s)"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci"), str(CODE / "checks")]
sys.argv = sys.argv[:1]                        # check_mat2_identity_extra_words runs the sizes of the command line on import
from repo_paths import workdir                 # noqa: E402
workdir()                                      # scratch files (Wtau caches) go to WORK_DIR

import eth_lib                                 # noqa: E402
import eth_mat2_identity as M                  # noqa: E402
import check_mat2_identity_extra_words as X    # noqa: E402
from fib_chain_L22 import momentum_basis, momentum_orbits  # noqa: E402
from fib_syk_lib import Chain, phi             # noqa: E402
from twisted_sparse_stats import build_sparse  # noqa: E402

NAMES = ["eps", "c2", "j"] + list(X.WORDS)
FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


def obs_untw(ch):
    d = eth_lib.untwisted_observables(ch); d.update(X.unt(ch)); return d


def obs_tw(ch, T, L):
    d = eth_lib.twisted_observables(ch, T, L); d.update(X.tw(ch, T, L)); return d


M.untwisted_observables, M.twisted_observables = obs_untw, obs_tw


def align(A, B):
    """residual max |A_mn - conj(p_m) B_mn p_n| over m, n and all observables, with one phase p_n per eigenvector"""
    n = len(A["eps"]); w = sum(abs(A[o]) for o in NAMES); np.fill_diagonal(w, 0)
    p = np.ones(n, complex); seen, left = [0], set(range(1, n))
    while left:
        l = np.array(sorted(left)); sub = w[np.ix_(seen, l)]
        i, j = np.unravel_index(sub.argmax(), sub.shape); a, b = seen[i], l[j]
        o = max(NAMES, key=lambda q: abs(A[q][a, b]))
        r = A[o][a, b] / B[o][a, b] * p[a]; p[b] = r / abs(r); seen.append(b); left.remove(b)
    return max(np.max(abs(A[o] - np.conj(p)[:, None] * B[o] * p[None, :])) for o in NAMES)


def moduli(A, B):
    return max(np.max(abs(abs(A[o]) - abs(B[o]))) for o in NAMES)


def momentum_sign(L):
    """+1 if the block label k of eth_mat2_identity is the momentum of the translation P_i -> P_(i+1), -1 if it is minus that momentum"""
    c = Chain(L); orb, _ = momentum_orbits(c.states, L); T0 = 0
    for k in range(L):
        V = momentum_basis(orb, k, L, c.D)
        if V is not None:
            V = V.toarray() if hasattr(V, "toarray") else V
            T0 = T0 + np.exp(2j * np.pi * k / L) * V @ V.conj().T
    q = [(c.e(i) / phi).toarray() for i in range(3)]; s = T0 @ q[1] @ T0.conj().T
    up, down = np.max(abs(s - q[2])), np.max(abs(s - q[0])); assert min(up, down) < 1e-12
    return 1 if up < down else -1


for L in (8, 10, 12):
    with contextlib.redirect_stdout(io.StringIO()):
        ub, tb, sg = M.untwisted_blocks(L, 1.25), M.twisted_blocks(L, 1.25), momentum_sign(L)
    same, opp, oppmod, chir = [], [], [], []
    for (i, m), (E, mats) in tb.items():
        if i == 1:
            k = m // 5
            same.append(align(mats, ub[(sg * k) % L][1]))
            if k not in (0, L / 2):
                u = ub[(-sg * k) % L][1]; opp.append(align(mats, u)); oppmod.append(moduli(mats, u))
        if i == 2:
            m3 = tb[(3, (5 * L - m) % (5 * L))][1]
            chir.append(align(mats, {o: np.conj(m3[o]) * (-1 if o == "j" else 1) for o in NAMES}))
    print(f"\n=== L = {L}: {len(same)} blocks of W_1, {len(chir)} blocks of W_2, observables {' '.join(NAMES)} ===")
    print(f"  A  W_1(k) - W_-(k),  one phase per eigenvector: worst residual {max(same):.1e}")
    print(f"     W_1(k) - W_-(-k): magnitudes {max(oppmod):.1e}, with phases at least {min(opp):.2f}")
    print(f"  B  W_2(k) - conj W_3(-k), j -> -j, one phase per eigenvector: worst residual {max(chir):.1e}")
    check(f"L={L}: W_1 and W_- agree at equal momentum, phases included (< 1e-12)", max(same) < 1e-12)
    check(f"L={L}: at opposite momenta only the magnitudes agree", max(oppmod) < 1e-12 and min(opp) > 0.05)
    check(f"L={L}: W_2(k) and conj W_3(-k) agree, phases included (< 1e-12)", max(chir) < 1e-12)

for L in (6, 7):
    with contextlib.redirect_stdout(io.StringIO()):
        ch, T, H = build_sparse(L, 1.25)
    T, H, D = T.toarray(), H.toarray(), ch.D
    P = [(ch.e(1) / phi).toarray().astype(complex)]
    for _ in range(L - 1):
        P.append(T @ P[-1] @ T.conj().T)
    real = sum(np.max(abs(p.conj() - p)) < 1e-12 for p in P)
    G, I = np.zeros((D * D, D * D), complex), np.eye(D)
    for p in P:                                                   # V conj(P_i) - P_i V = 0, V as a row-major vector
        K = np.kron(p, I) - np.kron(I, p.conj().T); G += K.conj().T @ K
    w, v = np.linalg.eigh(G); nsol = int(np.sum(w < 1e-9))
    V = (v[:, :nsol] @ np.random.default_rng(0).standard_normal(nsol)).reshape(D, D)
    u, s, vh = np.linalg.svd(V); V = u @ vh                       # unitary part, again a solution
    rP = max(np.max(abs(V @ p.conj() - p @ V)) for p in P)
    rH, rT = np.max(abs(V @ H.conj() - H @ V)), np.max(abs(V @ T.conj() - T @ V))
    TL = np.linalg.matrix_power(T, L); z = np.exp(4j * np.pi / 5)
    Pr = {b: sum(np.linalg.matrix_power(TL, q) * x ** (-q) for q in range(5)) / 5 for b, x in ((1, 1), (2, z), (3, z.conjugate()))}
    img = {a: [round(float(np.trace(V @ Pr[a].conj() @ V.conj().T @ Pr[b]).real), 6) + 0.0 for b in Pr] for a in Pr}
    print(f"\n=== L = {L}: twisted chain, dim {D}, {real} of the {L} projectors are real ===")
    print(f"  C  solutions V: dimension {nsol}, invertible {s.min() > 1e-6}, residuals of V K with P_i {rP:.0e}, H {rH:.0e}, T_tw {rT:.0e}")
    print(f"     overlaps of V K W_a with (W_1, W_2, W_3): W_1 {img[1]}, W_2 {img[2]}, W_3 {img[3]}")
    d = {a: round(float(np.trace(Pr[a]).real)) for a in Pr}
    check(f"L={L}: V K commutes with every projector, H and T_tw (< 1e-12)", s.min() > 1e-6 and max(rP, rH, rT) < 1e-12)
    check(f"L={L}: V K maps W_1 to itself and exchanges W_2 and W_3",
          img == {1: [d[1], 0, 0], 2: [0, 0, d[2]], 3: [0, d[3], 0]})
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
