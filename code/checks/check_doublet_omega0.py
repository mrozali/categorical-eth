"""omega = 0 pairs, block strength and mean Gamma of the defect-creation operators in the doublet channel W_- -> W_1, against the momentum transfer p.
Letter, section "Charged operators in the Fibonacci chain", subsection "Defect-creating operators": the pairs of states matched by the intertwiner (omega = 0, the same
momentum in the two chains, p = 0) "carry 2.0(2) and 2.1(1) times the off-diagonal power at |omega| below three level spacings" at L = 16 and 18 for an
operator of charge (tau,tau). Note, same subsection: 2.3 for six level spacings, no smooth part, the block strength depends only on p, and the mean of Gamma(q) over blocks.
Printed: 1. power at omega = 0 over the power below 3, 6 and 12 spacings for p = 0 (bootstrap over blocks), 2. block average of the diagonal in the bases
matched by the neutral H(0.8), against its rms and the noise 1/sqrt(N), 3. spread of the block strength over k at fixed p and its asymmetry under p -> -p,
4. mean of Gamma(q) over all pairs of blocks, for p = 0, and for the pairs k, -k used by eth_gamma_doublet.py (p = 2k).
Central window win() of eth_boundary_ops in both blocks, k = 0 and L/2 left out. Momenta: T_u of eth_boundary_ops moves P_i -> P_(i-1), opposite to T_tw.
Usage (repository root): python code/checks/check_doublet_omega0.py 16     (L = 14: 2 s, 16: 6 s, 18: 1 min, no data)"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.special import ellipe

CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir                 # noqa: E402
workdir()                                      # scratch files (Wtau caches) go to WORK_DIR
from eth_boundary_ops import build_H_sparse, build_sparse, fib, insertion_family, untwisted_blocks_full, win  # noqa: E402
from eth_gamma_doublet import FR               # noqa: E402  (the four caps, normalized, in the order (tau,tau)_1, (tau,tau)_2, (tau,1), (1,tau))

ops = {"(tau,tau)": np.array([0, 1, 1, 0.]), "two (tau,tau) caps": FR[:, :2] @ np.linalg.solve(FR, np.ones(4))[:2], "equal weight": np.ones(4)}
Gam = lambda q: np.pi / 2 * (1 + q * q) / ellipe(1 - q * q) ** 2


def w1_blocks(L):
    """momentum blocks of the twisted sector W_1 only (T_tw = exp(2 pi i m/5L), m = 0 mod 5)"""
    ct, Tt, Ht = build_sparse(L, 1.25); rng = np.random.default_rng(5); out = {}; n = fib(L + 1) // L + 25
    for m in range(0, 5 * L, 5):
        Z = rng.standard_normal((ct.D, n)) + 1j * rng.standard_normal((ct.D, n)); acc = np.zeros_like(Z); w = np.exp(-2j * np.pi * m / (5 * L)); s = 1
        for _ in range(5 * L):
            acc += s * Z; s *= w; Z = Tt @ Z
        U, sv, _ = la.svd(acc, full_matrices=False); U = U[:, sv > 1e-7 * sv[0]]; h = U.conj().T @ (Ht @ U); E, V = la.eigh(.5 * (h + h.conj().T)); out[m] = {"B": U @ V, "E": E}
    return ct, out


def matched_phases(A, B):
    """phases p with A_mn = conj(p_m) B_mn p_n for two matrices equal up to the phases of the eigenvectors, and the residual"""
    N = len(A); p = np.ones(N, complex); seen, left = [0], set(range(1, N)); w = np.minimum(abs(A), abs(B))
    while left:
        l = np.array(sorted(left)); s = w[np.ix_(seen, l)]; i, j = np.unravel_index(s.argmax(), s.shape); a, b = seen[i], l[j]
        r = A[a, b] / B[a, b] * p[a]; p[b] = r / abs(r); seen.append(b); left.remove(b)
    return p, np.max(abs(A - np.conj(p)[:, None] * B * p[None]))


for L in [int(x) for x in sys.argv[1:]] or [16]:
    with contextlib.redirect_stdout(io.StringIO()):
        cu, Tu, ub = untwisted_blocks_full(L); ct, tb = w1_blocks(L); fam = insertion_family(L, cu, ct)
        H8u, H8t = build_H_sparse(L, .8, cu.states).astype(complex), build_sparse(L, .8)[2]
    D = [fam[i].astype(complex) for i in range(4)]; P0 = {o: [] for o in ops}; dg = {o: [] for o in ops}; S = {o: {} for o in ops}; Gm = {s: {o: [] for o in ops} for s in ("all p", "p = 0", "p = 2k")}; res = 0
    for k, b in sorted(ub.items()):
        B, E = b["Bm"], b["Em"]; lu, hu = win(E); tu = np.vdot(B[:, 0], Tu @ B[:, 0]); DB = [x @ B[:, lu:hu] for x in D]; sp = (E[hu - 1] - E[lu]) / (hu - lu)
        for m, t in tb.items():
            tt = np.exp(2j * np.pi * m / (5 * L)); p, q2 = np.angle(tt * tu), np.angle(tt / tu); lt, ht = win(t["E"]); BW = t["B"][:, lt:ht].conj().T
            M = np.array([BW @ x for x in DB]); om = abs(t["E"][lt:ht, None] - E[None, lu:hu]); off = om > 1e-7; x = np.tensordot(ops["(tau,tau)"], M, 1); un = (x / abs(x)).conj()
            if abs(p) < 1e-9:
                ph, r = matched_phases(t["B"].conj().T @ (H8t @ t["B"]), B.conj().T @ (H8u @ B)); res = max(res, r)
            for o, z in ops.items():
                v = np.tensordot(z, M, 1); a2 = abs(v) ** 2; ms = a2[off].mean(); y = np.mean((v * un)[off] ** 2); r = abs(y) / ms; g = Gam(max(np.sqrt(max(1 - r, 0) / (1 + r)), 1e-9))
                S[o].setdefault(round(p * L / (2 * np.pi)) % L, []).append(ms); Gm["all p"][o].append(g)
                if abs(q2) < 1e-9:
                    Gm["p = 2k"][o].append(g)
                if abs(p) < 1e-9:
                    Gm["p = 0"][o].append(g); d = np.diag(v) * ph[lt:ht]; dg[o].append((abs(d.mean()) ** 2, np.mean(abs(d) ** 2), len(d)))
                    P0[o].append([a2[~off].sum(), (~off).sum()] + [u for w in (3, 6, 12) for u in (a2[off & (om < w * sp)].sum(), (off & (om < w * sp)).sum())])
    rng = np.random.default_rng(1); n = len(P0["(tau,tau)"]); print(f"\n=== L = {L}: {n} matched pairs of blocks (p = 0), {len(Gm['all p']['(tau,tau)'])} pairs in all, bases matched in H(0.8) to {res:.0e}")
    for o in ops:
        A = np.array(P0[o]); f = lambda A: np.array([A[:, 0].sum() / A[:, 1].sum() / (A[:, 2 + 2 * i].sum() / A[:, 3 + 2 * i].sum()) for i in range(3)])
        e = np.std([f(A[rng.integers(0, n, n)]) for _ in range(1000)], axis=0); print(f"  1. {o:19s} P(omega = 0)/P(omega < 3, 6, 12 spacings) = " + ", ".join(f"{x:.2f} +- {y:.2f}" for x, y in zip(f(A), e)))
    for o in ops:
        d = np.array(dg[o]); print(f"  2. {o:19s} rms over blocks of the block average of the diagonal, over its rms: {np.sqrt(d[:, 0].mean() / d[:, 1].mean()):.3f}, noise 1/sqrt(N): {np.mean(d[:, 2] ** -.5):.3f}")
    for o in ops:
        s = {i: np.mean(v) for i, v in S[o].items()}; av = np.mean(list(s.values()))
        print(f"  3. {o:19s} spread of the strength over k at fixed p {np.mean([np.std(v) / np.mean(v) for v in S[o].values() if len(v) > 1]):.3f}, max/min over p {max(s.values()) / min(s.values()):.2f}, "
              f"largest |S(p) - S(-p)|/mean {max(abs(s[i] - s[-i % L]) for i in s if -i % L in s) / av:.3f}")
    for s in Gm:
        print(f"  4. mean Gamma(q) over blocks, {s:6s}: " + ", ".join(f"{o} {np.mean(v):.3f}" for o, v in Gm[s].items()))
