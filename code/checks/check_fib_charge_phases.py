"""Defect-creation operators of definite tube charge in the channel W_- -> W_1: dressings, phases, and the operator that mixes charges.
Letter, section "Charged operators in the Fibonacci chain", subsection "Defect-creating operators", and note, same section, paragraphs "Dressings of
definite charge", "One reduced operator for each charge", "The phases" and "Numerics".
  A  algebra: a cap v (left eigenvector of the monodromy matrix Q) gives the dressing z = v/(d_{x_0} d_{x_(L-1)}) of definite charge (right eigenvector), Q is
     unitary in the normalized junctions, and the matrix G of the antiunitary symmetry acts as G z^* = R_tau z, -z on the chiral dressings, G a^* = b, G b^* = a
  B  T_tw D(a) T^-1 = D(b) with both chains translated P_i -> P_(i+1), and the ratio 0.920 e^(i pi/10) tan(p/2) of the two (tau,tau) operators dual to the caps
  C  the phases -p/2, 3 pi/10, pi/2 (mod pi) of the charges (tau,tau), (tau,1), (1,tau), as differences, in every pair of momentum blocks (k = 0, L/2 left out)
  D  q = sigma_2/sigma_1 per pair of blocks: 0 for every definite charge and for a single cap, not for the two operators that mix charges, and the
     shares of the charges in the squared matrix elements (all pairs of states with omega > 0, no energy window)
Momenta: the translation T_u of eth_boundary_ops moves P_i -> P_(i-1), opposite to T_tw, so the physical momentum transfer is p = arg(t_tw t_u).
Usage (repository root): python code/checks/check_fib_charge_phases.py 6 8 10 12 14     (about 5 s, no data)"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir                 # noqa: E402
workdir()                                      # scratch files (Wtau caches) go to WORK_DIR
from eth_boundary_ops import insertion_family, twisted_blocks_vec, untwisted_blocks_full  # noqa: E402

phi = (1 + 5 ** .5) / 2; F11, F1t, Ftt = 1 / phi, phi ** -.5, -1 / phi
R1, Rt = np.exp(4j * np.pi / 5), np.exp(-3j * np.pi / 5); c = np.conj; norm = np.linalg.norm
Q = np.array([[0, 0, 0, phi ** .5 * R1], [F11 / Rt, 0, 1, 0], [F11 ** 2 * R1 ** 2, F11, F11 ** 2, 0], [F11 * F1t / R1, F11 * F1t / Rt, F11 * F1t * R1 ** 2, 0]])
G = np.array([[0, Rt, 0, 0], [Rt, 0, 0, 0], [0, 0, Ftt, F1t * c(Rt)], [0, 0, F1t * c(Rt), F11 * c(R1)]])
v1 = np.array([F1t * R1, F1t * Rt, F1t * F11 * Rt, 1]); v2 = np.array([F11 ** 2 * c(R1 ** 2), F11 ** 2, 1, F1t * F11 * R1 ** 2])
v3 = np.array([F1t, F1t, -F1t, 1]); v4 = np.array([F1t * R1 ** 2, F1t * R1, -F1t * R1, 1])
dd = np.array([phi, phi, phi ** 2, phi ** 2])                      # d_{x_0} d_{x_(L-1)} of the junctions (1,tau,tau), (tau,tau,1), (tau,tau,tau), (tau,1,tau)
a = np.array([0, 1, 1, 0], complex); b = G @ c(a); z3, z4 = phi ** 2 * v3 / dd, phi ** 2 * v4 / dd
FAIL = []


def check(name, val, tol):
    ok = val < tol; print(("PASS " if ok else "FAIL ") + f"{name}: {val:.1e}"); FAIL.extend([] if ok else [name])


print("A  algebra")
th = {"(tau,tau)_1": (v1, 1), "(tau,tau)_2": (v2, 1), "(tau,1)": (v3, R1), "(1,tau)": (v4, c(R1))}
check("caps are left eigenvectors of Q", max(norm(c(v) @ Q - t * c(v)) for v, t in th.values()), 1e-14)
check("v/(d d') are right eigenvectors of Q", max(norm(Q @ (v / dd) - t * v / dd) for v, t in th.values()), 1e-14)
print("     the caps themselves as right eigenvectors, |Q v - theta v|/|v|: " + ", ".join(f"{norm(Q @ v - t * v) / norm(v):.3f}" for v, t in th.values()))
Qh = np.diag(dd ** .5) @ Q @ np.diag(dd ** -.5); check("Q is unitary in the normalized junctions", norm(Qh @ c(Qh.T) - np.eye(4)), 1e-14)
check("G G^* = 1 and G Q^* G^-1 = Q^-1", max(norm(G @ c(G) - np.eye(4)), norm(G @ c(Q) @ np.linalg.inv(G) - np.linalg.inv(Q))), 1e-14)
check("G z^* = R_tau z, -z for (tau,1), (1,tau), G b^* = a", max(norm(G @ c(z3) - Rt * z3), norm(G @ c(z4) + z4), norm(G @ c(b) - a)), 1e-14)
check("a and b have charge (tau,tau)", max(norm(Q @ a - a), norm(Q @ b - b)), 1e-14)
r0 = -1j * np.vdot(v1, a) / np.vdot(v2, a); print(f"     constant of the tan(p/2) law: {abs(r0):.4f} exp(i pi {np.angle(r0) / np.pi:.6f})")

caps = np.stack([v / norm(v) for v in (v1, v2, v3, v4)], axis=1); one = np.ones(4); w = np.linalg.solve(caps, one)
RR = np.column_stack([a, b, z3, z4]); Ri = np.linalg.inv(RR); dual = RR[:, :2] @ np.linalg.inv(c(np.column_stack([v1, v2]).T) @ RR[:, :2])
ops = {"(tau,tau)": a, "(tau,1)": z3, "(1,tau)": z4, "cap 1": caps[:, 0], "cap 2": caps[:, 1], "two (tau,tau) caps": caps[:, :2] @ w[:2], "equal weight": one}
print(f"     weights of the equal-weight dressing on the two (tau,tau) caps: {abs(w[0]):.2f}, {abs(w[1]):.2f}")
MIX = ("two (tau,tau) caps", "equal weight")
for L in [int(x) for x in sys.argv[1:]] or (6, 8, 10, 12, 14):
    with contextlib.redirect_stdout(io.StringIO()):
        cu, Tu, ub = untwisted_blocks_full(L); ct, Tt, tb = twisted_blocks_vec(L); fam = insertion_family(L, cu, ct)
    D = [fam[i].astype(complex) for i in range(4)]; op = lambda z: sum(z[i] * D[i] for i in range(4)); fro = lambda A: np.sqrt((abs(A).multiply(abs(A))).sum())
    print(f"\n=== L = {L}"); check("B  T_tw D(a) T^-1 = D(b)", fro(Tt @ op(a) @ Tu - op(b)) / fro(op(a)), 1e-12)
    e1 = e2 = e3 = 0; n = 0; q = {o: [] for o in ops}; share = {o: np.zeros(4) for o in MIX}
    for bu in ub.values():
        tu = np.vdot(bu["Bm"][:, 0], Tu @ bu["Bm"][:, 0]); DB = [x @ bu["Bm"] for x in D]
        for (j, m), t in tb.items():
            if j != 1:
                continue
            p = np.angle(np.vdot(t["B"][:, 0], Tt @ t["B"][:, 0]) * tu); n += 1
            M = np.array([c(t["B"].T) @ x for x in DB]); f = lambda z: np.tensordot(z, M, 1); x = f(a)
            y1, y2 = f(dual[:, 0]), f(dual[:, 1])
            if abs(abs(p) - np.pi) > 1e-9:
                e1 = max(e1, norm(y2 - r0 * np.tan(p / 2) * y1) / max(norm(y1), norm(y2)))
            for z, ph in ((z3, .3 * np.pi), (z4, .5 * np.pi)):
                u = f(z) * c(x) * np.exp(-1j * (ph + p / 2)); e2 = max(e2, norm(u.imag) / norm(u))
            keep = abs(t["E"][:, None] - bu["Em"][None]) > 1e-8; un = (x / abs(x))[keep]
            for o, z in ops.items():
                y = f(z)[keep] * c(un); r = abs(np.mean(y * y)) / np.mean(abs(y) ** 2); q[o].append(np.sqrt(max(1 - r, 0) / (1 + r)))
            for o in MIX:
                cf = Ri @ ops[o]; share[o] += [np.sum(abs(f(s)) ** 2) for s in (RR[:, :2] @ cf[:2], cf[2] * z3, cf[3] * z4, ops[o])]
    check(f"B  ratio of the two (tau,tau) operators = constant * tan(p/2), {n} pairs of blocks", e1, 1e-10)
    check("C  phases -p/2, 3 pi/10, pi/2 of the three charges", e2, 1e-11)
    check("D  largest q of an operator of definite charge or a single cap", max(max(q[o]) for o in ops if o not in MIX), 1e-5)
    for o in MIX:
        print(f"     {o:19s} median q {np.median(q[o]):.3f}, share of (tau,tau), (tau,1), (1,tau) in the squared elements " + ", ".join(f"{v:.3f}" for v in share[o][:3] / share[o][3]))
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS")); sys.exit(1 if FAIL else 0)
