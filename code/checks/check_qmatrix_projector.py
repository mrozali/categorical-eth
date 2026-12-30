"""The relation that defines the endpoint monodromy matrix Q holds on the sector W_+, and only there.
Letter, section "Charged operators in the Fibonacci chain", subsection "The open tau-string family", paragraph "Endpoint charge" (eq. Cmatrix), and
note, section "Anyon chain calculations", subsection "Construction of the monodromy matrix Q".
  A  T_tw^L D_beta P = sum_alpha Q_{alpha beta} D_alpha P for P = P_+ (projector onto W_+), for no projector, and for P = P_- (projector onto W_-),
     as the largest relative error over the four basic junctions, with the closed form of Q. In the last two cases also the error of the best 4x4 matrix
     (least squares), so the failure is not a matter of the values in Q.
  B  the norms of the normalized junctions on W_+, Tr(Dhat_beta^dag Dhat_alpha P_+) = delta F_(L-1)/(sqrt5 phi^2)  (note, eq. junctionnorm)
  C  P_+ = (W_tau + 1/phi)/sqrt5, that is (sqrt5 P_+ - 1/phi)^2 = 1 + (sqrt5 P_+ - 1/phi), and the share of the identity term of P_+ in the numerator
     Tr(Dhat_alpha^dag T_tw^L Dhat_beta P_+), which falls as phi^(-2L)
Everything is built from the chains, no data are read.  Usage (repository root): python code/checks/check_qmatrix_projector.py     (about 3 s)"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir                 # noqa: E402
workdir()                                      # scratch files (Wtau caches) go to WORK_DIR
from eth_boundary_ops import TYPES, insertion_family  # noqa: E402
from eth_doublet_we import build_doublet       # noqa: E402

s5 = 5 ** .5; phi = (1 + s5) / 2; F11, F1t = 1 / phi, phi ** -.5
R1, Rt = np.exp(4j * np.pi / 5), np.exp(-3j * np.pi / 5)
Q = np.array([[0, 0, 0, phi ** .5 * R1],
              [F11 / Rt, 0, 1, 0],
              [F11 ** 2 * R1 ** 2, F11, F11 ** 2, 0],
              [F11 * F1t / R1, F11 * F1t / Rt, F11 * F1t * R1 ** 2, 0]])
FAIL = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


share = {}
for L in (4, 6, 8, 10):
    with contextlib.redirect_stdout(io.StringIO()):
        st = build_doublet(L)
    fam = insertion_family(L, st["ch_u"], st["ch_t"])
    d = (1, phi)
    D = [fam[a].toarray().astype(complex) for a in range(4)]
    norm = [(d[t[0]] * d[t[2]]) ** -.5 for t in TYPES]            # TYPES = (x_(L-1), y_0, x_0)
    T = st["T"].toarray() if hasattr(st["T"], "toarray") else st["T"]
    TL = np.linalg.matrix_power(T, L)
    Pp, Pm = st["Vp"] @ st["Vp"].conj().T, st["Vm"] @ st["Vm"].conj().T
    one = np.eye(len(Pp)); err, best = {}, {}
    print(f"\n=== L = {L}: dim W_+ = {st['Vp'].shape[1]}, dim W_- = {st['Vm'].shape[1]} ===")
    for nm, P in (("P_+", Pp), ("no projector", one), ("P_-", Pm)):
        lhs = [TL @ D[b] @ P for b in range(4)]
        rhs = [sum(Q[a, b] * D[a] for a in range(4)) @ P for b in range(4)]
        err[nm] = max(np.linalg.norm(x - y) / np.linalg.norm(x) for x, y in zip(lhs, rhs))
        M, Y = np.array([(D[a] @ P).ravel() for a in range(4)]).T, np.array([x.ravel() for x in lhs]).T
        X = np.linalg.lstsq(M, Y, rcond=None)[0]; best[nm] = np.linalg.norm(M @ X - Y) / np.linalg.norm(Y)
        print(f"  A  {nm:12s}: relative error with Q {err[nm]:.1e}, with the best 4x4 matrix {best[nm]:.1e}")
    G = np.array([[np.vdot(D[b] @ Pp, D[a] @ Pp) * norm[a] * norm[b] for b in range(4)] for a in range(4)])
    n = st["Vp"].shape[1] / (s5 * phi ** 2)
    print(f"  B  norms on W_+ {np.round(np.diag(G).real, 6)}, F_(L-1)/(sqrt5 phi^2) = {n:.6f}")
    W = s5 * Pp - one / phi
    num = [[np.vdot(D[a], TL @ D[b] @ Pp) * norm[a] * norm[b] for b in range(4)] for a in range(4)]
    idt = [[np.vdot(D[a], TL @ D[b]) * norm[a] * norm[b] / (phi * s5) for b in range(4)] for a in range(4)]
    share[L] = np.max(np.abs(idt)) / np.max(np.abs(num))
    print(f"  C  |W^2 - 1 - W| = {np.max(abs(W @ W - one - W)):.0e}, share of the identity term {share[L]:.2e}, times phi^(2L) {share[L] * phi ** (2 * L):.3f}")
    check(f"L={L}: the relation holds on W_+ (< 1e-12)", err["P_+"] < 1e-12)
    check(f"L={L}: it fails without P_+ and on W_-, for every 4x4 matrix (> 0.5)", min(err["no projector"], err["P_-"], best["no projector"], best["P_-"]) > .5)
    check(f"L={L}: norms of the junctions (< 1e-12)", np.max(abs(G - n * np.eye(4))) < 1e-12 * n)
    check(f"L={L}: W_tau = sqrt5 P_+ - 1/phi obeys W^2 = 1 + W (< 1e-12)", np.max(abs(W @ W - one - W)) < 1e-12)
r = share[10] / share[8] * phi ** 4
check(f"the share of the identity term falls as phi^(-2L) (ratio L = 10 to 8 times phi^4 = {r:.3f})", abs(r - 1) < .01)
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
