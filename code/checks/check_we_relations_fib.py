"""Exact finite-size checks of the categorical Wigner--Eckart theorem in the Fibonacci chain (L = 8, 10, 12, dense blocks).
Letter, section "Neutral operators in the Fibonacci chain" and section "Charged operators in the Fibonacci chain", and the
paragraph "Exact checks of the Wigner--Eckart theorem" of the note. Each size prints:
  F0  isospectrality of the two components W_- (periodic) and W_1 (twisted) of (tau,tau)
  F1  neutral operators: E21 O^untw E12 = P_1 O^tw P_1, with E21 the parameter-free lasso of code/fibonacci/eth_lasso_exact.py
      (built from the F and R data only), and the matrix elements of eps, j and eps2 in matched eigenbases of W_- and W_1
  F2  defect-creation family D_alpha : H_1 -> H_tau (four junctions), source W_+ or W_-: the dimension of
      span_alpha {P_b D_alpha P_a} against the multiplicity of [b] in the endpoint module (2,1,1) times the fusion multiplicities
  F3  the proportionality vectors of the rank-one channels against the closed-form caps of the Letter
  F4  CG phases: for the equal-weight dressing and five random dressings zeta, ||P_2 D(zeta) P_+||^2 / ||P_3 D(zeta) P_+||^2
      against |c_2(zeta)|^2 / |c_3(zeta)|^2 of the rank-one dressing formula of the Letter (eq. rkingeneral), and the closed form
      (phi^(5/2) + 2 phi)/(phi^(5/2) + 1) = 1.516390187963 of the equal-weight value
Everything is built from the chain Hamiltonians (code/fibonacci/eth_doublet_we.py, eth_boundary_ops.py), no data are read.
Usage (repository root): python code/checks/check_we_relations_fib.py 8 10 12     (about 3 s, the default sizes are 8 and 10)"""
import contextlib
import io
import sys

import numpy as np

from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import workdir                 # noqa: E402
workdir()

from fib_syk_lib import phi                                    # noqa: E402
from eth_doublet_we import build_doublet                       # noqa: E402
from eth_boundary_ops import insertion_family, TYPES           # noqa: E402
from eth_charged_string import string_arc                      # noqa: E402
from twisted_tube_complete import tau_cyc                      # noqa: E402

s5 = np.sqrt(phi)
R1 = np.exp(4j * np.pi / 5)
# exact lasso dressing of eth_lasso_exact.py
W_EXACT = np.array([1.0,
                    (3 - 1 / phi - 2 / s5) * np.exp(-2j * np.pi / 5),
                    (2 * s5 - 1 / s5 - 2 / phi) * np.exp(-2j * np.pi / 5),
                    (2 / (phi * s5) - 1 / phi ** 2) * np.exp(-4j * np.pi / 5)])
# closed-form caps of the Letter (junction order TYPES = (1tt),(tt1),(ttt),(t1t))
V_T1 = np.array([1 / s5, 1 / s5, -1 / s5, 1.0])                    # (tau,1), sector 2
V_1T = np.array([R1 ** 2 / s5, R1 / s5, -R1 / s5, 1.0])            # (1,tau), sector 3
V_TT = [np.array([R1 / s5, np.exp(-3j * np.pi / 5) / s5, np.exp(-3j * np.pi / 5) / s5 ** 3, 1.0]),
        np.array([np.conj(R1 ** 2) / phi ** 2, 1 / phi ** 2, 1.0, R1 ** 2 / s5 ** 3])]
CLASS = np.array([2, 1, 1, 0])          # power of R1 in v_(1,tau) / v_(tau,1)

# Z(Fib) = Fib x Fib-bar fusion: anyon (a, b) with a, b in {0 = 1, 1 = tau}
FIB = {(0, 0): {0: 1}, (0, 1): {1: 1}, (1, 0): {1: 1}, (1, 1): {0: 1, 1: 1}}
ANYON = {"W+": (0, 0), "W-": (1, 1), 1: (1, 1), 2: (1, 0), 3: (0, 1)}
V_END = {(1, 1): 2, (1, 0): 1, (0, 1): 1}          # endpoint module, with multiplicity


def N(nu, a, b):
    """fusion multiplicity N^b_{nu a} in Z(Fib)"""
    return FIB[(nu[0], a[0])].get(b[0], 0) * FIB[(nu[1], a[1])].get(b[1], 0)


def we_rank(a, b):
    """WE: dim span_alpha {P_b D_alpha P_a} = sum_nu m_nu N^b_{nu a}"""
    return sum(m * N(nu, ANYON[a], ANYON[b]) for nu, m in V_END.items())


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def span_rank(mats, tol=1e-10):
    M = np.array([m.ravel() for m in mats])
    sv = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(sv > tol * sv[0])) if sv[0] > 1e-12 else 0, sv / max(sv[0], 1e-300)


def run(L, rng):
    with contextlib.redirect_stdout(io.StringIO()):
        st = build_doublet(L)
    ch_u, ch_t, T = st["ch_u"], st["ch_t"], st["T"]
    Vp, Vm, Q = st["Vp"], st["Vm"], {1: st["Q1"], 2: st["Q2"], 3: st["Q3"]}
    Hu, Ht = st["Hu"][1.25], st["Ht"][1.25]
    Pp, Pm = Vp @ Vp.conj().T, Vm @ Vm.conj().T
    Pt = {s: Q[s] @ Q[s].conj().T for s in Q}
    print(f"\n=== L = {L}:  dim H_1 = {ch_u.D}, dim H_tau = {ch_t.D};  "
          f"(W+, W-, W1, W2, W3) = ({Vp.shape[1]}, {Vm.shape[1]}, "
          f"{Q[1].shape[1]}, {Q[2].shape[1]}, {Q[3].shape[1]})")

    # F0 isospectrality
    Em = np.linalg.eigvalsh(Vm.conj().T @ Hu @ Vm)
    E1 = np.linalg.eigvalsh(Q[1].conj().T @ Ht @ Q[1])
    print(f"  F0  max |E_n(W-) - E_n(W1)| = {np.abs(np.sort(Em) - np.sort(E1)).max():.1e}")

    # F1 exact lasso E21 and neutral transport
    Tu = tau_cyc(ch_u).astype(complex)
    Tu_inv = Tu.conj().T
    Su = string_arc(L, ch_u.states, ch_u.index, 0, L).toarray().astype(complex)
    fam = insertion_family(L, ch_u, ch_t)
    Dal = [fam[m].toarray().astype(complex) for m in range(4)]
    Y0 = sum(W_EXACT[m] * Dal[m] for m in range(4)) @ Su
    Y = np.zeros_like(Y0)
    Tn, Tun = np.eye(ch_t.D, dtype=complex), np.eye(ch_u.D, dtype=complex)
    for _ in range(5 * L):
        Y += Tn @ Y0 @ Tun
        Tn, Tun = T @ Tn, Tun @ Tu_inv
    E = Y @ Pm
    E21 = E / np.sqrt(np.trace(E.conj().T @ E).real / np.trace(Pm).real)
    E12 = E21.conj().T
    print(f"  F1  ||E12 E21 - P_-|| = {np.linalg.norm(E12 @ E21 - Pm):.1e}   "
          f"||E21 E12 - P_1|| = {np.linalg.norm(E21 @ E12 - Pt[1]):.1e}   "
          f"||Htw E21 - E21 Hu|| = {np.linalg.norm(Ht @ E21 - E21 @ Hu):.1e}")

    def Pu(i):
        return ch_u.e(i).toarray().astype(complex) / phi

    def Ptw(i):
        return ch_t.e(i).toarray().astype(complex) / phi

    def tw_avg(o):
        acc, Tn = np.zeros_like(o), np.eye(ch_t.D, dtype=complex)
        for _ in range(L):
            acc += Tn @ o @ Tn.conj().T
            Tn = T @ Tn
        return acc / L

    obs = {"eps": (sum(Pu(i) for i in range(L)) / L, tw_avg(Ptw(1))),
           "j": (sum(1j * (Pu(i) @ Pu((i + 1) % L) - Pu((i + 1) % L) @ Pu(i))
                     for i in range(L)) / L,
                 tw_avg(1j * (Ptw(1) @ Ptw(2) - Ptw(2) @ Ptw(1)))),
           "eps2": (sum(Pu(i) @ Pu((i + 2) % L) for i in range(L)) / L,
                    tw_avg(Ptw(1) @ Ptw(3)))}
    # matched eigenbases: |n>_- eigenbasis of H on W_-, |n>_1 = E21 |n>_-
    _, U = np.linalg.eigh(Vm.conj().T @ Hu @ Vm)
    Bm = Vm @ U
    B1 = E21 @ Bm
    for name, (ou, ot) in obs.items():
        Xm = Bm.conj().T @ ou @ Bm
        X1 = B1.conj().T @ ot @ B1
        print(f"  F1  {name:4s}: <n|O^tw|m>_W1 vs <n|O|m>_W- (matched bases): rel. diff "
              f"{rel(X1, Xm):.1e}   [check: E21 O E12 = P1 O^tw P1: "
              f"{rel(E21 @ ou @ E12, Pt[1] @ ot @ Pt[1]):.1e}]")

    # F2 rank of the defect-creation family per channel
    print("  F2  dim span_alpha {P_b D_alpha P_a} (normalized singular values):")
    caps = {}
    for a_lab, Va in (("W+", Vp), ("W-", Vm)):
        for b in (1, 2, 3):
            mats = [Q[b].conj().T @ D @ Va for D in Dal]
            r, sv = span_rank(mats)
            pred = we_rank(a_lab, b)
            print(f"      {a_lab} -> W{b}: rank {r} (WE: {pred})   sv = "
                  + " ".join(f"{x:.1e}" for x in sv))
            if a_lab == "W+":
                caps[b] = mats

    # F3 proportionality vectors in the rank-one channels vs closed-form caps
    for b, v in ((2, V_T1), (3, V_1T)):
        mats = caps[b]
        ref = mats[3]                       # alpha = (t1t) has cap entry 1
        u = np.array([np.vdot(ref.ravel(), m.ravel()) / np.vdot(ref.ravel(), ref.ravel())
                      for m in mats])
        resid = max(rel(m, ui * ref) for m, ui in zip(mats, u))
        # WE: P_b D(zeta) P_+ = (vbar . zeta) X_b  => u proportional to conj(v)
        print(f"  F3  W+ -> W{b}: P_b D_alpha P_+ = u_alpha X (resid {resid:.1e}),  "
              f"|u - conj(v_cap)| = {np.abs(u - np.conj(v)).max():.1e}")
    # (tau,tau) plane: does span{conj v1, conj v2} contain the 2-dim coefficient space?
    mats = caps[1]
    M = np.array([m.ravel() for m in mats])           # 4 x N, rank 2
    Uu, sv, _ = np.linalg.svd(M, full_matrices=False)
    plane = Uu[:, :2]                                 # coefficient plane in C^4
    Vtt = np.array([np.conj(V_TT[0]), np.conj(V_TT[1])]).T
    proj = plane @ (plane.conj().T @ Vtt)
    print(f"  F3  W+ -> W1: coefficient plane vs span(conj v1, conj v2): "
          f"residual {np.linalg.norm(proj - Vtt) / np.linalg.norm(Vtt):.1e}")

    # F4 CG phases: ratio of the two chiral channels for random dressings
    out = []
    for trial in range(6):
        z = (rng.standard_normal(4) + 1j * rng.standard_normal(4)) if trial else np.ones(4)
        Dz = sum(z[m] * Dal[m] for m in range(4))
        n2 = np.linalg.norm(Pt[2] @ Dz @ Pp) ** 2
        n3 = np.linalg.norm(Pt[3] @ Dz @ Pp) ** 2
        Ik = [np.sum((np.conj(V_T1) * z)[CLASS == k]) for k in range(3)]
        c2 = Ik[0] + Ik[1] + Ik[2]
        c3 = Ik[0] + np.conj(R1) * Ik[1] + np.conj(R1) ** 2 * Ik[2]
        out.append((n2 / n3, abs(c2) ** 2 / abs(c3) ** 2))
    print("  F4  chiral ratio ||P2 D(z) P+||^2/||P3 D(z) P+||^2 vs |c2/c3|^2 "
          "(first row: equal weight):")
    for meas, pred in out:
        print(f"      measured {meas:.12f}   CG {pred:.12f}   ratio {meas / pred:.12f}")
    print(f"      closed form (phi^5/2 + 2 phi)/(phi^5/2 + 1) = "
          f"{(phi ** 2.5 + 2 * phi) / (phi ** 2.5 + 1):.12f}")


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for L in [int(a) for a in sys.argv[1:]] or [8, 10]:
        run(L, rng)
