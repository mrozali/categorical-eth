"""Walkthrough, part 1: the Fibonacci chain, its five sectors and the intertwiner, built on the lattice.

Follows the Letter, section "Non-invertible symmetry: the Fibonacci chain", and the note's sections on
the twisted sectors and on the intertwiner. Every step prints the quantity it checks. At L = 8 the script
runs in a few seconds; any L from 6 to 10 works:

    python supplementary/walkthrough/walk_fibonacci.py [L]

The saved output for L = 8 is walk_fibonacci_output.txt.
"""
import sys
from pathlib import Path

_code = Path(__file__).resolve().parents[2] / "code"
sys.path[:0] = [str(_code), str(_code / "fibonacci")]

import numpy as np                                                   # noqa: E402
import scipy.sparse as sp                                            # noqa: E402
from fib_syk_lib import Chain, phi, build_Wtau, fib, tau_cyc         # noqa: E402
from twisted_tube_complete import build_T_tau, build_H_tw            # noqa: E402
from eth_lib import untwisted_observables, twisted_observables       # noqa: E402
from eth_boundary_ops import insertion_family                        # noqa: E402
from eth_charged_string import string_arc                            # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 8
LAMS = (0.0, 0.8, 1.25)            # 1.25 is the chaotic point of the paper, 0 the integrable golden chain
OMEGA = np.exp(4j * np.pi / 5)     # topological spin of (tau, 1)
nrm = np.linalg.norm


def step(title):
    print(f"\n--- {title}")


# 1. The periodic chain. Basis: labelings of L links by {1, tau} with no two adjacent 1's (Fibonacci
#    fusion), dimension F_{L-1} + F_{L+1}. P_i = e_i/phi projects link i onto the vacuum channel, and
#    H(lambda) = sum_i [-P_i + (lambda/2)(P_i P_{i+1} + P_{i+1} P_i)].
step(f"periodic chain, L = {L}")
ch_u = Chain(L)
P = [ch_u.e(i).toarray() / phi for i in range(L)]
Hu = {lam: sum(-P[i] + 0.5 * lam * (P[i] @ P[(i + 1) % L] + P[(i + 1) % L] @ P[i]) for i in range(L))
      for lam in LAMS}
print(f"dim H_1 = {ch_u.D} = F_(L-1) + F_(L+1) = {fib(L - 1) + fib(L + 1)}")

# 2. The topological symmetry W_tau (the tau line wrapped around the circle) obeys the fusion rule
#    W^2 = W + 1, so its eigenvalues are phi and -1/phi. They split the periodic chain into the two
#    sectors W_+ (anyon (1,1)) and W_- (one component of the anyon (tau,tau)).
step("topological symmetry W_tau and the sectors W_+, W_-")
W = build_Wtau(ch_u)
print(f"||W^2 - W - 1|| = {nrm(W @ W - W - np.eye(ch_u.D)):.1e}   ||[W, H(1.25)]|| = {nrm(W @ Hu[1.25] - Hu[1.25] @ W):.1e}")
Pp = (W + np.eye(ch_u.D) / phi) / (phi + 1 / phi)
Pm = (phi * np.eye(ch_u.D) - W) / (phi + 1 / phi)
print(f"dim W_+ = {round(np.trace(Pp))},  dim W_- = {round(np.trace(Pm))}")

# 3. The twisted chain: a tau defect on the link between sites L and 1, i.e. L + 1 links with one marked.
#    The twisted translation T = g_0^dag tau_cyc moves the L anyons by one site and returns the defect to
#    its slot with one braid (an R-symbol). H_tw is the T-orbit of the same local density. T^L is a pure
#    tube element with eigenvalues 1, omega, conj(omega), omega = e^{4 pi i/5}: its eigenspaces are the
#    three monodromy sectors W_1 = (tau,tau), W_2 = (tau,1), W_3 = (1,tau), of dimensions F_{L+1}, F_L, F_L.
step("twisted chain and the monodromy sectors W_1, W_2, W_3")
ch_t = Chain(L + 1)
T = build_T_tau(ch_t)
Ht = {lam: build_H_tw(ch_t, T, lam, L) for lam in LAMS}
TL = np.linalg.matrix_power(T, L)
I_t = np.eye(ch_t.D)
Pi = {1: (TL - OMEGA * I_t) @ (TL - OMEGA.conj() * I_t) / ((1 - OMEGA) * (1 - OMEGA.conj())),
      2: (TL - I_t) @ (TL - OMEGA.conj() * I_t) / ((OMEGA - 1) * (OMEGA - OMEGA.conj())),
      3: (TL - I_t) @ (TL - OMEGA * I_t) / ((OMEGA.conj() - 1) * (OMEGA.conj() - OMEGA))}
print(f"dim H_tau = {ch_t.D},  ||T T^dag - 1|| = {nrm(T @ T.conj().T - I_t):.1e},  ||[H_tw, T]|| = {nrm(Ht[1.25] @ T - T @ Ht[1.25]):.1e}")
print(f"||T^L - (Pi_1 + omega Pi_2 + conj(omega) Pi_3)|| = {nrm(TL - Pi[1] - OMEGA * Pi[2] - OMEGA.conj() * Pi[3]):.1e}")
print(f"dims (W_1, W_2, W_3) = {tuple(round(np.trace(Pi[i]).real) for i in (1, 2, 3))},"
      f"  (F_(L+1), F_L, F_L) = {(fib(L + 1), fib(L), fib(L))}")
print(f"max_i ||[H_tw, Pi_i]|| = {max(nrm(Ht[1.25] @ Pi[i] - Pi[i] @ Ht[1.25]) for i in Pi):.1e}")
print("five sectors in two Hilbert spaces, four anyons: W_- and W_1 are the two components of (tau,tau)")


# 4. Isospectrality. The two components of (tau,tau) live in different Hilbert spaces with different
#    Hamiltonians, yet their spectra coincide, for every lambda.
def sector_spectrum(H, Proj):
    ev, V = np.linalg.eigh(Proj)
    V = V[:, ev > 0.5]
    return np.linalg.eigvalsh(V.conj().T @ H @ V)


step("isospectrality of W_- (periodic chain) and W_1 (twisted chain)")
for lam in LAMS:
    d = sector_spectrum(Hu[lam], Pm) - sector_spectrum(Ht[lam], Pi[1])
    print(f"lambda = {lam:4}:  max |E(W_-) - E(W_1)| = {np.abs(d).max():.1e}")

# 5. The intertwiner. E_21 maps W_- onto W_1. It is the orbit average of a seam insertion D(w) of the
#    defect, attached to the wrapped tau line S, with a dressing w in closed form (Z[phi^(1/2)] times braid
#    phases) and no fitted parameter:
#       E_21 = (1/c) (1/5L) sum_{n<5L} T^n D(w) S T_u^{-n} P_-,   c^2 = (4/sqrt 5)(1 - 2 phi^{-3/2}).
#    It is a partial isometry (E^dag E = P_-, E E^dag = Pi_1), commutes with translations, intertwines the
#    Hamiltonians at every lambda and carries every neutral observable to its twisted counterpart
#    (Letter eq. intertwinerprops). The neutral observables are the orbit averages of P_i (eps),
#    P_i P_{i+2} (c) and the current i[P_i, P_{i+1}] (j).
step("the intertwiner E_21 in closed form")
s = np.sqrt(phi)
w = np.array([1.0,
              (3 - 1 / phi - 2 / s) * np.exp(-2j * np.pi / 5),
              (2 * s - 1 / s - 2 / phi) * np.exp(-2j * np.pi / 5),
              (2 / (phi * s) - 1 / phi**2) * np.exp(-4j * np.pi / 5)])
Tu_inv = tau_cyc(ch_u).astype(complex).conj().T
S_line = string_arc(L, ch_u.states, ch_u.index, 0, L).toarray()      # tau line around the circle, open at the seam
fam = insertion_family(L, ch_u, ch_t)                                # the four admissible seam junctions
Y0 = sum(w[m] * fam[m].toarray() for m in range(4)) @ S_line
Y = np.zeros_like(Y0, dtype=complex)
Tn, Tun = np.eye(ch_t.D, dtype=complex), np.eye(ch_u.D, dtype=complex)
for n in range(5 * L):
    Y += Tn @ Y0 @ Tun
    Tn, Tun = T @ Tn, Tun @ Tu_inv
E = Y / (5 * L) @ Pm
c2 = np.trace(E.conj().T @ E).real / np.trace(Pm)
E21 = E / np.sqrt(c2)
print(f"c^2 = {c2:.15f}   closed form (4/sqrt5)(1 - 2 phi^-3/2) = {4 / np.sqrt(5) * (1 - 2 * phi**-1.5):.15f}")
print(f"||E^dag E - P_-|| = {nrm(E21.conj().T @ E21 - Pm):.1e}   ||E E^dag - Pi_1|| = {nrm(E21 @ E21.conj().T - Pi[1]):.1e}")
print(f"covariance ||T E T_u^-1 - E|| = {nrm(T @ E21 @ Tu_inv - E21):.1e}")
for lam in LAMS:
    print(f"lambda = {lam:4}:  ||H_tw E - E H_untw|| = {nrm(Ht[lam] @ E21 - E21 @ Hu[lam]):.1e}")
Ou = untwisted_observables(ch_u)
Ot = twisted_observables(ch_t, sp.csr_matrix(T), L)
for name in ("eps", "c2", "j"):
    lhs = E21 @ Ou[name].toarray() @ E21.conj().T
    rhs = Pi[1] @ Ot[name].toarray() @ Pi[1]
    print(f"transport of {name:3s}: ||E O E^dag - Pi_1 O^tw Pi_1|| / ||O^tw|| = {nrm(lhs - rhs) / nrm(rhs):.1e}")

# 6. The monodromy matrix Q of the Letter (Supplemental Material, eq. Cmatrix). A charged operator ends on the lattice in one of four
#    junction types; translating it once around the circle, starting from the sector W_+, acts on the junction amplitudes by Q, built
#    from F- and R-symbols. Q^5 = 1, its characteristic polynomial is (z-1)^2 (z^2 + phi z + 1), and its left
#    eigenvectors are the endpoint caps of definite anyon type (code/checks/check_qmatrix_caps.py).
step("monodromy matrix Q and the endpoint caps")
F11, F1t = 1 / phi, phi**-0.5
R1, Rt = np.exp(4j * np.pi / 5), np.exp(-3j * np.pi / 5)
Q = np.array([[0, 0, 0, phi**0.5 * R1],
              [F11 / Rt, 0, 1, 0],
              [F11**2 * R1**2, F11, F11**2, 0],
              [F11 * F1t / R1, F11 * F1t / Rt, F11 * F1t * R1**2, 0]])
print(f"||Q^5 - 1|| = {nrm(np.linalg.matrix_power(Q, 5) - np.eye(4)):.1e}")
print(f"max |charpoly(Q) - (z-1)^2(z^2 + phi z + 1)| = {np.abs(np.poly(Q) - np.polymul([1, -2, 1], [1, phi, 1])).max():.1e}")
caps = {"(tau,1)": [F1t, F1t, -F1t, 1],
        "(1,tau)": [F1t * R1**2, F1t * R1, -F1t * R1, 1],
        "(tau,tau)": [F1t * R1, F1t * Rt, phi**-1.5 * Rt, 1]}
for name, v in caps.items():
    v = np.array(v)
    row = v.conj() @ Q
    theta = row @ v / (v.conj() @ v)
    print(f"cap {name:9s}: v^dag Q = theta v^dag with theta = {theta.real:+.6f}{theta.imag:+.6f}i,"
          f"  residual {nrm(row - theta * v.conj()):.1e}")
