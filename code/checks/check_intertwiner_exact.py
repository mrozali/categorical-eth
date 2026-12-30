"""
The noncentral tube intertwiner E_21 as an EXACT, parameter-free covariant lasso
(note, section "Anyon chain calculations", subsection "The doublet intertwiner", eqs. e21network and e21dressing):

    E_21 = (1/c) (1/5L) sum_{n=0}^{5L-1} T_tw^n D(w) S T_u^{-n} P_-,
    c^2 = (4/sqrt5)(1 - 2 phi^{-3/2}),
    w   = (1, (3 - 1/phi - 2 phi^-1/2) R1^2, (2 phi^1/2 - phi^-1/2 - 2/phi) R1^2,
           (2 phi^-3/2 - 1/phi^2) conj(R1)),   R1 = e^{4 pi i/5},
    junction order (x_{L-1}, y_0, x_0) = (1tt),(tt1),(ttt),(t1t)  [eth_boundary_ops.TYPES]

S = string_arc(L, a=0, r=L): the wrapped tau-line open at the seam; D(w): seam
insertion family; P_- = W_- projector.  NO reflection, NO fitted parameter.
The momentum-projected network is the covariant orbit average above. A reflection, when used, is only the conversion to the k -> -k
convention of the numerical reference intertwiner of eth_doublet_we.py and is not intrinsic. The dressing has closed forms in
Z[phi^{+-1/2}] times braid phases (residual 1e-14), in u = phi^-1/2 the moduli are 3-2u-u^2, u-2u^2+2u^3, 2u^3-u^4.
Checks printed per L: range in W_1, partial isometry, intertwining of H(lambda)
for lambda = 0, 0.8, 1.25, exact covariance T_tw E T_u^-1 = E, W_+ leakage of the
un-projected sum, per-block phase vs the spectral E_21 . K_u, transport of eps and
of the current j with sign +1.   Run: sci venv, args = list of L (default 6 8).
"""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR

import sys, numpy as np, scipy.linalg as la
from lasso_lib import get_state, TYPES
from eth_boundary_ops import insertion_family
from eth_charged_string import string_arc
from twisted_tube_complete import tau_cyc
from fib_syk_lib import phi
s = np.sqrt(phi)
W_EXACT = np.array([1.0,
    (3 - 1/phi - 2/s) * np.exp(-2j*np.pi/5),
    (2*s - 1/s - 2/phi) * np.exp(-2j*np.pi/5),
    (2/(phi*s) - 1/phi**2) * np.exp(-4j*np.pi/5)])
def run(L):
    st = get_state(L, verbose=False)
    ch_u, ch_t = st["ch_u"], st["ch_t"]
    Vm, Vp, Q1, Q2, Q3 = st["Vm"], st["Vp"], st["Q1"], st["Q2"], st["Q3"]
    Pm = Vm @ Vm.conj().T; Pi1 = Q1 @ Q1.conj().T
    T = st["T"]; Tu = tau_cyc(ch_u).astype(complex); Tu_inv = Tu.conj().T
    Hu = {k: np.asarray(v.toarray() if hasattr(v,"toarray") else v, dtype=complex) for k,v in st["Hu"].items()}
    Ht = {k: np.asarray(v.toarray() if hasattr(v,"toarray") else v, dtype=complex) for k,v in st["Ht"].items()}
    Su = string_arc(L, ch_u.states, ch_u.index, 0, L).toarray().astype(complex)
    fam = insertion_family(L, ch_u, ch_t)
    Y0 = sum(W_EXACT[m]*fam[m].toarray().astype(complex) for m in range(4)) @ Su
    Y = np.zeros_like(Y0); Tn = np.eye(ch_t.D, dtype=complex); Tun = np.eye(ch_u.D, dtype=complex)
    for n in range(5*L):
        Y += Tn @ Y0 @ Tun; Tn = T @ Tn; Tun = Tun @ Tu_inv
    Y /= (5*L)
    E = Y @ Pm
    G = E.conj().T @ E; c2 = np.trace(G).real/np.trace(Pm).real; c = np.sqrt(c2)
    E21 = E / c
    print(f"\n=== L={L} ===  c^2 = {c2:.16f}  1/c^2 = {1/c2:.15f}")
    print(f"  range: W1 {np.linalg.norm(Pi1@E21)**2/np.linalg.norm(E21)**2:.15f}  W2 {np.linalg.norm(Q2@Q2.conj().T@E21):.1e}  W3 {np.linalg.norm(Q3@Q3.conj().T@E21):.1e}")
    print(f"  partial isometry: ||E^dag E - P_-|| = {np.linalg.norm(E21.conj().T@E21 - Pm):.2e}   ||E E^dag - Pi_1|| = {np.linalg.norm(E21@E21.conj().T - Pi1):.2e}")
    for lam in sorted(Hu):
        print(f"  lam={lam}: ||H_tw E - E H_u|| = {np.linalg.norm(Ht[lam]@E21 - E21@Hu[lam]):.2e}")
    Z = T @ E21 @ Tu_inv; a = np.vdot(E21.ravel(), Z.ravel())/np.vdot(E21.ravel(), E21.ravel())
    print(f"  covariance T_tw E T_u^-1 = a E: a = {a:.12f}  resid {np.linalg.norm(Z - a*E21):.2e}")
    # W_+ source component of the un-projected Y (what P_- removes)
    print(f"  unprojected Y: fraction sourced from W_+ = {np.linalg.norm(Y@(Vp@Vp.conj().T))**2/np.linalg.norm(Y)**2:.6f}")
    # relation to canonical spectral E_21 (which pairs k_t=-k_u): compare E21 with E21_spec K_u blockwise
    E21s = Q1 @ st["U_K"].conj().T @ Vm.conj().T
    Ku = np.zeros((ch_u.D, ch_u.D))
    for ci, st_ in enumerate(ch_u.states):
        r = int(format(int(st_), f'0{L}b')[::-1], 2); Ku[ch_u.index[r], ci] = 1.0
    R = E21s @ Ku
    # per-block phase between E21 (covariant) and E21s K_u
    for b in st["blocks"]:
        Qt = b["Qt"]; Qu = [bb["Qu"] for bb in st["blocks"] if bb["ku"] == b["kt"]][0]
        Ek = Qt.conj().T @ Q1.conj().T @ E21 @ Vm @ Qu; Rk = Qt.conj().T @ Q1.conj().T @ R @ Vm @ Qu
        z = np.vdot(Ek.ravel(), Rk.ravel())/np.vdot(Ek.ravel(), Ek.ravel())
        print(f"    block kt={b['kt']}: E21_spec K_u = z * E21_cov,  |z|={abs(z):.10f} arg/pi={np.angle(z)/np.pi:+.10f}  resid={np.linalg.norm(Rk - z*Ek)/np.linalg.norm(Rk):.1e}")
    # transport of observables: eps (P_1 density, orbit-averaged) and current j
    def Puntw(i):  return ch_u.e(i).toarray().astype(complex)/phi
    def Ptw(i):    return ch_t.e(i).toarray().astype(complex)/phi
    eps_u = sum(Puntw(i) for i in range(L))/L
    j_u = sum(1j*(Puntw(i)@Puntw((i+1)%L) - Puntw((i+1)%L)@Puntw(i)) for i in range(L))/L
    # twisted orbit averages of P_1 and i[P_1,P_2] under T_tw (eq. obstw)
    def tw_avg(o):
        acc = np.zeros_like(o); Tn = np.eye(ch_t.D, dtype=complex)
        for n in range(L):
            acc += Tn @ o @ Tn.conj().T; Tn = T @ Tn
        return acc/L
    eps_t = tw_avg(Ptw(1)); j_t = tw_avg(1j*(Ptw(1)@Ptw(2) - Ptw(2)@Ptw(1)))
    # O_c = (1/L) sum_i P_i P_{i+2}, twisted orbit average of P_1 P_3 (eq. obstw)
    c_u = sum(Puntw(i)@Puntw((i+2)%L) for i in range(L))/L; c_t = tw_avg(Ptw(1)@Ptw(3))
    for name, ou, ot in (("eps", eps_u, eps_t), ("c", c_u, c_t), ("j", j_u, j_t)):
        lhs = E21 @ ou @ E21.conj().T; rhs = Pi1 @ ot @ Pi1
        sgn = np.vdot(rhs.ravel(), lhs.ravel()).real/np.vdot(rhs.ravel(), rhs.ravel()).real
        print(f"  transport {name}: E21 O E12 = ({sgn:+.10f}) * Pi_1 O^tw Pi_1,  resid {np.linalg.norm(lhs - sgn*rhs)/np.linalg.norm(rhs):.2e}")
    return c2
for L in [int(a) for a in sys.argv[1:]] or [6, 8]:
    run(L)
