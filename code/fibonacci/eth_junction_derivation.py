"""
Analytic derivation of the canonical tau-line endpoint junctions measured
in eth_canonical_junction.py, and the tier prediction for the string
pencil of eth_string_multiplets.py  (the note, supplementary/note/categorical_eth_note.tex, boundary-changing
+ endpoint-multiplet sections).

DERIVATION.  Let D(w) = sum_mu w_mu D_mu be the 4-dim seam
insertion family (types mu = (x_{L-1}, y_0, x_0) in the basis
[(0,1,1), (1,1,0), (1,1,1), (1,0,1)]), and P_+ the vacuum (W_tau = phi)
projector of the source chain.  The lattice fact that closes the
derivation (verified 1e-15 at L = 8, 10):

    T_tw^L  D_mu  P_+  =  sum_nu  C[nu, mu]  D_nu  P_+ ,

i.e. the *monodromy* -- dragging the endpoint once around the ring --
acts on the vacuum-source insertion family as an L-INDEPENDENT 4x4
matrix C with C^5 = 1: the tube-algebra action of the wrapped tau line
on the endpoint module V_end.  (On the W_- source the wrapped line also
braids the source (tau,taubar) charge and the family alone does not
close -- exactly why only the vacuum-source channels are rank-1.)

Writing the graded average O_s(w) = (1/5L) sum_n e^{-2pi i s n/5L}
T_tw^n D(w) T_u^{-n} and splitting n = qL + p (T_u^L = 1):

    O_s(w) P_+  =  Dbar_s( P_s w ) P_+ ,     P_s = spectral projector
                                             of C on eigenvalue e^{2pi i s/5},

so the s-class channel is EXACTLY rank dim(P_s), and its coefficient
functional is the LEFT eigenvector of C (the measured Gram eigenvector
is its complex CONJUGATE: for M^mu = u[mu] R the Gram is
G = conj(u) u^T <|R|^2>).  Eigenvalues of C =
{1, 1, e^{4pi i/5}, e^{-4pi i/5}} = the Z(Fib) monodromies
{(tau,taubar) x2, (tau,1), (1,taubar)}: charge quantization derived.

Closed form (omega = e^{i pi/5}; R1 = R^{tautau}_1 = omega^4,
Rt = R^{tautau}_tau = omega^{-3}; F = F^{tautautau}_tau,
F_{1t} = phi^{-1/2}, F_{11} = phi^{-1}, F_{tt} = -phi^{-1}):

        [ 0                0               0              phi^{1/2} R1 ]
    C = [ F_11 /Rt         0               1              0            ]
        [ F_11^2 R1^2      F_11            F_11^2         0            ]
        [ F_11 F_1t /R1    F_11 F_1t /Rt   F_11 F_1t R1^2 0            ]

(entry C[nu,mu] = amplitude for a type-mu insertion to land on type nu
after the endpoint wraps the ring; magnitudes = F products, phases =
R/braid phases -- recognized and verified at 1e-12, not derived
move-by-move).  Measured-side junction vectors (conj = left eigenvector
of C, i.e. conj(v_c) C = e^{2pi i s_c/5} conj(v_c)), normalized to the
largest component:

    v_(tau,1)    = ( F_1t,       F_1t,      F_tt/F_1t,      1 )
                 = ( phi^-1/2,   phi^-1/2,  -phi^-1/2,      1 )
    v_(1,taubar) = v_(tau,1) .* ( R1^2, R1, R1, 1 )        [component-wise]
    (tau,taubar) plane: orthogonal frame picked by the ETH Gram
    w_a = ( F_1t R1,        F_1t Rt,   F_1t F_11 Rt,  1 )
    w_b = ( F_11^2 /R1^2,   F_11^2,    1,             F_1t F_11 R1^2 )

All verified against the MEASURED L = 16 ETH Gram eigenvectors
(eth_canonical_junction.junction_vectors) at < 1e-12.

TIER PREDICTION.  Endpoint charges c1, c2 fuse with
probability P_c = d_c/(d_c1 d_c2) into total charge c; with the ETH
Grams entropy-weighted by e^{Sbar} = sqrt(rho_a rho_b), the pencil
(G_pm, G_mm) eigenvalue of a pair class is

    lam = P_(tt) f_(tt) / sum_c P_c f_c ,   f_c = channel-universal
                                            charge-c spectral strength

(the sqrt(rho_-/rho_+) -> phi entropy factor is already absorbed by the
e^{Sbar} weighting: G_pm = f^{pm}, G_mm = f^{mm} directly).  Exact
consequences: chiral squares -> lam = 0 (2 modes); mixed-chiral
(tau,1)x(1,taubar) -> lam = 1 exactly; chiral x (tt) octet ->
lam = 1/(1 + phi^-1 r_chi), so the measured octet at 1 forces
r_chi = f_chir/f_tt << 1; (tt)^2 triplet ->
lam = 1/(1 + phi^-2 r_0 + 2 phi^-1 r_chi), r_0 = f_11/f_tt.
Candidates phi^-2, 1/(2phi), phi^-3  <=>  r_0 = phi^3, sqrt5 phi^2,
2 phi^3.  The data (eth_string_multiplets.npz) is compared below.

Run from fib_chain/:
  python eth_junction_derivation.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import numpy as np
import scipy.sparse as sp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    _HERE,
    os.path.join(_HERE, "..", "..", "common", "code"),
    os.path.join(_HERE, "..", "..", "exploration"),
    os.path.dirname(os.path.abspath(__file__)),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eth_boundary_ops import insertion_family, graded_averages, TYPES, shift_perm
from twisted_sparse_stats import build_sparse
from fib_chain_L22 import build_Wtau
from fib_syk_lib import Chain, phi

FAILS = []
OM = np.exp(1j * np.pi / 5)              # omega = e^{i pi/5}
R1, RT = OM ** 4, OM ** -3               # R^{tt}_1 = e^{4pi i/5}, R^{tt}_tau = e^{-3pi i/5}
F11, F1T, FTT = 1 / phi, phi ** -0.5, -1 / phi   # F^{ttt}_t entries


def gate(name, val, tol=1e-12):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def canon(v):
    v = np.asarray(v, dtype=complex)
    return v / v[np.argmax(np.abs(v))]


# ----------------------------------------------------------- closed forms

C_AN = np.array([
    [0,               0,             0,              phi ** 0.5 * R1],
    [F11 / RT,        0,             1,              0],
    [F11 ** 2 * R1 ** 2, F11,        F11 ** 2,       0],
    [F11 * F1T / R1,  F11 * F1T / RT, F11 * F1T * R1 ** 2, 0]])

V2 = np.array([F1T, F1T, FTT / F1T, 1])                      # (tau,1),   s = 2
V3 = V2 * np.array([R1 ** 2, R1, R1, 1])                     # (1,taubar), s = 3
WA = np.array([F1T * R1, F1T * RT, F1T * F11 * RT, 1])       # (tau,taubar) frame
WB = np.array([F11 ** 2 / R1 ** 2, F11 ** 2, 1, F1T * F11 * R1 ** 2])


def vacuum_projector(L, ch_u):
    Wp_ = f"Wtau_L{L}.npz"
    W = (sp.load_npz(Wp_) if os.path.exists(Wp_)
         else build_Wtau(L, ch_u.states, verbose=False)).toarray()
    return (W - (-1 / phi) * np.eye(ch_u.D)) / (phi + 1 / phi)


def extract_C(L):
    """Monodromy matrix on the vacuum-restricted insertion family."""
    ch_u = Chain(L)
    ch_t, T_t, _ = build_sparse(L, 1.25)
    Pp = vacuum_projector(L, ch_u)
    fam = insertion_family(L, ch_u, ch_t)
    DmP = [fam[mu].toarray() @ Pp for mu in range(4)]
    G = np.array([[np.vdot(DmP[a], DmP[b]) for b in range(4)]
                  for a in range(4)])
    TL = np.linalg.matrix_power(T_t.toarray(), L)
    C = np.zeros((4, 4), complex)
    resid = 0.0
    for mu in range(4):
        Y = TL @ DmP[mu]
        coef = np.linalg.solve(G, [np.vdot(DmP[nu], Y) for nu in range(4)])
        C[:, mu] = coef
        R = Y - sum(coef[nu] * DmP[nu] for nu in range(4))
        resid = max(resid, np.linalg.norm(R) / np.linalg.norm(Y))
    return C, resid, (ch_u, ch_t, T_t, Pp, fam)


def main():
    t0 = time.time()
    print("=== closed-form gates (pure linear algebra) ===")
    gate("C^5 = 1", np.linalg.norm(np.linalg.matrix_power(C_AN, 5) - np.eye(4)))
    ev = np.linalg.eigvals(C_AN)
    tgt = np.array([1, 1, np.exp(4j*np.pi/5), np.exp(-4j*np.pi/5)])
    key = lambda z: np.sort(np.round(np.angle(z), 10) + 1j*0)
    gate("eig(C) = {1,1,e^{+-4pi i/5}} (Z(Fib) monodromies)",
         np.abs(np.exp(1j*key(ev)) - np.exp(1j*key(tgt))).max()
         + np.abs(np.abs(ev) - 1).max())
    # unitarity in the dimension-normalized junction basis: with the junction
    # norms dd = d_{x0} d_{xl} (TYPES order), S C S^-1 is unitary, equivalently
    # C^dag diag(dd) C = diag(dd)  (paper: normalized-junctions remark, app C).
    dd = np.diag([phi, phi, phi**2, phi**2])
    gate("C unitary in dim-normalized basis (C^dag dd C = dd)",
         np.abs(C_AN.conj().T @ dd @ C_AN - dd).max())
    gate("v_(tau,1):    conj = left-eig, eigenvalue e^{4pi i/5}",
         np.linalg.norm(np.conj(V2) @ C_AN - np.exp(4j*np.pi/5) * np.conj(V2)))
    gate("v_(1,taubar): conj = left-eig, eigenvalue e^{-4pi i/5}",
         np.linalg.norm(np.conj(V3) @ C_AN - np.exp(-4j*np.pi/5) * np.conj(V3)))
    gate("w_a: conj = left-eig, eigenvalue 1",
         np.linalg.norm(np.conj(WA) @ C_AN - np.conj(WA)))
    gate("w_b: conj = left-eig, eigenvalue 1",
         np.linalg.norm(np.conj(WB) @ C_AN - np.conj(WB)))
    gate("w_a orthogonal to w_b (Gram frame)", abs(np.vdot(WA, WB)))

    print("\n=== lattice extraction of C (monodromy on vacuum source) ===")
    Cs = {}
    for L in (8, 10):
        C, resid, ctx = extract_C(L)
        Cs[L] = (C, ctx)
        gate(f"L={L}: T_tw^L D P+ closes on the family", resid)
        gate(f"L={L}: C(lattice) = C(closed form)",
             np.abs(C - C_AN).max())
    gate("L-independence: C(8) = C(10)",
         np.abs(Cs[8][0] - Cs[10][0]).max())

    print("\n=== operator-level junctions from graded averages (L = 8) ===")
    ch_u, ch_t, T_t, Pp, fam = Cs[8][1]
    L = 8
    T_u = shift_perm(L, ch_u.states, ch_u.index)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0, 2, 3))
          for mu in fam}
    meas = {}
    for s, rk in ((2, 1), (3, 1), (0, 2)):
        A = np.array([(Og[mu][s].toarray() @ Pp).ravel() for mu in range(4)])
        G = A.conj() @ A.T
        evs, U = np.linalg.eigh(G)
        gate(f"s={s}: vacuum-source channel rank = {rk}",
             evs[-rk-1] / evs[-1], tol=1e-10)
        meas[s] = [canon(U[:, -1-i]) for i in range(rk)]
    gate("s=2 Gram vector = v_(tau,1)",
         np.abs(meas[2][0] - canon(V2)).max())
    gate("s=3 Gram vector = v_(1,taubar)",
         np.abs(meas[3][0] - canon(V3)).max())
    A_ = np.linalg.qr(np.column_stack([WA, WB]))[0]
    B_ = np.linalg.qr(np.column_stack(meas[0]).astype(complex))[0]
    sv = np.linalg.svd(A_.conj().T @ B_, compute_uv=False)
    gate("s=0 Gram plane = {w_a, w_b} plane", np.abs(1 - sv).max())

    print("\n=== verification against the MEASURED L = 16 ETH junctions ===")
    from eth_canonical_junction import junction_vectors
    out = junction_vectors(16)
    gate("L=16 sector (2) = v_(tau,1)",
         np.abs(canon(out[2][0]) - canon(V2)).max())
    gate("L=16 sector (3) = v_(1,taubar)",
         np.abs(canon(out[3][0]) - canon(V3)).max())
    d_a = min(np.abs(canon(out[1][i]) - canon(WA)).max() for i in range(2))
    d_b = min(np.abs(canon(out[1][i]) - canon(WB)).max() for i in range(2))
    gate("L=16 (tau,taubar) Gram frame = {w_a, w_b}", max(d_a, d_b))

    # ------------------------------------------------------ tier prediction
    print("\n=== task 2: string-pencil tier prediction vs data ===")
    print("  pair classes of V_end = (t,1) + (1,tb) + 2(t,tb)   [t = tau]")
    print("  P_c = d_c/(d_c1 d_c2); pencil lam = P_tt f_tt / sum_c P_c f_c")
    print("  (e^{Sbar} = sqrt(rho_a rho_b) weighting already cancels the")
    print("   entropy factor sqrt(rho_-/rho_+) -> phi: lam is a pure f-ratio)")
    print("  DERIVED exactly:")
    print("   * chiral^2 (2 modes):      lam = 0    (no (t,tb) in c1xc2)")
    print("   * (t,1)x(1,tb) (2 modes):  lam = 1    (single charge (t,tb)")
    print("     feeds both channels; channel-universal f_tt)")
    print("   * chiral x (t,tb) (8 modes): lam = 1/(1 + phi^-1 r_chi)")
    print("   * (t,tb)^2 (4-1 modes):    lam = 1/(1 + phi^-2 r_0 + 2 phi^-1 r_chi)")
    print("  candidate closed forms for the suppressed tier:")
    for lab, lam in (("phi^-2", phi**-2), ("1/(2phi)", 1/(2*phi)),
                     ("phi^-3", phi**-3)):
        r0 = (1/lam - 1) * phi**2
        print(f"   lam = {lab} = {lam:.4f}  <=>  r_0 = f_11/f_tt = {r0:.4f}")
    d = np.load(os.path.join(DATA_DIR, "fibonacci", "eth_string_multiplets.npz"))
    print("\n  measured pencil spectra (lam_pm):")
    tiers, octet = [], []
    for k in sorted(d.files):
        if "lam_pm" not in k:
            continue
        lam = d[k]
        print(f"   {k}: " + ", ".join(f"{x:.4f}" for x in lam))
        tiers.append(lam[10:13])
        octet.append(lam[:10])
    tiers = np.array(tiers)
    octet = np.concatenate(octet)
    r_chi = (1/np.clip(octet, 1e-9, None) - 1) * phi
    print(f"\n  ten-mode cluster: mean {octet.mean():.3f} -> "
          f"r_chi = {np.mean(r_chi):+.3f} +- {np.std(r_chi):.3f}  "
          f"(chiral reduced strength consistent with 0; |r_chi| << 1 is the")
    print("   *content* of the octet sitting at 1 -- measured, not derived)")
    tl18 = tiers[-2:]         # L = 18 rows (least finite-size)
    tmean = tl18.mean()
    r0_meas = (1/tmean - 1) * phi**2
    print(f"  suppressed triplet, L=18: {np.round(tl18, 4).tolist()}")
    print(f"   common-value fit: mean lam = {tmean:.4f} -> r_0 = {r0_meas:.3f}")
    for lab, lam in (("phi^-2", phi**-2), ("1/(2phi)", 1/(2*phi)),
                     ("phi^-3", phi**-3)):
        print(f"   {lab} = {lam:.4f}: off by {100*(tmean/lam-1):+.1f}%")
    print("  VERDICT: closest closed form is 1/(2phi) (r_0 = sqrt5 phi^2 =")
    print(f"   phi + phi^3 = 5.854); phi^-2 ({100*(tmean/phi**-2-1):+.0f}%) "
          f"and phi^-3 ({100*(tmean/phi**-3-1):+.0f}%) are")
    print("   disfavored as the common value.  BUT the three modes are")
    print("   resolved and split (~0.35 / 0.28 / 0.25, stable across r at")
    print("   L=18): the two (t,tb) junction copies w_a, w_b enter the pair")
    print("   fusion with unequal weights, so a single common tier value is")
    print("   not the complete story; the copy-resolved prediction needs the")
    print("   pair fusion of w_a/w_b through the string body (open).")
    print(f"\ntotal {time.time()-t0:.0f}s")
    print("ALL PASS" if not FAILS else "FAILURES: " + str(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
