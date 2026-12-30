"""
Copy-resolved endpoint calculations (continuation of eth_junction_derivation.py).

TARGET 1 -- the "3/2" chirality ratio, derived.  The vacuum-source chiral
channels are exactly rank one:  O_s(w) P_+ = (u_s^T w) X_s  with
u_s = conj(v_s) the closed-form junction functional.  The bare insertion is
w = (1,1,1,1), so the vacuum-source strength ratio factorizes exactly:

    strength(2)/strength(3) = |sum u_2|^2 / |sum u_3|^2  *  f_2/f_3 ,
    f_s = strength of the canonically-normalized reduced operator X_s.

The coupling factor is pure F/R data:

    sum u_2 = 1 + phi^{-1/2},        sum u_3 = 1 + phi^{-1/2} e^{2 pi i/5}
    (the two off-junction R-dressed components cancel pairwise in BOTH sums;
     only the (0,1,1)-type dressing survives, with its R_1^2 phase in s = 3)

    R_kin = |1 + phi^{-1/2}|^2 / |1 + phi^{-1/2} e^{2pi i/5}|^2
          = (phi^{5/2} + 2 phi) / (phi^{5/2} + 1)  =  1.5163901879...

using 2 cos(2pi/5) = phi^{-1}.  The measured sequence 1.496 (L=16),
1.525(18) (L=18), 1.512(11) (L=20) [weighted 18+20: 1.5155(94)] sits at
0.1 sigma from R_kin and 1.7 sigma from 3/2: the asymmetry is NOT the
rational 3/2 -- it is R_kin, PROVIDED f_2/f_3 -> 1.  This script measures
f_2/f_3 directly (Frobenius = whole-spectrum, and ETH-windowed) at small L.

TARGET 2 -- the copy-resolved tier triplet.  The doubly-(tau,taubar) pair
class of the two-endpoint string is the 4-dim space D4 = P_L (x) Q_R
(left/right (t,tb) 2-planes).  Everything kinematic is extracted with NO
basis assumption:
  * ker F_pm  (Frobenius Gram of P_- O P_+)  =  {chi_2, chi_3, null}:
    the two chiral squares are found as the rank-one-reshape directions
    and FACTORED, chi_c = p_c (x) q_c  -- the string-side chiral junctions;
  * the (t,tb) planes from kernel intersections:
        Q_R = {u : p_2 (x) u in ker F_pp} intersect {u : p_3 (x) u in ker F_pp},
    (fusion selection: p_2 (x) u reaches total (1,1) only for u ~ q_2),
    and mirror-wise for P_L;
  * D4 = P_L (x) Q_R;  the exact translation-average null lies INSIDE D4
    (gate) -- proving the note's "counting consistent with (t,tb)^2" claim;
  * the copy-resolved pencil on D4/null:
        lam_i = 1 / (1 + rho * beta_i),
        beta_i = generalized eigenvalues of (F_pp|D4, F_pm|D4),
    with ONE dynamical scale rho = f_(1,1)/f_(t,tb) x (channel kinematics);
    the beta RATIOS are parameter-free predictions for the measured
    triplet splitting (eth_string_multiplets.npz).
  * junction transfer: the seam -> string-endpoint intertwiner is tested
    to be monomial (perm [0,1,3,2] x diagonal), transferring the derived
    closed-form frame {w_a, w_b} to the string endpoints.

Run from fib_chain/:
  python eth_copy_resolved.py [part1|part2|all]
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "exploration")
from fib_syk_lib import Chain, phi, fib
from fib_chain_L22 import build_H_sparse, momentum_orbits, momentum_basis, wtau_split
from twisted_sparse_stats import build_sparse
from eth_boundary_ops import insertion_family, graded_averages
from eth_charged_string import shift_perm
from eth_string_multiplets import (string_family, orbit_avg, build_blocks,
                                   gram_matrices, win)
from eth_junction_derivation import (C_AN, V2, V3, WA, WB, R1, RT,
                                     F11, F1T, FTT, vacuum_projector, canon)

FAILS = []
LAMBDA = 1.25
OM = np.exp(1j * np.pi / 5)


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


# ======================================================================
# PART 1 -- the chirality ratio
# ======================================================================

R_KIN = (phi ** 2.5 + 2 * phi) / (phi ** 2.5 + 1)


def part1_closed_forms():
    print("=== part 1: closed forms ===")
    u2, u3 = np.conj(V2), np.conj(V3)
    gate("sum u_2 = 1 + phi^-1/2", abs(u2.sum() - (1 + phi ** -0.5)))
    gate("sum u_3 = 1 + phi^-1/2 e^{2pi i/5}",
         abs(u3.sum() - (1 + phi ** -0.5 * np.exp(2j * np.pi / 5))))
    gate("R_kin = (phi^5/2 + 2phi)/(phi^5/2 + 1)",
         abs(abs(u2.sum()) ** 2 / abs(u3.sum()) ** 2 - R_KIN))
    print(f"  R_kin = {R_KIN:.10f}   (3/2 = 1.5, phi = {phi:.4f})")
    print("  measured: 1.496 (L=16), 1.525(18) (L=18), 1.512(11) (L=20)")
    w = np.array([1 / 0.018 ** 2, 1 / 0.011 ** 2])
    v = np.array([1.525, 1.512])
    m, e = (w * v).sum() / w.sum(), 1 / np.sqrt(w.sum())
    print(f"  weighted L=18+20: {m:.4f}({e:.4f}) -> pulls: "
          f"3/2 {(m-1.5)/e:+.2f}s, R_kin {(m-R_KIN)/e:+.2f}s, "
          f"phi {(m-phi)/e:+.2f}s")


def part1_lattice(L, do_windowed=True):
    """Exact rank-1 factorization + f_2/f_3 (Frobenius and windowed)."""
    print(f"\n--- part 1 lattice, L = {L} ---")
    t0 = time.time()
    ch_u = Chain(L)
    ch_t, T_t, H_t = build_sparse(L, LAMBDA)
    T_u = shift_perm(L, ch_u.states, ch_u.index)
    import os
    Wp_ = f"Wtau_L{L}.npz"
    W_sp = (sp.load_npz(Wp_) if os.path.exists(Wp_)
            else __import__("fib_chain_L22").build_Wtau(
                L, ch_u.states, verbose=False))
    Pp_sp = ((W_sp + sp.identity(ch_u.D) / phi) / (phi + 1 / phi)).tocsr()
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(2, 3))
          for mu in fam}
    print(f"  graded averages done ({time.time()-t0:.0f}s)")

    def O_of(w, s):
        return (sum(w[mu] * Og[mu][s] for mu in range(4)) @ Pp_sp).tocsr()

    A2_bare, A3_bare = O_of(np.ones(4), 2), O_of(np.ones(4), 3)
    A2_def, A3_def = O_of(V2, 2), O_of(V3, 3)

    # exact rank-1 factorization: O_s(1)P+ = c_s O_s(v_s)P+,
    # c_s = (u_s^T 1)/(u_s^T v_s)
    u2, u3 = np.conj(V2), np.conj(V3)
    for tag, Ab, Ad, u, v in (("2", A2_bare, A2_def, u2, V2),
                              ("3", A3_bare, A3_def, u3, V3)):
        c_pred = u.sum() / (u @ v)
        resid = sp.linalg.norm(Ab - c_pred * Ad) / sp.linalg.norm(Ab)
        gate(f"L={L} s={tag}: O_s(1)P+ = [(u.1)/(u.v)] O_s(v)P+", resid)

    g2b, g3b = sp.linalg.norm(A2_bare) ** 2, sp.linalg.norm(A3_bare) ** 2
    g2d, g3d = sp.linalg.norm(A2_def) ** 2, sp.linalg.norm(A3_def) ** 2
    qF = (g2d / abs(u2 @ V2) ** 2) / (g3d / abs(u3 @ V3) ** 2)
    gate(f"L={L}: Frobenius bare ratio == R_kin * qF",
         abs(g2b / g3b - R_KIN * qF) / (g2b / g3b), tol=1e-12)
    print(f"  L={L}: bare Frobenius ratio g2/g3 = {g2b/g3b:.6f}, "
          f"qF = f2/f3 (Frobenius, canon-normalized) = {qF:.6f}")

    out = {"qF": qF, "bareF": g2b / g3b}
    if not do_windowed:
        return out

    # ---- ETH-windowed ratio (same protocol as eth_step3_ratio_L20) ----
    H_u = build_H_sparse(L, LAMBDA, ch_u.states).astype(complex)
    W = W_sp.astype(complex)
    orbits, _ = momentum_orbits(ch_u.states, L)
    fiveL = 5 * L
    rng = np.random.default_rng(5)
    O2b_sp = sum(Og[mu][2] for mu in range(4))
    O3b_sp = sum(Og[mu][3] for mu in range(4))
    O2d_sp = sum(V2[mu] * Og[mu][2] for mu in range(4))
    O3d_sp = sum(V3[mu] * Og[mu][3] for mu in range(4))

    def twisted_block(m):
        n_t = fib(L) // L + 30
        Z = (rng.standard_normal((ch_t.D, n_t))
             + 1j * rng.standard_normal((ch_t.D, n_t)))
        theta = 2 * np.pi * m / fiveL
        acc = np.zeros_like(Z)
        cur = Z
        for n in range(fiveL):
            acc += np.exp(-1j * theta * n) * cur
            if n < fiveL - 1:
                cur = T_t @ cur
        U0, sv, _ = np.linalg.svd(acc, full_matrices=False)
        Q = U0[:, :int(np.sum(sv > 1e-7 * sv[0]))]
        Hb = Q.conj().T @ (H_t @ Q)
        E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
        return Q @ U, E

    rows = {k: [] for k in ("s2b", "s3b", "s2d", "s3d")}
    E2s, E3s = {}, {}
    for k in range(1, L):
        if 2 * k == L:
            continue
        V = momentum_basis(orbits, k, L, ch_u.D)
        if V is None:
            continue
        Vp, _ = wtau_split(V, W)
        Hb = Vp.conj().T @ (H_u @ Vp)
        Eu, Uu = la.eigh(0.5 * (Hb + Hb.conj().T))
        Bu = Vp @ Uu
        lu, hu = win(Eu)
        B2, E2 = twisted_block((5 * k + 2) % fiveL)
        B3, E3 = twisted_block((5 * k + 3) % fiveL)
        E2s[k], E3s[k] = E2, E3
        for tag, B, E, O in (("s2b", B2, E2, O2b_sp), ("s3b", B3, E3, O3b_sp),
                             ("s2d", B2, E2, O2d_sp), ("s3d", B3, E3, O3d_sp)):
            lt, ht = win(E)
            M = (B.conj().T @ (O @ Bu))[lt:ht, lu:hu]
            rows[tag].append(np.mean(np.abs(M) ** 2))
    # mirror pairing: sector-2 block m = 5k+2 <-> sector-3 block 5L - m,
    # i.e. sector-3 momentum label k' = L - 1 - k
    spec_dev = 0.0
    for k in E2s:
        kp = L - 1 - k
        if kp in E3s and len(E3s[kp]) == len(E2s[k]):
            spec_dev = max(spec_dev, np.max(np.abs(E2s[k] - E3s[kp])))
    gate(f"L={L}: twisted (2),(3) mirror-isospectral (m <-> 5L-m)",
         spec_dev, tol=1e-8)
    s2b, s3b = np.array(rows["s2b"]), np.array(rows["s3b"])
    s2d, s3d = np.array(rows["s2d"]), np.array(rows["s3d"])
    n = len(s2b)

    def jack(a, b):
        r = a.mean() / b.mean()
        jk = np.array([np.delete(a, i).mean() / np.delete(b, i).mean()
                       for i in range(n)])
        return r, np.sqrt((n - 1) * np.var(jk))

    rb, eb = jack(s2b, s3b)
    qw, eq = jack(s2d / abs(u2 @ V2) ** 2, s3d / abs(u3 @ V3) ** 2)
    print(f"  L={L}: windowed bare ratio = {rb:.4f} +- {eb:.4f}  "
          f"[R_kin = {R_KIN:.4f}, 3/2 = 1.5]")
    print(f"  L={L}: windowed q = f2/f3    = {qw:.4f} +- {eq:.4f}  [1 = exact]")
    gate(f"L={L}: windowed bare == R_kin * q (exact identity)",
         abs(rb - R_KIN * qw), tol=1e-8)
    out.update({"r_win": (rb, eb), "q_win": (qw, eq)})
    print(f"  ({time.time()-t0:.0f}s)")
    return out


# ======================================================================
# PART 2 -- copy-resolved tier of the string pencil
# ======================================================================

# seam-basis [(011),(110),(111),(101)] -> string-endpoint TYPES order
# {(011):0,(101):1,(110):2,(111):3}: left triple (frozen, source, target)
# corresponds to seam triple (frozen, target, source):
PERM_SEAM_TO_STRING = [0, 1, 3, 2]     # string[i] = seam[PERM[i]]


def seam_to_string(v):
    return np.asarray(v)[PERM_SEAM_TO_STRING]


def kinematic_grams(L, r):
    """16 orbit-averaged string ops + channel Frobenius Grams."""
    ch = Chain(L)
    states, index = ch.states, ch.index
    W = __import__("fib_chain_L22").build_Wtau(L, states, verbose=False) \
        .astype(complex) if not __import__("os").path.exists(f"Wtau_L{L}.npz") \
        else sp.load_npz(f"Wtau_L{L}.npz").astype(complex)
    T = shift_perm(L, states, index)
    N = ch.D
    s5 = phi + 1 / phi
    Pp = ((W + sp.identity(N) / phi) / s5).toarray()
    Pm = np.eye(N) - Pp
    fam = string_family(L, states, index, 1, r)
    keys = sorted(fam)                       # (tL,tR) lexicographic = 4*tL+tR
    ops = [orbit_avg(fam[k], T, L).toarray() for k in keys]

    Q = {"pm": [], "mp": [], "pp": [], "mm": [], "tot": []}
    trPp = np.trace(Pp).real
    trPm = np.trace(Pm).real
    for O in ops:
        q_pm = Pp @ O @ Pm                      # W- source -> W+ target
        q_mp = Pm @ O @ Pp
        q_pp = Pp @ O @ Pp
        q_pp = q_pp - (np.trace(q_pp) / trPp) * Pp     # strip rigid identity
        q_mm = Pm @ O @ Pm
        q_mm = q_mm - (np.trace(q_mm) / trPm) * Pm
        Q["pm"].append(q_pm)
        Q["mp"].append(q_mp)
        Q["pp"].append(q_pp)
        Q["mm"].append(q_mm)
        Q["tot"].append(O)
    G = {}
    for c, lst in Q.items():
        M = np.array([q.ravel() for q in lst])
        G[c] = M.conj() @ M.T
        G[c] = 0.5 * (G[c] + G[c].conj().T)
    return G, keys


def kernel_of(G, tol=1e-9):
    ev, U = la.eigh(G)
    keep = ev < tol * ev.max()
    return U[:, keep], ev


def support_rank(G, tol=1e-9):
    ev = la.eigvalsh(G)
    return int(np.sum(ev > tol * ev.max()))


def rank1_directions(X3):
    """Find the rank-one-reshape directions within a 3-dim subspace
    (columns of X3, 16-dim vectors reshaped to 4x4)."""
    from scipy.optimize import minimize

    def s2_of(c):
        v = X3 @ (c[:3] + 1j * c[3:])
        sv = np.linalg.svd(v.reshape(4, 4), compute_uv=False)
        return (sv[1] / max(sv[0], 1e-300)) ** 2

    found = []
    rng = np.random.default_rng(0)
    for _ in range(40):
        res = minimize(s2_of, rng.standard_normal(6), method="Nelder-Mead",
                       options={"xatol": 1e-14, "fatol": 1e-16,
                                "maxiter": 4000})
        if res.fun < 1e-18:
            v = X3 @ (res.x[:3] + 1j * res.x[3:])
            v = v / np.linalg.norm(v)
            v = canon(v)
            v = v / np.linalg.norm(v)
            if not any(abs(abs(np.vdot(v, u)) - 1) < 1e-6 for u in found):
                found.append(v)
        if len(found) == 2:
            break
    return found


def factor_product(vec):
    """vec (16,) = p (x) q with reshape(4,4) = p q^T (rank-1)."""
    M = vec.reshape(4, 4)
    U, s, Vh = np.linalg.svd(M)
    return U[:, 0] * np.sqrt(s[0]), Vh[0].conj() * np.sqrt(s[0]), s[1] / s[0]


def intersect(A, B, tol=1e-7):
    """Intersection of two subspaces (columns orthonormalized)."""
    Qa = la.orth(A)
    Qb = la.orth(B)
    U, s, Vh = np.linalg.svd(Qa.conj().T @ Qb)
    keep = s > 1 - tol
    return Qa @ U[:, keep], s


def monomial_fit(target, source):
    """target = diag(lam) source, return lam and s.d. of consistency."""
    lam = target / source
    return lam


def part2(L, r, meas_rtilde):
    print(f"\n--- part 2 kinematics, L = {L}, r = {r} ---")
    t0 = time.time()
    G, keys = kinematic_grams(L, r)
    print(f"  Grams built ({time.time()-t0:.0f}s); "
          f"ranks pm/mp/pp/mm/tot = "
          + "/".join(str(support_rank(G[c])) for c in ("pm", "mp", "pp",
                                                       "mm", "tot")))

    # -- exact operator null (translation-average total derivative)
    K_tot, ev_tot = kernel_of(G["tot"])
    gate(f"L={L},r={r}: exactly one operator null", float(K_tot.shape[1] != 1),
         tol=0.5)
    nhat = K_tot[:, 0]
    nz = np.abs(nhat) > 1e-8
    expo = np.round(2 * np.log(np.abs(nhat[nz]) /
                               np.abs(nhat[nz]).min()) / np.log(phi)) / 2
    print(f"  null support keys {[keys[i] for i in np.where(nz)[0]]}, "
          f"|coeff| = phi^{expo.tolist()}")

    # -- chiral squares: rank-1 directions of ker F_pm (mod null)
    K_pm, _ = kernel_of(G["pm"])
    gate(f"L={L},r={r}: dim ker F_pm = 3", float(K_pm.shape[1] != 3), tol=0.5)
    chis = rank1_directions(K_pm)
    gate(f"L={L},r={r}: two rank-1 (chiral-square) directions found",
         float(len(chis) != 2), tol=0.5)
    facs = [factor_product(c) for c in chis]
    for i, (p, q, s2) in enumerate(facs):
        gate(f"L={L},r={r}: chi_{i} is a product state", s2, tol=1e-8)

    p2, q2 = facs[0][0], facs[0][1]      # provisional labels; the plane
    p3, q3 = facs[1][0], facs[1][1]      # extraction is symmetric in them

    # -- (t,tb) planes from fusion-selection kernel intersections
    def side_plane(f2, f3, side):
        subs = []
        for f in (f2, f3):
            E = (np.kron(np.eye(4), f.reshape(4, 1)) if side == "L"
                 else np.kron(f.reshape(4, 1), np.eye(4)))
            Gr = E.conj().T @ G["pp"] @ E
            ker, _ = kernel_of(Gr, tol=1e-8)
            subs.append(ker)
        S, svals = intersect(subs[0], subs[1])
        return S, subs, svals

    Q_R, subsR, svR = side_plane(p2, p3, "R")
    P_L, subsL, svL = side_plane(q2, q3, "L")
    gate(f"L={L},r={r}: dim Q_R = 2", float(Q_R.shape[1] != 2), tol=0.5)
    gate(f"L={L},r={r}: dim P_L = 2", float(P_L.shape[1] != 2), tol=0.5)

    # -- monomial seam -> string intertwiner: brute-force (perm, diag)
    # consistent on BOTH chiral junctions, then discriminate by the
    # (t,tb)-plane match (the plane is the invariant statement).
    import itertools

    def transfer_solutions(f0, f1):
        sols = []
        for perm in itertools.permutations(range(4)):
            for cj in (False, True):
                c2 = np.conj(V2) if cj else V2
                c3 = np.conj(V3) if cj else V3
                for a, b in ((0, 1), (1, 0)):
                    fa, fb = (f0, f1) if a == 0 else (f1, f0)
                    l2 = fa / np.array(c2)[list(perm)]
                    l3 = fb / np.array(c3)[list(perm)]
                    rat = l2 / l3
                    rat = rat / rat[np.abs(rat).argmax()]
                    if np.abs(rat - 1).max() < 1e-8:
                        sols.append((perm, cj, a,
                                     l2 / l2[np.abs(l2).argmax()]))
        return sols

    def best_plane_transfer(sols, plane):
        best = None
        for perm, cj, a, lam in sols:
            for cjf in (False, True):
                wa = np.conj(WA) if cjf else WA
                wb = np.conj(WB) if cjf else WB
                WT = np.column_stack([lam * np.array(wa)[list(perm)],
                                      lam * np.array(wb)[list(perm)]])
                _, sv = intersect(plane, WT, tol=1e-2)
                dev = (np.abs(1 - sv[:2]).max() if len(sv) >= 2 else 1.0)
                if best is None or dev < best[0]:
                    best = (dev, perm, cj, a, lam, cjf)
        return best

    solsL = transfer_solutions(facs[0][0], facs[1][0])
    solsR = transfer_solutions(facs[0][1], facs[1][1])
    lamL = permL = lamR = permR = cjfL = cjfR = None
    if solsL:
        devL, permL, cjL, aL, lamL, cjfL = best_plane_transfer(solsL, P_L)
        gate(f"L={L},r={r}: P_L = monomial-transferred w-plane "
             f"(perm {permL}, conj-vs={cjL}, conj-frame={cjfL})",
             devL, tol=1e-6)
        print(f"    Lambda_L: |.| = phi^"
              f"{np.round(np.log(np.abs(lamL))/np.log(phi), 3).tolist()}, "
              f"phases(deg) {np.round(np.angle(lamL, deg=True), 1).tolist()}")
        chi2_idx = aL          # which rank-1 direction is the (tau,1)^2 square
    else:
        print("  [WARN] no monomial left transfer")
        chi2_idx = 0
    if solsR:
        devR, permR, cjR, aR, lamR, cjfR = best_plane_transfer(solsR, Q_R)
        gate(f"L={L},r={r}: Q_R = monomial-transferred w-plane "
             f"(perm {permR}, conj-vs={cjR}, conj-frame={cjfR})",
             devR, tol=1e-6)
        print(f"    Lambda_R: |.| = phi^"
              f"{np.round(np.log(np.abs(lamR))/np.log(phi), 3).tolist()}, "
              f"phases(deg) {np.round(np.angle(lamR, deg=True), 1).tolist()}")
    print(f"  chiral-square labels: chi_{chi2_idx} = (t,1)^2, "
          f"chi_{1-chi2_idx} = (1,tb)^2")

    # -- D4 = P_L (x) Q_R; null must lie inside
    D4 = np.column_stack([np.kron(P_L[:, i], Q_R[:, j])
                          for i in range(2) for j in range(2)])
    D4o = la.orth(D4)
    gate(f"L={L},r={r}: null vector lies in D4 = P_L (x) Q_R",
         np.linalg.norm(nhat - D4o @ (D4o.conj().T @ nhat)), tol=1e-7)

    # -- copy-resolved pencil on D4/null
    A_tt = D4o.conj().T @ G["pm"] @ D4o
    A_11 = D4o.conj().T @ G["pp"] @ D4o
    gate(f"L={L},r={r}: rank F_pm|D4 = 3",
         float(support_rank(A_tt) != 3), tol=0.5)
    gate(f"L={L},r={r}: rank F_pp|D4 = 3",
         float(support_rank(A_11) != 3), tol=0.5)
    gate(f"L={L},r={r}: shared null of both restricted Grams",
         np.linalg.norm(A_tt @ (D4o.conj().T @ nhat))
         + np.linalg.norm(A_11 @ (D4o.conj().T @ nhat)), tol=1e-7)
    # quotient by the null
    nq = D4o.conj().T @ nhat
    nq = nq / np.linalg.norm(nq)
    Bq = la.null_space(nq[None, :].conj())
    Att = Bq.conj().T @ A_tt @ Bq
    A11 = Bq.conj().T @ A_11 @ Bq
    beta = np.sort(la.eigvalsh(A11, Att))
    print(f"  beta (gen-eigs of (F_pp, F_pm) on D4/null) = "
          + ", ".join(f"{b:.6f}" for b in beta))
    br = beta / beta[1]
    print(f"  beta ratios to middle: {np.round(br, 4).tolist()}   "
          f"[measured rtilde ratios: "
          f"{np.round(meas_rtilde/meas_rtilde[1], 4).tolist()}]")
    rho = meas_rtilde.mean() / beta.mean()
    lam_pred = 1 / (1 + rho * beta)
    print(f"  one-scale fit rho = {rho:.4f}: predicted triplet "
          f"lam = {np.round(np.sort(lam_pred)[::-1], 4).tolist()}")
    print(f"  measured triplet (L=18 mean): "
          f"{np.round(np.sort(1/(1+meas_rtilde))[::-1], 4).tolist()}")

    # -- full-pencil model check: (F_pm, F_pm + rho * F_pp) over support
    Gm = G["pm"] + rho * G["pp"]
    evB, UB = la.eigh(Gm)
    keep = evB > 1e-9 * evB.max()
    Ub = UB[:, keep] / np.sqrt(evB[keep])
    lam_all = np.sort(la.eigvalsh(
        0.5 * ((Ub.conj().T @ G["pm"] @ Ub)
               + (Ub.conj().T @ G["pm"] @ Ub).conj().T)))[::-1]
    print(f"  full 16-dim kinematic pencil (rho fixed above): "
          + ", ".join(f"{x:.3f}" for x in lam_all))

    # -- copy-frame decomposition of the triplet eigenvectors
    ev_g, U_g = la.eigh(A11, Att)
    order = np.argsort(ev_g)
    labels = ["aa", "ab", "ba", "bb"]
    if lamL is not None and lamR is not None:
        wL = [np.conj(w) if cjfL else w for w in (WA, WB)]
        wR = [np.conj(w) if cjfR else w for w in (WA, WB)]
        pa, pb = (lamL * np.array(w)[list(permL)] for w in wL)
        qa, qb = (lamR * np.array(w)[list(permR)] for w in wR)
        frame = np.column_stack([np.kron(p, q)
                                 for p in (pa, pb) for q in (qa, qb)])
        lift = D4o @ Bq
        for i in order:
            v16 = lift @ U_g[:, i]
            cf, *_ = np.linalg.lstsq(frame, v16, rcond=None)
            cf = cf / np.abs(cf).max()
            print(f"    beta = {ev_g[i]:.4f}: copy content "
                  + ", ".join(f"{labels[j]}:{np.abs(cf[j]):.3f}"
                              f"@{np.angle(cf[j], deg=True):+.0f}d"
                              for j in range(4)))
        cf, *_ = np.linalg.lstsq(frame, nhat, rcond=None)
        cf = cf / np.abs(cf).max()
        print("    null:          copy content "
              + ", ".join(f"{labels[j]}:{np.abs(cf[j]):.3f}"
                          f"@{np.angle(cf[j], deg=True):+.0f}d"
                          for j in range(4)))

    print(f"  ({time.time()-t0:.0f}s)")
    return {"beta": beta, "rho": rho, "lam_pred": np.sort(lam_pred)[::-1],
            "G": G, "keys": keys, "D4o": D4o, "nhat": nhat}


def part2_windowed(L, r, rho, beta_kin):
    """Small-L ETH-windowed pencil (same protocol as eth_string_multiplets)
    to bridge kinematic prediction and the L=16/18 measured triplet."""
    print(f"\n--- part 2 ETH-windowed pencil, L = {L}, r = {r} ---")
    t0 = time.time()
    ch, states, index, T, blocks = build_blocks(L)
    fam = string_family(L, states, index, 1, r)
    ops = {key: orbit_avg(S, T, L).astype(complex) for key, S in fam.items()}
    G, keys = gram_matrices(L, blocks, ops)
    from eth_string_multiplets import gen_eigs
    lam_pm, nkeep = gen_eigs(G["pm"], G["mm"])
    print(f"  windowed pencil (support {nkeep}): "
          + ", ".join(f"{x:.3f}" for x in lam_pm))
    print(f"  ({time.time()-t0:.0f}s)")
    return lam_pm


# ======================================================================

def main(which="all"):
    t00 = time.time()
    res1 = {}
    if which in ("all", "part1"):
        part1_closed_forms()
        for L, dw in ((8, False), (10, True), (12, True), (14, True),
                      (16, True)):
            res1[L] = part1_lattice(L, do_windowed=dw)
        print("\n=== part 1 summary ===")
        print(f"  R_kin = (phi^5/2+2phi)/(phi^5/2+1) = {R_KIN:.6f}")
        for L in res1:
            r = res1[L]
            line = (f"  L={L}: qF = {r['qF']:.4f}, "
                    f"bare Frobenius = {r['bareF']:.4f}")
            if "r_win" in r:
                line += (f", windowed bare = {r['r_win'][0]:.4f}"
                         f"({r['r_win'][1]:.4f})"
                         f", windowed q = {r['q_win'][0]:.4f}"
                         f"({r['q_win'][1]:.4f})")
            print(line)
        print("  ratio = R_kin * q is operator-exact, so the production "
              "L=18/20 measurements")
        print("  (eth_step3) directly measure q = f2/f3:")
        for Lb, rb, eb in ((18, 1.525, 0.018), (20, 1.512, 0.011)):
            print(f"    L={Lb}: q = {rb/R_KIN:.4f} +- {eb/R_KIN:.4f}")
        print("  -> f2 = f3 at the sub-percent level; the bare ratio is "
              "R_kin, not 3/2.")

    if which in ("all", "part2"):
        # measured triplet, L=18 rows of eth_string_multiplets.npz
        d = np.load("eth_string_multiplets.npz")
        tiers = []
        for k in sorted(d.files):
            if "L18" in k and "lam_pm" in k:
                tiers.append(d[k][10:13])
        meas = np.array(tiers)
        print(f"\nmeasured L=18 triplets: {np.round(meas, 4).tolist()}")
        meas_rtilde = np.sort((1 / meas - 1).mean(0))
        res2 = {}
        for (L, r) in ((12, 3), (12, 4), (14, 4), (14, 5), (14, 6)):
            res2[(L, r)] = part2(L, r, meas_rtilde)
        print("\n=== part 2 stability of beta across (L, r) ===")
        for k, v in res2.items():
            b = v["beta"]
            print(f"  L={k[0]}, r={k[1]}: beta = {np.round(b, 4).tolist()}, "
                  f"beta/beta_mid = {np.round(b/b[1], 4).tolist()}")
        print(f"  measured rtilde/mid = "
              f"{np.round(meas_rtilde/meas_rtilde[1], 4).tolist()}, "
              f"lam = {np.round(np.sort(1/(1+meas_rtilde))[::-1], 4).tolist()}")
        print(f"  [note] kinematic beta -> phi * (1,1,1) as r grows "
              f"(phi = {phi:.4f}): the planar/Frobenius")
        print("  proxy becomes copy-blind at the measured r; the r-stable "
              "measured splitting is")
        print("  therefore a copy-dependent DYNAMICAL weight, not fusion "
              "kinematics (see notes).")
        # windowed bridge at the largest cheap size
        part2_windowed(14, 4, None, None)
        part2_windowed(14, 5, None, None)

    print(f"\ntotal {time.time()-t00:.0f}s")
    print("ALL PASS" if not FAILS else "FAILURES: " + str(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "all"))
