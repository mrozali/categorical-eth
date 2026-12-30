"""
Move-by-move F/R evaluation of the monodromy closure matrix C
(the closure matrix of the note, supplementary/note/categorical_eth_note.tex, app:cmatrix).

THE DERIVATION IN ONE PARAGRAPH.  T_tw^L = g_0^+ g_1^+ ... g_{L-1}^+
tau_cyc^{-1} exactly; each braid step is the seam-dressed W = k family
step of the derivation, and its coefficient action
is ONE local Kauffman-resolved braid amplitude

    Gp[u, v; b, c] = conj(A) delta_{uv} + A e[u, v; b, c] ,
    e[.,.;0,0] = phi delta_{u1} delta_{v1},  e[.,.;1,1] = phi w_u w_v,
    e = 0 for b != c;   w = F^{ttt}_t[:, vac] column = (1/phi, phi^-1/2),
    A = e^{3 i pi/5} = conj(Rt) = Rt^{-1}  (Kauffman A, R-phase).

Composing the L steps telescopes the partial word to the rank-one form
    (word D_mu)[a; x] = delta[a_L = y_mu] prod_{j=0}^{L-1}
                        Gp[a_j, x_j; x_{j-1}, a_{j+1}]
(x_{-1} := a_L = y_mu at the seam step j = 0).  Because the identity (*)
gives C = diag(G)^{-1} K with the DIAGONAL Gram G[nu] = Tr[Pi_nu P_+]
and K[nu, mu] = Tr[D_nu^+ T_tw^L D_mu P_+], and because
P_+ = (W_tau + 1/phi)/(phi + 1/phi) with W_tau a product of local
F-tensors, every C entry is a RING TRACE of the 3x3 one-site composite
move on pair states (x_j, x'_j) in {(0,1), (1,0), (1,1)}:

    B[(x,q) -> (y,r)] = Gp[q, y; x, r] * WLoc[(x,q) -> (y,r)] ,

    B = [ 0            R1/phi        Rt/sqrt(phi)  ]      R1 = e^{4pi i/5}
        [ R1^*/phi     0             Rt^*/sqrt(phi)]      Rt = e^{-3pi i/5}
        [ Rt^*/sqrt(phi)  Rt/sqrt(phi)  1/phi^2    ]

with ONE seam insertion (the single crossing of the dragged endpoint
past its own tail + the F-tensor of the vacuum line at the seam):
S_numu has a SINGLE nonzero entry E_numu = Gp[y_nu, x0_mu; y_mu, x0_nu]
* WLoc[(xl_mu, y_mu) -> (x0_mu, x0_nu)] at position
(s_{L-1} = (xl_mu, y_mu), s_0 = (x0_mu, x0_nu)), nonzero only when
xl_nu = y_mu (C's exact sparsity pattern).  TELESCOPING: spec(B) =
{phi, -1/phi, -1/phi} (no Jordan block) -- EXACTLY the spectrum of the
Fibonacci counting transfer matrix Adj = [[0,1],[1,1]] that builds G.
Matching the seam-projected coefficients eigenvalue by eigenvalue gives
the L-INDEPENDENT closed form (rank-one phi-projector P_phi of B):

    C[nu, mu] = sqrt(5) phi^2 * E_numu * P_phi[s_0(nu,mu), s_{L-1}(nu,mu)]
                / (v_{x0_nu} v_{xl_nu}) ,        v = (1, phi),

plus the independent (-1/phi)-sector identity (the second half of
L-independence, where the diagonal P_+ piece and the all-ones W_tau
diagonal contribute).  Every ingredient is an F/R monomial: this is the
move-by-move evaluation of C.

GATES (all L = 8, 10 lattice-verified; group 4/5 are Hilbert-space-free):
  0. context: word identity, C_lattice = C_AN, Gram diagonal
  1. per-step: partial-word coefficients from the LOCAL Gp recursion
     reproduce the lattice operator at every step k = 1..L (the R3
     growth-law families, now with derived amplitudes, not fits)
  2. brute-force contraction formula for K, G -> C == C_AN
  3. 3x3/2x2 transfer-matrix evaluation -> C == C_AN at 1e-14
  4. telescoping: charpoly(B) = (t - phi)(t + 1/phi)^2, no Jordan block,
     per-eigenvalue seam matching (phi-sector closed form above and the
     -1/phi-sector identity), C(L) constant for L = 3..40
  5. sympy exact phi-arithmetic: charpoly and the closed-form C entries
     verified symbolically (exact, no floats)

Run from fib_chain/:
  python eth_cmatrix_verify.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import WORK_DIR, workdir  # noqa: E402

import numpy as np
import scipy.sparse as sp
import os
import sys
import time

workdir()    # scratch files (Wtau caches) go to WORK_DIR

from fib_syk_lib import Chain, phi, A_KAUFF, Fttt
from fib_chain_L22 import build_Wtau
from twisted_sparse_stats import tau_cyc_sparse
from eth_boundary_ops import insertion_family, TYPES
from eth_junction_derivation import C_AN, extract_C

FAILS = []
A = A_KAUFF                       # e^{3 i pi/5}
AB = np.conj(A_KAUFF)             # e^{-3 i pi/5} = Rt
R1 = np.exp(4j * np.pi / 5)
RT = np.exp(-3j * np.pi / 5)
WCOL = Fttt[:, 0]                 # (1/phi, 1/sqrt(phi)) = F^{ttt}_t[:, vac]
SQP = np.sqrt(phi)


def gate(name, val, tol=1e-12):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------- local F/R data

def Gp(u, v, b, c):
    """<u| g^+ |v> on a link with neighbours (b, c): one braid step.
    g^+ = conj(A) 1 + A e  (Kauffman resolution; e = TL projector)."""
    val = AB if u == v else 0.0
    if b == c:
        if b == 0:
            if u == 1 and v == 1:
                val += A * phi
        else:
            val += A * phi * WCOL[u] * WCOL[v]
    return val


def WLoc(xm, qm, xi, qi):
    """Local W_tau tensor: <x|W|x'> = prod_i WLoc(x_{i-1}, x'_{i-1},
    x_i, x'_i)  (F-tensor of the wrapped vacuum tau line)."""
    if qi == 0 and xi == 0:
        return 0.0
    if qm == 1 and xi == 1:
        return Fttt[qi, xm]
    return 1.0


def adm(a, b):
    return not (a == 0 and b == 0)


# ---------------------------------------------- transfer-matrix objects

PAIR = [(0, 1), (1, 0), (1, 1)]          # (x_j, x'_j); (0,0) excluded


def Bmat():
    B = np.zeros((3, 3), complex)
    for i, (x, q) in enumerate(PAIR):
        for j, (y, r) in enumerate(PAIR):
            if adm(x, y) and adm(q, r):
                B[i, j] = Gp(q, y, x, r) * WLoc(x, q, y, r)
    return B


def seamW(nu, mu):
    """Seam matrix [s_{L-1} -> s_0] for the W-part of K.  At most one
    nonzero entry (C's sparsity = the seam selection rule xl_nu = y_mu)."""
    xln, yn, x0n = TYPES[nu]
    xlm, ym, x0m = TYPES[mu]
    S = np.zeros((3, 3), complex)
    if xln != ym:
        return S
    sl, s0 = (xlm, xln), (x0m, x0n)
    if sl not in PAIR or s0 not in PAIR:
        return S
    if not (adm(xlm, x0m) and adm(xln, x0n)):
        return S
    S[PAIR.index(sl), PAIR.index(s0)] = (Gp(yn, x0m, ym, x0n)
                                         * WLoc(xlm, xln, x0m, x0n))
    return S


def B1mat():
    B1 = np.zeros((2, 2), complex)
    for x in (0, 1):
        for y in (0, 1):
            if adm(x, y):
                B1[x, y] = Gp(x, y, x, y)
    return B1


def seam1(nu, mu):
    """Seam for the identity part of P_+ (x' = x)."""
    xln, yn, x0n = TYPES[nu]
    xlm, ym, x0m = TYPES[mu]
    S = np.zeros((2, 2), complex)
    if (xln, x0n) != (xlm, x0m) or xlm != ym:
        return S
    if adm(xlm, x0m):
        S[xlm, x0m] = Gp(yn, x0m, ym, x0m)
    return S


ADJ = np.array([[0.0, 1.0], [1.0, 1.0]])     # Fibonacci counting transfer


def K_transfer(L):
    B, B1 = Bmat(), B1mat()
    BL = np.linalg.matrix_power(B, L - 1)
    B1L = np.linalg.matrix_power(B1, L - 1)
    K = np.zeros((4, 4), complex)
    for nu in range(4):
        for mu in range(4):
            kw = np.trace(BL @ seamW(nu, mu))
            k1 = np.trace(B1L @ seam1(nu, mu))
            K[nu, mu] = (kw + k1 / phi) / (phi + 1 / phi)
    return K


def G_transfer(L):
    AL = np.linalg.matrix_power(ADJ, L - 1)
    G = np.zeros(4)
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        n_nu = AL[x0n, xln] if adm(xln, x0n) else 0.0   # ring count, ends fixed
        gw = (-1 / phi) ** L if (xln, x0n) == (1, 1) else 0.0
        G[nu] = (gw + n_nu / phi) / (phi + 1 / phi)
    return G


# --------------------------------------------- brute-force contraction

def K_direct(L, ch_u, Pp):
    cfg = ch_u.cfg
    K = np.zeros((4, 4), complex)
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        idx_xp = [i for i in range(ch_u.D)
                  if cfg[i, L - 1] == xln and cfg[i, 0] == x0n]
        for mu in range(4):
            xlm, ym, x0m = TYPES[mu]
            if xln != ym:                       # a_L = y_mu forces this
                continue
            idx_x = [i for i in range(ch_u.D)
                     if cfg[i, L - 1] == xlm and cfg[i, 0] == x0m]
            acc = 0.0
            for i in idx_x:
                x = cfg[i]
                for ip in idx_xp:
                    q = cfg[ip]
                    w = Gp(yn, x[0], ym, q[0])
                    for j in range(1, L):
                        if w == 0:
                            break
                        w *= Gp(q[j - 1], x[j], x[j - 1], q[j])
                    if w != 0:
                        acc += w * Pp[i, ip]
            K[nu, mu] = acc
    return K


def G_direct(L, ch_u, Pp):
    cfg = ch_u.cfg
    G = np.zeros(4)
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        G[nu] = sum(Pp[i, i].real for i in range(ch_u.D)
                    if cfg[i, L - 1] == xln and cfg[i, 0] == x0n)
    return G


# ------------------------------------------------- per-step recursion

def perstep(L, ch_u, ch_t):
    """Partial word g_{L-k}^+ ... g_{L-1}^+ tau^-1 D_mu, k = 1..L, from
    the LOCAL Gp recursion on seam-dressed W = k keys; gate vs lattice."""
    tau = tau_cyc_sparse(ch_t)
    fam0 = insertion_family(L, ch_u, ch_t)
    X = {mu: (tau.T @ fam0[mu]).toarray().astype(complex)
         for mu in range(4)}
    coef = {mu: {(TYPES[mu][0], (), (TYPES[mu][1],), TYPES[mu][2]): 1.0 + 0j}
            for mu in range(4)}
    worst = 0.0
    nkey_last = 0
    for k in range(1, L + 1):
        J = L - k
        gH = ch_t.g(J).getH().tocsr()
        for mu in range(4):
            X[mu] = gH @ X[mu]
            new = {}
            for (xl, xs, av, x0), cv in coef[mu].items():
                v, c = xl, av[0]
                bs = (0, 1) if k < L else (av[-1],)
                for b in bs:
                    if k < L and not adm(b, v):
                        continue
                    for u in (0, 1):
                        amp = Gp(u, v, b, c)
                        if amp == 0 or not adm(u, c):
                            continue
                        xs_n = (v,) + xs
                        key = ((b if k < L else xs_n[-1]),
                               xs_n, (u,) + av, x0)
                        new[key] = new.get(key, 0.0) + amp * cv
            coef[mu] = new
        # reconstruct the operator from the keyed coefficients
        jj = L - k
        for mu in range(4):
            groups = {}
            for (xl, xs, av, x0), cv in coef[mu].items():
                groups.setdefault((xl, xs, x0), []).append((av, cv))
            Xp = np.zeros_like(X[mu])
            for ci, s in enumerate(ch_u.states):
                s = int(s)
                xl = (s >> ((jj - 1) % L)) & 1
                xs = tuple((s >> ((jj + r) % L)) & 1 for r in range(k))
                x0 = s & 1
                for av, cv in groups.get((xl, xs, x0), ()):
                    aint = 0
                    for r, ab in enumerate(av):
                        aint |= ab << r
                    low = s & ((1 << jj) - 1)
                    high = s >> (jj + k)
                    t = low | (aint << jj) | (high << (jj + k + 1))
                    ri = ch_t.index.get(t)
                    if ri is not None:
                        Xp[ri, ci] += cv
            sc = max(np.abs(X[mu]).max(), 1e-300)
            worst = max(worst, np.abs(Xp - X[mu]).max() / sc)
        nkey_last = sum(len(coef[mu]) for mu in range(4))
    return worst, nkey_last


# ================================================================ main

def lattice_group(L):
    print(f"\n=== L = {L}: lattice reference + gates 0-3 ===")
    t0 = time.time()
    C_lat, resid, (ch_u, ch_t, T_t, Pp, fam) = extract_C(L)
    gate(f"0a: (*) closes on the family (L={L})", resid, tol=1e-12)
    gate(f"0b: C_lattice == C_AN (L={L})", np.abs(C_lat - C_AN).max(),
         tol=5e-13)
    DmP = [fam[mu].toarray() @ Pp for mu in range(4)]
    Glat = np.array([[np.vdot(DmP[a], DmP[b]) for b in range(4)]
                     for a in range(4)])
    TL = np.linalg.matrix_power(T_t.toarray(), L)
    Klat = np.array([[np.vdot(DmP[a], TL @ DmP[b]) for b in range(4)]
                     for a in range(4)])
    off = np.abs(Glat - np.diag(np.diag(Glat))).max() / np.abs(Glat).max()
    gate(f"0c: Gram G is diagonal (L={L})", off, tol=1e-13)
    gd = np.diag(Glat).real

    # local W_tau tensor orientation
    W = build_Wtau(L, ch_u.states, verbose=False).toarray()
    cfg = ch_u.cfg
    dev = 0.0
    for i in range(ch_u.D):
        for ip in range(ch_u.D):
            w = 1.0
            for j in range(L):
                w *= WLoc(cfg[i, j - 1], cfg[ip, j - 1],
                          cfg[i, j], cfg[ip, j])
                if w == 0:
                    break
            dev = max(dev, abs(w - W[i, ip]))
    gate(f"0d: W_tau == product of local F-tensors WLoc (L={L})", dev,
         tol=1e-12)

    print("  --- gate 1: per-step local-Gp recursion (seam-dressed keys)")
    w1, nk = perstep(L, ch_u, ch_t)
    gate(f"1: ALL steps k=1..{L}: lattice partial word == Gp-recursion "
         f"(final key count {nk})", w1, tol=1e-13)

    print("  --- gate 2: brute-force contraction formula")
    Kd = K_direct(L, ch_u, Pp)
    Gd = G_direct(L, ch_u, Pp)
    gate(f"2a: K_direct == K_lattice (L={L})",
         np.abs(Kd - Klat).max() / np.abs(Klat).max(), tol=1e-12)
    gate(f"2b: G_direct == diag Gram (L={L})",
         np.abs(Gd - gd).max() / gd.max(), tol=1e-12)
    gate(f"2c: C_direct = K/G == C_AN (L={L})",
         np.abs(Kd / Gd[:, None] - C_AN).max(), tol=1e-12)

    print("  --- gate 3: 3x3 transfer-matrix evaluation")
    Ktm, Gtm = K_transfer(L), G_transfer(L)
    gate(f"3a: K_transfer == K_lattice (L={L})",
         np.abs(Ktm - Klat).max() / np.abs(Klat).max(), tol=1e-12)
    gate(f"3b: G_transfer == diag Gram (L={L})",
         np.abs(Gtm - gd).max() / gd.max(), tol=1e-12)
    gate(f"3c: C_transfer == C_AN (L={L}) [1e-14 target]",
         np.abs(Ktm / Gtm[:, None] - C_AN).max(), tol=1e-14)
    print(f"  ({time.time()-t0:.0f}s)")


def telescoping():
    print("\n=== gate 4: telescoping (Hilbert-space-free, all L) ===")
    B, B1 = Bmat(), B1mat()

    # recognized closed form of the composite move
    B_cf = np.array([
        [0,             R1 / phi,        RT / SQP],
        [np.conj(R1) / phi, 0,           np.conj(RT) / SQP],
        [np.conj(RT) / SQP, RT / SQP,    1 / phi ** 2]])
    gate("4a: B == closed F/R form [[0, R1/phi, Rt/sqp], ...]",
         np.abs(B - B_cf).max(), tol=1e-15)
    gate("4b: B1 == diag(0, .., -1/phi) (identity-P+ walk = all-ones only)",
         np.abs(B1 - np.diag([0, -1 / phi])).max(), tol=1e-15)

    cp = np.poly(B)      # t^3 + c2 t^2 + c1 t + c0
    tgt = np.poly([phi, -1 / phi, -1 / phi])
    gate("4c: charpoly(B) = (t - phi)(t + 1/phi)^2  [= charpoly(Adj) "
         "x extra -1/phi]", np.abs(cp - tgt).max(), tol=1e-14)
    Pphi = (B + np.eye(3) / phi) @ (B + np.eye(3) / phi) / (phi + 1 / phi) ** 2
    gate("4d: P_phi rank-1 idempotent, B P_phi = phi P_phi",
         max(np.abs(Pphi @ Pphi - Pphi).max(),
             np.abs(B @ Pphi - phi * Pphi).max()), tol=1e-14)
    gate("4e: no Jordan block at -1/phi: (B + 1/phi)(1 - P_phi) = 0",
         np.abs((B + np.eye(3) / phi) @ (np.eye(3) - Pphi)).max(),
         tol=1e-14)
    ev, Uv = np.linalg.eig(B)
    iphi = int(np.argmin(np.abs(ev - phi)))
    r = Uv[:, iphi]
    r = r / r[2]
    print(f"  phi-eigvec of B (norm to pair (1,1)): {np.round(r, 6)}"
          f"  [recognize: (Rt/sqrt(phi), conj(Rt)/sqrt(phi), 1)]")
    gate("4f: phi-eigvec = (Rt, conj(Rt), sqrt(phi))/sqrt(phi)",
         np.abs(r - np.array([RT / SQP, np.conj(RT) / SQP, 1])).max(),
         tol=1e-13)

    # per-eigenvalue seam matching  ==  L-independence, every L
    v = np.array([1.0, phi])                 # phi-eigvec of Adj
    PAphi = np.outer(v, v) / (np.sqrt(5) * phi)
    PAm = np.eye(2) - PAphi
    Pm = np.eye(3) - Pphi
    dev_p, dev_m = 0.0, 0.0
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        nphi = PAphi[x0n, xln]               # phi^{L-1} coeff of ring count
        nm_ = PAm[x0n, xln]
        for mu in range(4):
            kphi = np.trace(Pphi @ seamW(nu, mu))
            dev_p = max(dev_p, abs(kphi - C_AN[nu, mu] * nphi / phi))
            km = (np.trace(Pm @ seamW(nu, mu)) * (-phi)
                  + np.trace(np.diag([0., 1.]) @ seam1(nu, mu))
                  * (-phi) / phi)
            # (-1/phi)^{L-1} coefficients: K-side km' vs G-side gm'
            km2 = (np.trace(Pm @ seamW(nu, mu))
                   + np.trace(np.diag([0., 1.]) @ seam1(nu, mu)) / phi)
            gm2 = ((-1 / phi) * (1.0 if (xln, x0n) == (1, 1) else 0.0)
                   + nm_ / phi)
            dev_m = max(dev_m, abs(km2 - C_AN[nu, mu] * gm2))
    gate("4g: phi-sector seam matching  tr(P_phi S_numu) == "
         "C[nu,mu] n_phi[nu]/phi  (all 16)", dev_p, tol=1e-14)
    gate("4h: (-1/phi)-sector seam matching (incl. identity-P+ and "
         "all-ones W parts, all 16)", dev_m, tol=1e-14)

    # the closed form, entry by entry
    Ccf = np.zeros((4, 4), complex)
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        for mu in range(4):
            xlm, ym, x0m = TYPES[mu]
            S = seamW(nu, mu)
            if not S.any():
                continue
            sl, s0 = (xlm, xln), (x0m, x0n)
            E = S[PAIR.index(sl), PAIR.index(s0)]
            Ccf[nu, mu] = (np.sqrt(5) * phi ** 2 * E
                           * Pphi[PAIR.index(s0), PAIR.index(sl)]
                           / (v[x0n] * v[xln]))
    gate("4i: closed form C = sqrt5 phi^2 E_numu P_phi[s0, sl] / "
         "(v_x0 v_xl) == C_AN", np.abs(Ccf - C_AN).max(), tol=1e-13)

    dev = 0.0
    for L in range(3, 41):
        Ct = K_transfer(L) / G_transfer(L)[:, None]
        dev = max(dev, np.abs(Ct - C_AN).max())
    gate("4j: C(L) from transfer alone constant == C_AN, L = 3..40", dev,
         tol=1e-12)


def sympy_exact():
    print("\n=== gate 5: exact phi-arithmetic (sympy, no floats) ===")
    t0 = time.time()
    import sympy as s
    w = s.exp(s.I * s.pi / 5)
    PHI = (1 + s.sqrt(5)) / 2
    SP = s.sqrt(PHI)
    R1s, RTs = w ** 4, w ** -3
    As = w ** 3                                   # Kauffman A
    Fs = s.Matrix([[1 / PHI, 1 / SP], [1 / SP, -1 / PHI]])
    wc = [1 / PHI, 1 / SP]

    def Gps(u, v, b, c):
        val = As ** -1 if u == v else s.S(0)   # |A| = 1: conj(A) = 1/A
        if b == c:
            if b == 0:
                if u == 1 and v == 1:
                    val += As * PHI
            else:
                val += As * PHI * wc[u] * wc[v]
        return val

    def WLs(xm, qm, xi, qi):
        if qi == 0 and xi == 0:
            return s.S(0)
        if qm == 1 and xi == 1:
            return Fs[qi, xm]
        return s.S(1)

    Bs = s.zeros(3, 3)
    for i, (x, q) in enumerate(PAIR):
        for j, (y, r) in enumerate(PAIR):
            if adm(x, y) and adm(q, r):
                Bs[i, j] = s.simplify(Gps(q, y, x, r) * WLs(x, q, y, r))
    lam = s.symbols("lam")
    diff = s.Poly(s.expand(Bs.charpoly(lam).as_expr()
                           - (lam - PHI) * (lam + 1 / PHI) ** 2), lam)
    ncoef = sum(0 if s.simplify(s.expand_complex(cc)) == 0 else 1
                for cc in diff.all_coeffs())
    gate("5a: EXACT charpoly(B) = (t - phi)(t + 1/phi)^2",
         float(ncoef), tol=0.5)

    Pp_s = (Bs + s.eye(3) / PHI) * (Bs + s.eye(3) / PHI) / (PHI + 1 / PHI) ** 2
    vs = [s.S(1), PHI]
    C_ANs = s.zeros(4, 4)
    OMs = w
    C_ANs[0, 3] = SP * R1s
    C_ANs[1, 0] = (1 / PHI) / RTs
    C_ANs[1, 2] = 1
    C_ANs[2, 0] = (1 / PHI) ** 2 * R1s ** 2
    C_ANs[2, 1] = 1 / PHI
    C_ANs[2, 2] = (1 / PHI) ** 2
    C_ANs[3, 0] = (1 / PHI) * (1 / SP) / R1s
    C_ANs[3, 1] = (1 / PHI) * (1 / SP) / RTs
    C_ANs[3, 2] = (1 / PHI) * (1 / SP) * R1s ** 2
    dev = s.S(0)
    nchk = 0
    for nu in range(4):
        xln, yn, x0n = TYPES[nu]
        for mu in range(4):
            xlm, ym, x0m = TYPES[mu]
            if xln != ym:
                if C_ANs[nu, mu] != 0:
                    dev += 1
                continue
            sl, s0 = (xlm, xln), (x0m, x0n)
            if sl not in PAIR or s0 not in PAIR or \
               not (adm(xlm, x0m) and adm(xln, x0n)):
                if C_ANs[nu, mu] != 0:
                    dev += 1
                continue
            E = Gps(yn, x0m, ym, x0n) * WLs(xlm, xln, x0m, x0n)
            val = (s.sqrt(5) * PHI ** 2 * E
                   * Pp_s[PAIR.index(s0), PAIR.index(sl)]
                   / (vs[x0n] * vs[xln]))
            d = s.simplify(s.expand_complex(val - C_ANs[nu, mu]))
            if d != 0:
                dev += 1
            nchk += 1
    gate(f"5b: EXACT closed-form C entries == C_AN (all {nchk} allowed + "
         "zeros)", float(dev), tol=0.5)
    print(f"  ({time.time()-t0:.0f}s)")


def main():
    t0 = time.time()
    for L in (8, 10):
        lattice_group(L)
    telescoping()
    try:
        sympy_exact()
    except Exception as exc:
        print(f"  [WARN] sympy exact check skipped: {exc}")
        FAILS.append("sympy exact check errored")
    print(f"\ntotal {time.time()-t0:.0f}s")
    print("ALL PASS" if not FAILS else "FAILURES: " + str(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
