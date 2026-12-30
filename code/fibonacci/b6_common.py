"""Cap definitions and historical diagnostics for the b6 arrays.
The exploratory b6 arrays used a different phase convention for the covariance.
Its dephased coefficients contain s instead of conj(s), so those covariance
predictions are unsuitable for Letter S5.3.1. Reproduce the Letter and the
note with eth_gamma_doublet.py. The four cap columns and their coefficients
below are also used independently in algebraic checks.
"""

import sys

import numpy as np
from scipy.special import ellipe

sys.path.insert(0, ".")
from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              insertion_family, graded_averages, win)

phi = (1 + np.sqrt(5)) / 2
R1, Rt = np.exp(4j*np.pi/5), np.exp(-3j*np.pi/5)
F11, F1t, Ftt = 1/phi, phi**-0.5, -1/phi
w_a = np.array([F1t*R1, F1t*Rt, F1t*F11*Rt, 1.0])
w_b = np.array([F11**2*np.conj(R1**2), F11**2, 1.0, F1t*F11*R1**2])
v_2 = np.array([F1t, F1t, Ftt/F1t, 1.0])
v_3 = v_2*np.array([np.exp(8j*np.pi/5), np.exp(4j*np.pi/5),
                    np.exp(4j*np.pi/5), 1.0])
FR = np.stack([v/np.linalg.norm(v) for v in (w_a, w_b, v_2, v_3)], axis=1)
lam = np.array([np.conj(R1), -1.0, Rt, -1.0])
s = np.exp(1j*np.angle(lam)/2)          # lock phases (doublet rays pi/10 apart)

c_bare = np.linalg.solve(FR, np.ones(4))   # bare seam in cap frame
C1, C2COEF = c_bare[0], c_bare[1]          # physical (tau,taubar) doublet coeffs


def collect_blocks(L):
    """List of dicts {k, S(2,N) complex, om(N) real} -- identical construction
    to the Hoyt sweep's blocks_data loop."""
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0,))[0]
          for mu in fam}
    out = []
    for k, ub in sorted(ublocks.items()):
        Bu, Eu = ub["Bm"], ub["Em"]
        OB = {mu: Og[mu] @ Bu for mu in fam}
        best, tb = None, None
        for (j, m), b in tblocks.items():
            if j != 1:
                continue
            nrm = np.linalg.norm(b["B"].conj().T @ OB[0])
            if best is None or nrm > best:
                best, tb = nrm, b
        lt, ht = win(tb["E"]); lu, hu = win(Eu)
        M = {mu: (tb["B"].conj().T @ OB[mu])[lt:ht, lu:hu] for mu in fam}
        Et, Es = tb["E"][lt:ht], Eu[lu:hu]
        om = np.abs(Et[:, None] - Es[None, :])
        eb = 0.5*(Et[:, None] + Es[None, :])
        keep = om > 1e-8
        S = np.stack([sum(FR[mu, i]*M[mu] for mu in fam)[keep]
                     for i in (0, 1)])
        S = S / np.sqrt(np.mean(np.abs(S)**2))
        out.append({"k": k, "S": S, "om": om[keep], "eb": eb[keep]})
    return out


def gamma_of_q(q):
    q = np.asarray(q, dtype=float)
    return (np.pi/2)*(1+q**2)/ellipe(1-q**2)**2


def r4_of_q(q):
    q = np.asarray(q, dtype=float)
    return 2 + ((1-q**2)/(1+q**2))**2


def C_P_q(Z):
    """Direct (C=E|Z|^2, P=E[Z^2]) -> q = sqrt((C-|P|)/(C+|P|)).

    The input Z must be in an antiunitary-invariant basis.
    """
    C = np.mean(np.abs(Z)**2)
    P = np.mean(Z**2)
    q = np.sqrt(max(C - np.abs(P), 0.0) / (C + np.abs(P)))
    return C, P, q


def CPq_from_cap_covariance(c1, c2, Cmat):
    """Archive convention only: q_k as in the Hoyt sweep's q_pred, with
    (C_k, P_k) extracted from the SAME eigen-decomposition so that
    q_k = sqrt((C_k-P_k)/(C_k+P_k)) exactly, C_k=l1+l2, P_k=l1-l2>=0
    (l1>=l2 the eigenvalues of A Cmat A^T, A=[Re(u);Im(u)], u=(c1 s0,c2 s1)).
    P_k is reported as |P_k| (the phase of the complex pseudo-variance is
    not separately recovered by this route; the q formula only needs
    the magnitude)."""
    u = np.array([c1*s[0], c2*s[1]])
    A = np.stack([u.real, u.imag])
    ev = np.sort(np.linalg.eigvalsh(A @ Cmat @ A.T))
    l2, l1 = max(ev[0], 0.0), max(ev[1], 1e-300)
    C, P = l1 + l2, l1 - l2
    q = np.sqrt((C - P) / (C + P)) if (C + P) > 0 else 0.0   # = sqrt(l2/l1)
    return C, P, q


def covar(S):
    """Real 2x2 de-phased cap covariance (identical to the Hoyt sweep)."""
    G2 = (S.conj() @ S.T) / S.shape[1]
    return np.real(np.conj(s)[:2, None] * G2 * s[None, :2])


def q_pred(c1, c2, Cmat):
    u = np.array([c1*s[0], c2*s[1]])
    A = np.stack([u.real, u.imag])
    ev = np.sort(np.linalg.eigvalsh(A @ Cmat @ A.T))
    return np.sqrt(max(ev[0], 0.0) / max(ev[1], 1e-300))


def gram_of_S(S):
    """Raw (undephased) complex 2x2 Gram sum (not normalized) + count."""
    return S.conj() @ S.T, S.shape[1]


def pooled_q_gamma_from_grams(grams_ns, c1, c2):
    """grams_ns: list of (G, n). Pool -> dephased covariance -> q, Gamma."""
    G = sum(g for g, n in grams_ns)
    n = sum(n for g, n in grams_ns)
    Cmat = np.real(np.conj(s)[:2, None] * (G/n) * s[None, :2])
    q = q_pred(c1, c2, Cmat)
    return q, gamma_of_q(q)


def cell_moments_1d(Z, om, ncell=200):
    """Pool cell-standardized |Z| (sorted by omega, chunks of ncell elements,
    each chunk normalized to unit mean-square) -- identical logic to
    the Hoyt sweep's direct(), extended to track the 4th moment too.
    Returns (m1, m2, m4, arr, n_cells) where arr is the pooled standardized
    |Z| array (so callers can re-pool / bootstrap over blocks)."""
    order = np.argsort(om)
    pooled = []
    for cell in np.array_split(order, max(1, len(order)//ncell)):
        a = np.abs(Z[cell])
        m = np.sqrt((a**2).mean())
        if m > 0:
            pooled.append(a/m)
    a = np.concatenate(pooled)
    return a.mean(), (a**2).mean(), (a**4).mean(), a, len(pooled)


def cells2d(om, eb, n_e, target):
    """Same 2D (Ebar, omega) cell partition as the cell-moment scan."""
    out = []
    qe = np.quantile(eb, np.linspace(0, 1, n_e+1))
    for a, b in zip(qe[:-1], qe[1:]):
        sel = np.where((eb >= a) & (eb <= b))[0]
        sel = sel[np.argsort(om[sel])]
        nb = max(1, len(sel)//target)
        out += [c for c in np.array_split(sel, nb) if c.size >= 12]
    return out


def coherence_disorder(blocks, ne_tgt=((5, 400), (5, 100), (8, 50), (10, 25))):
    """k22 excess = 2*Var(rho) scan, identical to the cell-moment scan,
    using the same two caps S[0], S[1]. Returns dict target -> (mean, sem, n)."""
    out = {}
    for ne, tgt in ne_tgt:
        K22 = []
        for b in blocks:
            S, om, eb = b["S"], b["om"], b["eb"]
            xa2 = np.abs(S[0])**2
            xb2 = np.abs(S[1])**2
            xab = np.real(np.conj(s[0])*s[1]*(S[0]*np.conj(S[1])))
            for c in cells2d(om, eb, ne, tgt):
                a2, b2, ab = xa2[c], xb2[c], xab[c]
                ma, mb = a2.mean(), b2.mean()
                if ma <= 0 or mb <= 0:
                    continue
                rho = ab.mean()/np.sqrt(ma*mb)
                K22.append((a2*b2).mean()/(ma*mb) - 1 - 2*rho**2)
        K22 = np.array(K22)
        out[tgt] = (K22.mean(), K22.std()/np.sqrt(len(K22)), len(K22))
    return out
