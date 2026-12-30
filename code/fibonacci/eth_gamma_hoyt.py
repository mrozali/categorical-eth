"""Exploratory equal-weight covariance comparison over two energy windows.
This diagnostic pools momenta. For the separate block predictions and the
direct two-cap measurements in Letter S5.3.1 use eth_gamma_doublet.py.
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              insertion_family, graded_averages, win)

L = 16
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
s = np.exp(1j*np.angle(lam)/2)

ch_u, T_u, ublocks = untwisted_blocks_full(L)
ch_t, T_t, tblocks = twisted_blocks_vec(L)
fam = insertion_family(L, ch_u, ch_t)
Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0,))[0]
      for mu in fam}


def gram(windowed):
    G = np.zeros((4, 4), dtype=complex)
    n = 0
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
        if windowed:
            lt, ht = win(tb["E"])
            lu, hu = win(Eu)
        else:
            lt, ht, lu, hu = 0, len(tb["E"]), 0, len(Eu)
        M = {mu: (tb["B"].conj().T @ OB[mu])[lt:ht, lu:hu] for mu in fam}
        om = np.abs(tb["E"][lt:ht, None] - Eu[None, lu:hu])
        keep = om > 1e-8
        S = np.stack([sum(FR[mu, i]*M[mu] for mu in fam)[keep]
                      for i in range(4)])
        S = S / np.sqrt(np.mean(np.abs(S)**2))   # block-standardized
        G += S.conj() @ S.T
        n += S.shape[1]
    return G/n


def realcov(G):
    C = np.conj(s)[:, None]*G*s[None, :]
    return np.real(C), np.linalg.norm(np.imag(C))/np.linalg.norm(np.real(C))


Cw, imw = realcov(gram(True))
Ck, imk = realcov(gram(False))
dC = np.linalg.norm(Cw/np.trace(Cw) - Ck/np.trace(Ck)) \
    / np.linalg.norm(Cw/np.trace(Cw))
print(f"window C evals:    {np.round(np.linalg.eigvalsh(Cw)[::-1]/np.linalg.eigvalsh(Cw).max(), 4)}")
print(f"kinematic C evals: {np.round(np.linalg.eigvalsh(Ck)[::-1]/np.linalg.eigvalsh(Ck).max(), 4)}")
print(f"||dC||/||C|| (window vs kinematic) = {dC:.3f}")

rng = np.random.default_rng(3)
xi = rng.standard_normal((4, 2_000_000))
bare_frame = np.linalg.solve(FR, np.ones(4))   # FR columns = frame
u = bare_frame * s.conj()
for lab, C in (("window", Cw), ("kinematic", Ck)):
    Lch = np.linalg.cholesky(C/np.trace(C))
    a = np.abs((u @ Lch) @ xi)
    print(f"Hoyt-predicted true-bare micro Gamma ({lab:>9} C): "
          f"{(a**2).mean()/a.mean()**2:.4f}")
