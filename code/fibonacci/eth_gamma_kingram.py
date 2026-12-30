"""
Phase 3(ii) of the Gamma-anomaly program: the kinematic channel Gram
as a basis-independent trace object,

    G[mu nu] = < P_1 A_mu P_-, P_1 A_nu P_- >_F
             = Tr( P_- A_mu^dag P_1 A_nu P_- ),

rotated to the junction frame and de-phased by the lock phases
s_i = e^{i arg(lam_i)/2}, lam = (R1*, -1, Rt, -1)
(eth_gamma_lock_derivation.py).

Established at L = 8..16 (this script, dense path):
  - the de-phased frame Gram is EXACTLY REAL (imag fraction 1e-16 at
    every L): the lock holds at the whole-spectrum trace level, and
    the windowed 26% imaginary residue was pooling artifact;
  - exact structure at every L: C[a,b] = 0 (the copy frame stays
    orthogonal dynamically), C[a,2] = -C[a,3], C[b,2] = +C[b,3],
    C[2,2] = C[3,3] (parity exchanges the chiral junctions) -- six
    independent entries;
  - the entries converge in L with even/odd-in-L/2 oscillations;
    L = 8..16 sequences are printed. RECOGNITION of the limits as
    F/R algebraic numbers is left OPEN pending larger L (run L=18
    dense, ~15 min) and/or the diagrammatic evaluation -- per the
    adversarial-review standard, no closed forms are claimed from
    5-point extrapolations.
Run: python eth_gamma_kingram.py [L ...]
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
sys.path.insert(0, "exploration")
from eth_boundary_ops import insertion_family, graded_averages
from fib_syk_lib import Chain
from twisted_sparse_stats import build_sparse
from eth_charged_string import shift_perm
from fib_chain_L22 import build_Wtau

phi = (1 + np.sqrt(5)) / 2
R1, Rt = np.exp(4j*np.pi/5), np.exp(-3j*np.pi/5)
F11, F1t, Ftt = 1/phi, phi**-0.5, -1/phi
w_a = np.array([F1t*R1, F1t*Rt, F1t*F11*Rt, 1.0])
w_b = np.array([F11**2*np.conj(R1**2), F11**2, 1.0, F1t*F11*R1**2])
v_2 = np.array([F1t, F1t, Ftt/F1t, 1.0])
v_3 = v_2*np.array([R1**2, R1, R1, 1.0])
FR = np.stack([v/np.linalg.norm(v) for v in (w_a, w_b, v_2, v_3)], axis=1)
lam = np.array([np.conj(R1), -1.0, Rt, -1.0])
s = np.exp(1j*np.angle(lam)/2)

for L in [int(a) for a in sys.argv[1:]] or [8, 10, 12, 14, 16]:
    t0 = time.time()
    ch_u = Chain(L)
    T_u = shift_perm(L, ch_u.states, ch_u.index)
    ch_t, T_t, H_t = build_sparse(L, 1.25)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L,
                              classes=(0,))[0].toarray() for mu in fam}
    Wp = f"Wtau_L{L}.npz"
    W = (sp.load_npz(Wp) if os.path.exists(Wp)
         else build_Wtau(L, ch_u.states, verbose=False)).toarray()
    Pm = (phi*np.eye(ch_u.D) - W)/np.sqrt(5)
    W = None
    Td = T_t.toarray()
    Mon = np.linalg.matrix_power(Td, L)
    Td = None
    P1 = np.eye(ch_t.D, dtype=complex)
    Mj = np.eye(ch_t.D, dtype=complex)
    for _ in range(4):
        Mj = Mon @ Mj
        P1 += Mj
    P1 /= 5.0
    Mon = Mj = None
    PA = {mu: P1 @ (Og[mu] @ Pm) for mu in fam}
    G = np.array([[np.sum(np.conj(PA[m])*PA[n]) for n in fam] for m in fam])
    Gf = FR.conj().T @ G @ FR
    C = np.conj(s)[:, None]*Gf*s[None, :]
    C /= np.trace(np.real(C))/4
    im = np.linalg.norm(np.imag(C))/np.linalg.norm(np.real(C))
    Cr = np.real(C)
    print(f"L={L}: imag fraction after lock de-phasing = {im:.1e} "
          f"({time.time()-t0:.0f}s)")
    print(f"  gates: C_ab = {Cr[0,1]:+.1e}, "
          f"C_a2+C_a3 = {Cr[0,2]+Cr[0,3]:+.1e}, "
          f"C_b2-C_b3 = {Cr[1,2]-Cr[1,3]:+.1e}, "
          f"C_22-C_33 = {Cr[2,2]-Cr[3,3]:+.1e}")
    print(f"  entries: c_aa {Cr[0,0]:+.6f}  c_bb {Cr[1,1]:+.6f}  "
          f"c_a2 {Cr[0,2]:+.6f}  c_b2 {Cr[1,2]:+.6f}  "
          f"c_22 {Cr[2,2]:+.6f}  c_23 {Cr[2,3]:+.6f}", flush=True)
