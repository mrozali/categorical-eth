"""
Measured canonical junction vectors of the tau-line endpoint
(the note, supplementary/note/categorical_eth_note.tex, boundary-changing section).

The vacuum-source boundary channels are rank one (chiral targets) and
rank two ((tau,taubar) target) over the 4-dim insertion family, so their
Gram eigenvectors ARE the definite-charge junction vectors.  In a
rank-one channel the four operator projections are exactly proportional,
so the vectors are operator-level (not statistical) data.

MEASURED (L = 16; type basis [(0,1,1), (1,1,0), (1,1,1), (1,0,1)]):
  sector (2), (tau,1):    mag (phi^-1/2, phi^-1/2, phi^-1/2, 1),
                          phases (0, 0, pi, 0)  [real, signs (+,+,-,+)]
  sector (3), (1,taubar): same magnitudes, phases (-72, 144, -36, 0) deg
  sector (1), (tau,taubar) plane: spanned by vectors with magnitudes
      (phi^-2, phi^-2, 1, phi^-3/2) and (phi^-1/2, phi^-1/2, phi^-3/2, 1),
      phases at multiples of 36 deg.
Every magnitude is a half-integer power of phi (F-symbol magnitudes:
phi^-1/2 = [F^ttt_t]_{1,tau}) and every phase a multiple of pi/5
(R-symbol/spin phases: R^{tt}_1 = e^{4 pi i/5}, R^{tt}_tau = e^{-3 pi i/5}).
The analytic derivation from F/R data is the sharply-posed next step.

Run from fib_chain/:  python eth_canonical_junction.py
"""

import numpy as np
import scipy.linalg as la
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (
    _HERE,
    os.path.join(_HERE, "..", "..", "common", "code"),
    os.path.join(_HERE, "..", "..", "exploration"),
    os.path.dirname(os.path.abspath(__file__)),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              insertion_family, graded_averages,
                              SECTOR_CLASS, TYPES)
from eth_string_multiplets import win
from fib_syk_lib import phi


def junction_vectors(L):
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0, 2, 3))
          for mu in fam}
    print(f"L = {L}, type basis {TYPES}")
    out = {}
    for i, sc in SECTOR_CLASS.items():
        Ms = {mu: [] for mu in fam}
        for k, ub in ublocks.items():
            best, bn = None, 0
            for (jj, m), tb in tblocks.items():
                if jj != i:
                    continue
                nrm = np.linalg.norm(tb["B"].conj().T
                                     @ (Og[0][sc] @ ub["Bp"][:, :4]))
                if nrm > bn:
                    bn, best = nrm, (jj, m)
            tb = tblocks[best]
            lu, hu = win(ub["Ep"])
            lt, ht = win(tb["E"])
            for mu in fam:
                Ms[mu].append((tb["B"].conj().T
                               @ (Og[mu][sc] @ ub["Bp"]))[lt:ht, lu:hu]
                              .ravel())
        Mstack = np.array([np.concatenate(Ms[mu]) for mu in sorted(Ms)])
        G = Mstack.conj() @ Mstack.T / Mstack.shape[1]
        ev, U = la.eigh(0.5 * (G + G.conj().T))
        rank = int(np.sum(ev > 1e-8 * ev.max()))
        print(f"\nW+ -> sector ({i}): rank {rank}")
        vecs = []
        for a in range(len(ev) - 1, len(ev) - 1 - rank, -1):
            v = U[:, a]
            v = v / v[np.argmax(np.abs(v))]
            vecs.append(v)
            mags, phs = np.abs(v), np.angle(v, deg=True)
            expo = [np.log(m) / np.log(phi) if m > 1e-8 else -np.inf
                    for m in mags]
            print(f"  ev {ev[a]:.4e}: |v| = phi^"
                  + str(np.round(expo, 3)) + f", phases(deg) "
                  + str(np.round(phs, 1)))
        out[i] = vecs
    return out


if __name__ == "__main__":
    junction_vectors(16)
