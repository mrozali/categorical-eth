"""
Lean L=20 chirality-ratio extraction (step 3, essential number only).

Vacuum-source strength ratio (2)/(3) of the bare seam insertion at L=20:
only the W+ momentum blocks (~209 states each) and their two paired
chiral target blocks per k are diagonalized, streaming per k; graded
averages of the BARE insertion only.  Trend so far: 1.496 (L=16),
1.5254(180) (L=18, jackknife); candidates phi = 1.618 vs 3/2 = 1.5.

Run from fib_chain/:  python eth_step3_ratio_L20.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "exploration")
import os
_DD = DATA_DIR / "fibonacci"; _DD.mkdir(parents=True, exist_ok=True)
os.chdir(_DD)   # read and write the stored files of the data tree
from fib_syk_lib import Chain
from fib_chain_L22 import (build_H_sparse, build_Wtau,
                           momentum_orbits, momentum_basis, wtau_split)
from twisted_sparse_stats import build_sparse
from eth_boundary_ops import insertion_family, graded_averages
from eth_string_multiplets import win
from eth_charged_string import shift_perm

L = 20
LAMBDA = 1.25
t0 = time.time()

ch_u = Chain(L)
H_u = build_H_sparse(L, LAMBDA, ch_u.states).astype(complex)
W = sp.load_npz(f"Wtau_L{L}.npz").astype(complex)
T_u = shift_perm(L, ch_u.states, ch_u.index)
orbits, _ = momentum_orbits(ch_u.states, L)
ch_t, T_t, H_t = build_sparse(L, LAMBDA)
print(f"spaces built ({time.time()-t0:.0f}s): untw {ch_u.D}, tw {ch_t.D}",
      flush=True)

Dbare = sum(insertion_family(L, ch_u, ch_t).values())
Og = graded_averages(Dbare, T_t, T_u, L, classes=(2, 3))
print(f"graded averages done ({time.time()-t0:.0f}s)", flush=True)

fiveL = 5 * L
rng = np.random.default_rng(5)


def twisted_block(m, i):
    n_target = (6765 // L) + 25          # F_20 = 6765 (chiral sectors)
    Z = (rng.standard_normal((ch_t.D, n_target))
         + 1j * rng.standard_normal((ch_t.D, n_target)))
    theta = 2 * np.pi * m / fiveL
    acc = np.zeros_like(Z)
    cur = Z
    for n in range(fiveL):
        acc += np.exp(-1j * theta * n) * cur
        if n < fiveL - 1:
            cur = T_t @ cur
    U0, sv, _ = np.linalg.svd(acc, full_matrices=False)
    nb = int(np.sum(sv > 1e-7 * sv[0]))
    Q = U0[:, :nb]
    Hb = Q.conj().T @ (H_t @ Q)
    E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
    return Q @ U, E


s2, s3 = [], []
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
    for i, sc, acc_ in ((2, 2, s2), (3, 3, s3)):
        m = (5 * k + (2 if i == 2 else 3)) % fiveL
        B, E = twisted_block(m, i)
        lt, ht = win(E)
        M = (B.conj().T @ (Og[sc] @ Bu))[lt:ht, lu:hu]
        acc_.append(np.mean(np.abs(M) ** 2))
    print(f"k = {k} done ({time.time()-t0:.0f}s)", flush=True)

s2, s3 = np.array(s2), np.array(s3)
r = s2.mean() / s3.mean()
# jackknife over k blocks
n = len(s2)
jk = np.array([np.delete(s2, a).mean() / np.delete(s3, a).mean()
               for a in range(n)])
err = np.sqrt((n - 1) * np.var(jk))
print(f"\nL=20 chirality ratio (vacuum source): {r:.4f} +- {err:.4f} "
      f"({n} blocks)  [phi = 1.6180, 3/2 = 1.5000]")
np.savez_compressed("eth_step3_ratio_L20.npz", s2=s2, s3=s3)
print(f"total {time.time()-t0:.0f}s", flush=True)
