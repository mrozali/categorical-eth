"""
Parity-resolved completion of twisted sector-(1) statistics at L = 22
(the note, supplementary/note/categorical_eth_note.tex, spectral-statistics figure) -- BANKED
re-derivation of an earlier unbanked run.

Sector (1) of the twisted chain is level-by-level identical to the
untwisted W_- block (noncentral Mat_2; verified directly at L = 18, 20
in eth_fig_sectorstats.py from banked spectra). Its two self-conjugate
momentum blocks superpose two GOE sequences unless parity is resolved;
we resolve them on the UNTWISTED side: momentum blocks k_idx = 0, L/2,
W_tau split, then parity split. Output: eth_s1selfconj_L22.npz with the
four (k in {0, 11}, W-, parity +-) spectra [W+ blocks saved too], and
the fully resolved sector-(1) <r> pooled with the banked generic blocks
(eth_untw_L22_lam1.25.npz, k = 1..10, W-).

Run: python eth_s1_L22_resolve.py  (~minutes)
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import os, sys
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from fib_syk_lib import fib_states_int, r_stat
from fib_chain_L22 import (build_H_sparse, momentum_orbits, momentum_basis,
                           wtau_split, parity_split)

L, LAM = 22, 1.25
t0 = time.time()
states = fib_states_int(L)
N = states.size
print(f"L = {L}: dim {N}  [{time.time()-t0:.0f}s]")
H = build_H_sparse(L, LAM, states).astype(complex)
W = sp.load_npz(f"Wtau_L{L}.npz").astype(complex)
orbits, idx = momentum_orbits(states, L)
print(f"orbits done  [{time.time()-t0:.0f}s]")

out, rs_selfconj = {}, []
for k_idx in (0, L // 2):
    V = momentum_basis(orbits, k_idx, L, N)
    for Vs, wlab in zip(wtau_split(V, W), ("W+", "W-")):
        for Vp, plab in zip(parity_split(Vs, states, idx, L), ("P+", "P-")):
            if Vp.shape[1] < 20:
                continue
            Hb = Vp.conj().T @ (H @ Vp)
            E = la.eigvalsh(0.5 * (Hb + Hb.conj().T))
            key = f"k{k_idx}{wlab}{plab}"
            out[key] = E
            r = r_stat(E, drop=0.05)
            print(f"  {key}: dim {len(E)}, <r> = {np.mean(r):.4f}"
                  f"({np.std(r)/np.sqrt(len(r)):.4f})  [{time.time()-t0:.0f}s]")
            if wlab == "W-":
                rs_selfconj.append(r)

np.savez_compressed("eth_s1selfconj_L22.npz", **out)

u = np.load(str(DATA_DIR / "fibonacci" / f"eth_untw_L{L}_lam1.25.npz"))
rs = [r_stat(u[f"k{k}W-|E"], drop=0.05) for k in range(1, L // 2)]
r_all = np.concatenate(rs + rs_selfconj)
print(f"\nfully resolved sector-(1) at L = {L} "
      f"(generic blocks = banked untwisted W- by Mat_2 isospectrality, "
      f"+ parity-resolved self-conjugate blocks):")
print(f"  <r> = {np.mean(r_all):.4f}({np.std(r_all)/np.sqrt(len(r_all)):.4f})"
      f"   [n = {len(r_all)} ratios]")
print("-> eth_s1selfconj_L22.npz")
