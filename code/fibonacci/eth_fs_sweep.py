"""Median FS of V=dH/dlambda vs lambda, W- sector, L=18 (tab:sweep column).
RESULT: lam 0/.02/.1/.35/.8/1.25 -> med g 0.22/0.25/0.42/6.0/750/4030
(L=16: 0.18/0.21/0.33/2.6/190/1340 from eth_eigvec_stats first run).
Run from code/: python eth_fs_sweep.py
"""
import sys, io, contextlib, numpy as np
import eth_boundary_ops as EBO
from eth_fidelity_susceptibility import nnn_untwisted, block_fs
L=18; Vu=nnn_untwisted(L)
for lam in (0.0,0.02,0.1,0.35,0.8,1.25):
    EBO.LAMBDA=lam
    with contextlib.redirect_stdout(io.StringIO()):
        _,_,ub=EBO.untwisted_blocks_full(L)
    meds=[]
    for k,b in sorted(ub.items()):
        g,M,E,(lo,hi)=block_fs(b["Bm"],b["Em"],Vu); meds.append(np.median(g))
    print(f"L=18 lam={lam:5.2f}  med g (W-) = {np.median(meds):.3e}")
