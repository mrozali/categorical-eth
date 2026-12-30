import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np, sys, eth_mat2_identity as M
for L in (8,10,12,14):
    ub=M.untwisted_blocks(L,1.25); tb=M.twisted_blocks(L,1.25,(1,))
    for tag,blocks in (('untw',[v for v in ub.values()]),('tw1',[v for v in tb.values()])):
        mx={}; 
        for E,mats in blocks:
            for a,b in (('eps','c2'),('eps','j'),('c2','j')):
                Z=mats[a]*np.conj(mats[b]); off=~np.eye(len(E),dtype=bool)
                mx[(a,b)]=max(mx.get((a,b),0),np.max(np.abs(Z[off].imag)),0)
        print(L,tag,'max |Im(O_mn conj O\'_mn)| offdiag:',{f'{a}*{b}':float(f'{v:.2e}') for (a,b),v in mx.items()})
