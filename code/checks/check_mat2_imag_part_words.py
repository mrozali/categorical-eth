import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np, sys, itertools
import eth_mat2_identity as M
import check_mat2_identity_extra_words as X   # patches observables to the 4 words; runs nothing (no argv)
M.OBS=tuple(X.WORDS)
for L in (8,10,12):
    ub=M.untwisted_blocks(L,1.25); tb=M.twisted_blocks(L,1.25,(1,))
    for tag,blocks in (('untw',list(ub.values())),('tw1',list(tb.values()))):
        mx={}
        for E,mats in blocks:
            off=~np.eye(len(E),dtype=bool)
            for a,b in itertools.combinations(X.WORDS,2):
                Z=mats[a]*np.conj(mats[b]); mx[(a,b)]=max(mx.get((a,b),0),np.max(np.abs(Z[off].imag)))
        print(L,tag,{f'{a}*{b}':float(f'{v:.1e}') for (a,b),v in mx.items()})
