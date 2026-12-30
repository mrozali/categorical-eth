import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np, eth_mat2_identity as M
for L in (8,10,12):
    tb=M.twisted_blocks(L,1.25,(2,3)); fiveL=5*L
    w={'eps':[0,0],'c2':[0,0],'j':[0,0]}  # [max|d_p - d_q|, max|d_p + d_q|] minimized sign
    for (i,m),(E,mats) in tb.items():
        if i!=2: continue
        E3,m3=tb[(3,(fiveL-m)%fiveL)]
        for n in w:
            a=np.real(np.diag(mats[n])); b=np.real(np.diag(m3[n]))
            w[n][0]=max(w[n][0],np.max(abs(a-b))); w[n][1]=max(w[n][1],np.max(abs(a+b)))
    print(L,{n:f'same-sign dev {v[0]:.1e}, opposite-sign dev {v[1]:.1e}' for n,v in w.items()})
