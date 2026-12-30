import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np
from twisted_sparse_stats import build_sparse
phi=(1+5**.5)/2
for L in (8,10):
    ch,T,H=build_sparse(L,1.25); Td=T.toarray(); Th=Td.conj().T; TL=np.linalg.matrix_power(Td,L)
    Pi=lambda i:(ch.e(i)/phi).toarray()
    print('L',L,'M=',ch.M)
    print(' [T^L,P_i] i=0..L:',[float(f'{np.linalg.norm(TL@Pi(i)-Pi(i)@TL):.1e}') for i in range(0,L+1)])
    print(' T P_i T^-1 - P_(i+1), i=0..L-1:',[float(f'{np.linalg.norm(Td@Pi(i)@Th-Pi(i+1)):.1e}') for i in range(0,L)])
    # all T-orbit images of P_1 commute with T^L, and are mutually consistent
    X=Pi(1); worst=0
    for n in range(L):
        worst=max(worst,np.linalg.norm(TL@X-X@TL)); X=Td@X@Th
    print(' orbit images T^n P_1 T^-n, n=0..L-1: max||[T^L,.]|| =',f'{worst:.1e}',' ; ||T^L P_1 T^-L - P_1|| -> T^L-conjugation:',f'{np.linalg.norm(TL@Pi(1)@TL.conj().T-Pi(1)):.1e}')
