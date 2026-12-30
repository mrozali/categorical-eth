"""Extra-observable test (Letter, footnote of the subsection "Exact cross-sector identities": the identity extends to four further observables): moduli identity for four further words,
w3a=P_i P_{i+1} P_{i+2}, w3b=P_i P_{i+2} P_{i+4}, c3=P_i P_{i+3}, c4=P_i P_{i+4}  (orbit averages), dense L small."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import sys, numpy as np, scipy.sparse as sp
import eth_mat2_identity as M
phi=(1+5**.5)/2
WORDS={"w3a":(0,1,2),"w3b":(0,2,4),"c3":(0,3),"c4":(0,4)}
def unt(ch):
    L=ch.M; P=[(ch.e(i)/phi).tocsr().astype(complex) for i in range(L)]
    out={}
    for n,w in WORDS.items():
        acc=sp.csr_matrix((ch.D,ch.D),dtype=complex)
        for i in range(L):
            X=P[(i+w[0])%L]
            for a in w[1:]: X=X@P[(i+a)%L]
            acc=acc+X
        out[n]=(acc/L).tocsr()
    return out
def tw(ch,T,L):
    P={i:(ch.e(i)/phi).tocsr().astype(complex) for i in range(1,8)}
    Th=T.getH().tocsr(); out={}
    for n,w in WORDS.items():
        X=P[1+w[0]]
        for a in w[1:]: X=X@P[1+a]
        X=X.tocsr(); acc=sp.csr_matrix((ch.D,ch.D),dtype=complex)
        for k in range(L):
            acc=acc+X
            if k<L-1:
                X=(T@X@Th).tocsr(); X.data[np.abs(X.data)<1e-13*np.abs(X.data).max()]=0; X.eliminate_zeros()
        out[n]=(acc/L).tocsr()
    return out
M.untwisted_observables=unt; M.twisted_observables=tw; M.OBS=tuple(WORDS)
for L in [int(a) for a in sys.argv[1:]]: M.run(L)
