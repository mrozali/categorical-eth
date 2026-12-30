import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np, scipy.sparse as sp, sys
from fib_syk_lib import Chain, fib
from twisted_sparse_stats import build_sparse
from fib_chain_L22 import build_Wtau
phi=(1+5**.5)/2
w=np.exp(4j*np.pi/5)
for L in (6,8,10,12,14):
    ch,T,H=build_sparse(L,1.25); D=ch.D
    Td=T.toarray(); 
    TL=np.linalg.matrix_power(Td,L)
    ev=np.linalg.eigvals(TL)
    tgt=[1,w,np.conj(w)]
    cnt=[int(np.sum(abs(ev-t)<1e-8)) for t in tgt]
    res=max(min(abs(e-t) for t in tgt) for e in ev)
    # idempotent check: projectors from T^L
    P=[sum(np.conj(t)**0*0 for t in [0])]  # placeholder
    P1=(TL@TL@TL@TL@TL)  # unused
    # order of T: smallest n | 5L (and all n<5L) with T^n = 1
    I=np.eye(D); n_tot=5*L
    T5=np.linalg.matrix_power(Td,n_tot); r5=np.linalg.norm(T5-I)
    order=None
    cur=I.copy()
    for n in range(1,n_tot+1):
        cur=cur@Td
        if np.linalg.norm(cur-I)<1e-8: order=n;break
    # X12 twisted: [T^L, Pi_i] and T Pi_i T^-1 = Pi_{i+1}
    Pi=lambda i:(ch.e(i)/phi).toarray()
    cm=[np.linalg.norm(TL@Pi(i)-Pi(i)@TL) for i in range(0,L+1)]
    comm_bulk=max(cm[1:L]); comm_seam0=cm[0]; comm_seamL=cm[L]       # bulk links i=1..L-1, seam links i=0 and i=L
    Th=Td.conj().T
    cv=[np.linalg.norm(Td@Pi(i)@Th-Pi(i+1)) for i in range(0,L)]
    cov_bulk=max(cv[1:L-1]); cov_seam0=cv[0]; cov_seamL=cv[L-1]     # steps i=1..L-2 inside the bulk, steps i=0 and i=L-1 touch a seam link
    print(f"L={L} D={D} (F_L+1+2F_L={fib(L+1)+2*fib(L)}) T^L eig counts (1,w,wbar)={cnt} expected {(fib(L+1),fib(L),fib(L))} max dist to {{1,w,wbar}}={res:.1e} | ||T^(5L)-1||={r5:.1e}, order of T={order} (5L={n_tot})")
    print(f"      bulk links i=1..L-1: max_i ||[T^L,Pi_i]||={comm_bulk:.1e}, max_i ||T Pi_i T^-1 - Pi_(i+1)|| (i=1..L-2)={cov_bulk:.1e}")
    print(f"      seam links (bare projectors next to the defect): ||[T^L,Pi_0]||={comm_seam0:.1e}, ||[T^L,Pi_L]||={comm_seamL:.1e}, ||T Pi_0 T^-1 - Pi_1||={cov_seam0:.1e}, ||T Pi_(L-1) T^-1 - Pi_L||={cov_seamL:.1e}")
print("Note: the two bare link projectors Pi_0 and Pi_L next to the defect are not the projectors transported by the twisted translation T, so T^L does not commute with them and T Pi_i T^-1 = Pi_(i+1) fails for the steps that touch them (order one values above). The statement of the paper concerns the transported projectors, which check_projector_orbit.py verifies by following the orbit of a bulk projector.")
for L in (6,8,10,12):
    ch=Chain(L); W=build_Wtau(L,ch.states,verbose=False).toarray() if hasattr(build_Wtau(L,ch.states,verbose=False),'toarray') else build_Wtau(L,ch.states,verbose=False)
    c=max(np.linalg.norm(W@(ch.e(i)/phi).toarray()-(ch.e(i)/phi).toarray()@W) for i in range(L))
    print(f"untwisted L={L}: max_i ||[W_tau,Pi_i]||={c:.1e}, W eig distinct:",np.unique(np.round(np.linalg.eigvals(W).real,8)))
