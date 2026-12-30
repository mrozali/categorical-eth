import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np, itertools, scipy.sparse as sp
import eth_mat2_identity as M
import check_mat2_identity_extra_words as X
orig_u, orig_t = M.__dict__['untwisted_observables'], None
import eth_lib
def uall(ch): d=eth_lib.untwisted_observables(ch); d.update(X.unt(ch)); return d
def tall(ch,T,L): d=eth_lib.twisted_observables(ch,T,L); d.update(X.tw(ch,T,L)); return d
M.untwisted_observables=uall; M.twisted_observables=tall
names=['eps','c2','j']+list(X.WORDS); pairs=list(itertools.combinations(names,2))
for L in (8,10,12):
    ub=M.untwisted_blocks(L,1.25); tb=M.twisted_blocks(L,1.25,(1,))
    wd={'diag':0,'cross':0}; nunique=[]
    for (i,m),(Et,mt) in tb.items():
        cands=[]
        for k,(Eu,mu) in ub.items():
            if len(Eu)==len(Et) and np.max(abs(np.sort(Eu)-np.sort(Et)))<1e-8:
                dd=max(np.max(abs(np.diag(mt[n])-np.diag(mu[n]))) for n in names)
                off=~np.eye(len(Et),dtype=bool)
                dc=max(np.max(abs((mt[a]*np.conj(mt[b])-mu[a]*np.conj(mu[b]))[off])) for a,b in pairs)
                cands.append((max(dd,dc),dd,dc,k))
        if not cands: continue
        cands.sort(); best=cands[0]
        wd['diag']=max(wd['diag'],best[1]); wd['cross']=max(wd['cross'],best[2])
        nunique.append(sum(c[0]<1e-8 for c in cands))
    print(L,'best-partner worst: signed-diag (all 7 obs) %.1e, cross-products O_mn conj O\'_mn (21 pairs) %.1e; #partners passing 1e-8 per block: %s'%(wd['diag'],wd['cross'],sorted(set(nunique))))
