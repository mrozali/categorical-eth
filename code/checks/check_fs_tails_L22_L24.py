import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import glob,numpy as np
D=FIB+'fsrun/'
def tail(x,q=0.9):
    xm=np.quantile(x,q); t=x[x>xm]; a=len(t)/np.sum(np.log(t/xm)); return 1+a,a/np.sqrt(len(t))
for L in (22,24):
    ys=[];ysall=[]
    for f in glob.glob(D+f'eth_fs_L{L}_lam1.25_k*.npz'):
        z=np.load(f); k=int(z['k']); g=z['m_g_win']; y=g/np.median(g); ysall.append(y)
        if 2*k!=L: ys.append(y)
    for nm,v in (('excl k=L/2',ys),('all',ysall)):
        Y=np.concatenate(v); print(L,nm,len(v),'tail',tail(Y),'P>20',np.mean(Y>20),'y mean',Y.mean())
