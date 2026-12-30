import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import glob,numpy as np
D=FIB+'fsrun/'
def tail(x,q=0.9):
    xm=np.quantile(x,q); t=x[x>xm]
    if len(t)<5: return np.nan,np.nan
    a=len(t)/np.sum(np.log(t/xm)); return 1+a,a/np.sqrt(len(t))
for lam in ('1.25','0.0'):
  for L in (16,18,20,22,24):
    fs=sorted(glob.glob(D+f'eth_fs_L{L}_lam{lam}_k*.npz'),key=lambda f:int(f.split('_k')[-1][:-4]))
    if not fs: print(f'L={L} lam={lam}: NO FILES'); continue
    for tag,lab in (('m','W-'),('p','W+')):
        g=[];x=[];y=[];n=[];bm=[];ks=[];nd=0;leak=0
        for f in fs:
            z=np.load(f)
            if 'empty' in z.files or f'{tag}_g_win' not in z.files: continue
            gw=z[f'{tag}_g_win']; g.append(gw); x.append(gw/z[f'{tag}_gbar_win']); y.append(gw/np.median(gw))
            n.append(int(z[f'{tag}_n'])); bm.append(np.median(gw)); ks.append(int(z['k'])); nd+=int(z[f'{tag}_ndeg']); leak=max(leak,float(z[f'{tag}_leak']))
        if not g: continue
        G=np.concatenate(g);X=np.concatenate(x);Y=np.concatenate(y)
        e1=tail(X);e2=tail(Y)
        print(f'L={L} lam={lam} {lab}: nblocks={len(n)} k={ks[0]}..{ks[-1]} dims min/med/mean/max={min(n)}/{np.median(n):.0f}/{np.mean(n):.0f}/{max(n)} nlevels={len(G)} '
              f'pooled med g={np.median(G):.4e} | median of block medians={np.median(bm):.4e} mean of block medians={np.mean(bm):.4e} | min/max block med={min(bm):.3e}/{max(bm):.3e} | <g>={G.mean():.3e}')
        print(f'     tail pooled x=g/gbar (merge): {e1[0]:.3f}({e1[1]:.3f})  tail pooled y=g/blockmed (kresolved-style): {e2[0]:.3f}({e2[1]:.3f})  P(y>20)={np.mean(Y>20):.4f} P(x/med(x)>20)={np.mean(X/np.median(X)>20):.4f} ndeg={nd} leak={leak:.1e}  g/Db(pooled med/med dim)={np.median(G)/np.median(n):.2f}')
