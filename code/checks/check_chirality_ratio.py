import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import glob,numpy as np
B=FIB
def jack(a,b):
    n=len(a); r=a.mean()/b.mean(); jk=np.array([np.delete(a,i).mean()/np.delete(b,i).mean() for i in range(n)]); return r,float(np.sqrt((n-1)*np.var(jk)))
res={}
for L in (22,24):
    rows={t:[] for t in('s2b','s3b','s2d','s3d')}; ks=[]
    for f in sorted(glob.glob(B+f'chirality/chirality_L{L}_k*.npz'),key=lambda f:int(f.split('_k')[-1][:-4])):
        d=np.load(f)
        if 'empty' in d.files: continue
        ks.append(int(d['k']))
        for t in rows: rows[t].append(float(d[t]))
        n2,n3=float(d['norm2d']),float(d['norm3d'])
    a={t:np.array(v) for t,v in rows.items()}
    rb=jack(a['s2b'],a['s3b']); qd=jack(a['s2d']/n2,a['s3d']/n3)
    print(f'L={L}: nblocks={len(ks)} k={ks}  R_bare={rb[0]:.5f}+-{rb[1]:.5f}   q(f2/f3)={qd[0]:.5f}+-{qd[1]:.5f}')
    print('   per-k s2b/s3b min/max',(a['s2b']/a['s3b']).min(),(a['s2b']/a['s3b']).max())
    res[L]=rb
z=np.load(B+'eth_step3_ratio_L20.npz'); s2,s3=z['s2'],z['s3']; print('L20 shapes',s2.shape,s3.shape)
r20=jack(s2,s3); print('L=20 jack',r20); res[20]=r20
for L,v in ((16,(1.49549682,0.04045502)),(18,(1.52543788,0.01801043))): res[L]=v
print({L:res[L] for L in sorted(res)})
ls=sorted(res); v=np.array([res[L][0] for L in ls]); e=np.array([res[L][1] for L in ls]); w=1/e**2
m=(w*v).sum()/w.sum(); em=1/np.sqrt(w.sum()); print(f'weighted mean exact inputs: {m:.5f} +- {em:.5f}')
for nm,(vv,ee) in (('rounded inventory',([1.496,1.525,1.512,1.513,1.514],[.040,.018,.011,.006,.006])),):
    vv=np.array(vv);ee=np.array(ee);ww=1/ee**2; print(nm,(ww*vv).sum()/ww.sum(),1/np.sqrt(ww.sum()))
phi=(1+5**.5)/2; X=(phi**2.5+2*phi)/(phi**2.5+1); print('closed form',X,'|1+u|^2/|1+u e^{2pi i/5}|^2',abs(1+phi**-.5)**2/abs(1+phi**-.5*np.exp(2j*np.pi/5))**2)
print('sigma from X',(m-X)/em,' from 1.5',(m-1.5)/em)
# also with L=20 error as logged
v2=np.array([1.49549682,1.52543788,1.5121,0,0]);
