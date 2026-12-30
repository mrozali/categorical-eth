"""First rebuild of tab:fs of the note (fidelity susceptibility). Usage: python code/checks/check_fs_table_rebuild.py
(reads data/fibonacci/fs_rerun/ for L=16,18,20,22 and data/fibonacci/fsrun/ for L=22,24, see check_fs_table.py for the table of the note under one block convention)
Definitions: W-, blocks k=1..L/2, g over central half (int(.25n):int(.75n)), pooled median over blocks;
tail: Hill estimator at q=0.9 of y=g/(block median), blocks k=L/2 EXCLUDED, error alpha/sqrt(n_tail);
P(y>20) reported for k=L/2 excluded and included.  Random V: eth_fs_fir_random.py construction (GOE Z on same E_full,
central half int(.25n):int(.75n), nrep 3 if n<2000 else 1, rng seed 5 stream shared in L order)."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import glob, os, sys, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
CL=FIB+'fsrun/'
MY=FIB+'fs_rerun/'
def hill(y,q=0.9):
    xm=np.quantile(y,q); t=y[y>xm]; a=len(t)/np.sum(np.log(t/xm)); return 1+a,a/np.sqrt(len(t))
def files(d,L,lam):
    return sorted(glob.glob(d+f'eth_fs_L{L}_lam{lam}_k*.npz'),key=lambda f:int(f.split('_k')[-1][:-4]))
def load(d,L,lam):
    out=[]
    for f in files(d,L,lam):
        z=np.load(f)
        if 'empty' in z.files or 'm_g_win' not in z.files: continue
        out.append(dict(k=int(z['k']),n=int(z['m_n']),g=z['m_g_win'],E=z['m_E_full'],lo=int(z['m_lo']),hi=int(z['m_hi']),gfull=z['m_g_full'],ndeg=int(z['m_ndeg']),leak=float(z['m_leak'])))
    return out
def fs_rand(E,nrep,rng):
    out=[]; n=len(E); dE=E[:,None]-E[None,:]; np.fill_diagonal(dE,np.inf); lo,hi=int(.25*n),int(.75*n)
    for _ in range(nrep):
        Z=rng.standard_normal((n,n)); Z=(Z+Z.T)/np.sqrt(2)
        g=(Z**2/dE**2).sum(axis=1)[lo:hi]; out.append(g/np.median(g))
    return np.concatenate(out)
def phys(B,L):
    G=np.concatenate([b['g'] for b in B]); Y=[b['g']/np.median(b['g']) for b in B]
    Yx=np.concatenate([y for b,y in zip(B,Y) if 2*b['k']!=L]); Ya=np.concatenate(Y)
    n=[b['n'] for b in B]
    return dict(nb=len(B),dmean=np.mean(n),dmed=np.median(n),med=np.median(G),Yx=Yx,Ya=Ya,
                tail=hill(Yx),tail_all=hill(Ya),P20x=np.mean(Yx>20),P20a=np.mean(Ya>20),
                ndeg=sum(b['ndeg'] for b in B),leak=max(b['leak'] for b in B))
def randtail(B,L,rng):
    yr=[]
    for b in B:
        if 2*b['k']==L: continue
        yr.append(fs_rand(b['E'],3 if b['n']<2000 else 1,rng))
    Y=np.concatenate(yr); return hill(Y),np.mean(Y>20)
def fmt(t): return f"{t[0]:.3f}({t[1]*1000:.0f})"
def table(src,Ls,label):
    print(f"\n######## {label}")
    rng=np.random.default_rng(5)
    for L in Ls:
        d=src[L] if isinstance(src,dict) else src
        c=load(d,L,'1.25'); i=load(d,L,'0.0')
        if not c: print(f"L={L}: no chaotic files"); continue
        pc=phys(c,L); rt,rP=randtail(c,L,rng)
        line=(f"L={L}: blocks={pc['nb']} Dmean={pc['dmean']:.1f} Dmedian={pc['dmed']:.0f} | med g chaotic={pc['med']:.4e} g/Db(mean D)={pc['med']/pc['dmean']:.2f} g/Db(median D)={pc['med']/pc['dmed']:.2f}"
              f" | tail phys(excl k=L/2)={fmt(pc['tail'])} (all k {fmt(pc['tail_all'])}) tail random={fmt(rt)} | P(y>20) phys excl={pc['P20x']:.4f} incl={pc['P20a']:.4f} random P(y>20)={rP:.4f}")
        if i:
            pi=phys(i,L); line+=f" | med g integrable={pi['med']:.4f} (ndeg={pi['ndeg']}, Dmean={pi['dmean']:.1f}) | chaotic leak={pc['leak']:.1e} ndeg={pc['ndeg']}"
        print(line)
if __name__=='__main__':
    table({16:MY,18:MY,20:MY,22:MY},[16,18,20,22],'blocks of fs_rerun/ (L = 16 to 22)')
    table({22:CL,24:CL},[22,24],'blocks of fsrun/ (L = 22, 24)')
