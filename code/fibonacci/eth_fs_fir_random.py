"""Run on the cluster (login node, seconds) in the directory holding the blocks (data/fibonacci/fsrun) over the banked
eth_fs_L{22,24}_lam1.25_k*.npz (E_full + physical g_full per block): corrected
per-block-median normalization for the physical V, plus RANDOM GOE V on the same
spectra (needs only E_full). RESULT: physical / random / Sierant(2.00):
  L=22 W- D~1302: 2.06(4)/2.08(2), P(y>20) .0229/.0225 (analytic .0228)
  L=22 W+ D~497 : 2.08(7)/2.02(4)
  L=24 W- D~3125: 2.05(3)/2.06(3), P(y>20) .0242/.0238
  L=24 W+ D~1192: 2.15(4)/2.08(2)
=> physical dH/dlambda is UNIVERSAL in the Sierant sense; random-V control coincides.
"""
import sys, glob, numpy as np
rng=np.random.default_rng(5)
def stats(y,name):
    xm=np.quantile(y,0.9); t=y[y>xm]; al=len(t)/np.sum(np.log(t/xm))
    print(f"  {name:>36}: n={len(y):6d}  P(y>5)={np.mean(y>5):.4f}  P(y>20)={np.mean(y>20):.5f}  tail exp={1+al:.2f}({al/np.sqrt(len(t)):.2f})")
def fs_rand(E,nrep):
    out=[]; n=len(E); dE=E[:,None]-E[None,:]; np.fill_diagonal(dE,np.inf); lo,hi=int(.25*n),int(.75*n)
    for _ in range(nrep):
        Z=rng.standard_normal((n,n)); Z=(Z+Z.T)/np.sqrt(2)
        g=(Z**2/dE**2).sum(axis=1)[lo:hi]; out.append(g/np.median(g))
    return np.concatenate(out)
print("  analytic Sierant GOE (y=x/median): P(y>5)=0.0974  P(y>20)=0.02278  tail exp=2.00")
for L in (22,24):
    files=sorted(glob.glob(f"eth_fs_L{L}_lam1.25_k*.npz"))
    for tag,lab in (("m","W-"),("p","W+")):
        yp, yr, Ds = [], [], []
        for f in files:
            z=np.load(f)
            if f"{tag}_E_full" not in z.files: continue
            k=int(z["k"]); 
            if 2*k==L: continue
            E=z[f"{tag}_E_full"]; g=z[f"{tag}_g_full"]; n=len(E); lo,hi=int(z[f"{tag}_lo"]),int(z[f"{tag}_hi"])
            gw=g[lo:hi]; yp.append(gw/np.median(gw)); Ds.append(n)
            yr.append(fs_rand(E, 3 if n<2000 else 1))
        print(f"\n===== Fir L={L}, {lab} (D~{int(np.mean(Ds))}, {len(Ds)} blocks) =====")
        stats(np.concatenate(yp), "PHYSICAL V (per-block median norm)")
        stats(np.concatenate(yr), "RANDOM GOE V on same spectra")
