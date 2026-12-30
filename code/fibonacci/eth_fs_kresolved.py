"""k-resolved FS: is the block-median g uniform across momentum blocks within a sector
(after dividing out the D_k scaling), and is the rescaled distribution shape the same
block by block?  Uses the banked Fir npz (chaotic L=22,24; integrable too)."""
import glob, numpy as np
def tail(y):
    xm=np.quantile(y,0.9); t=y[y>xm]; al=len(t)/np.sum(np.log(t/xm)); return 1+al
for lam in (1.25, 0.0):
  for L in (22, 24):
    files=sorted(glob.glob(f"eth_fs_L{L}_lam{lam}_k*.npz"), key=lambda f:int(f.split('_k')[-1].split('.')[0]))
    print(f"\n===== L={L} lam={lam}  W- sector, block by block =====")
    print(f"  {'k':>3} {'D_k':>5} {'med g':>10} {'med g / D_k':>12} {'<y>':>6} {'P(y>5)':>7} {'tail':>6}")
    rows=[]
    for f in files:
        z=np.load(f); k=int(z["k"])
        if 2*k==L or "m_g_win" not in z.files: continue
        g=z["m_g_win"]; n=int(z["m_n"]); y=g/np.median(g)
        rows.append((k,n,np.median(g),np.median(g)/n,y.mean(),np.mean(y>5),tail(y)))
        print(f"  {k:>3} {n:>5} {np.median(g):10.3e} {np.median(g)/n:12.3e} {y.mean():6.3f} {np.mean(y>5):7.4f} {tail(y):6.2f}")
    r=np.array(rows)
    print(f"  block-to-block spread of med g / D_k : {r[:,3].std()/r[:,3].mean()*100:.1f}%   "
          f"tail exp range {r[:,6].min():.2f}-{r[:,6].max():.2f}")
