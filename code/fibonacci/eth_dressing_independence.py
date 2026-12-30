"""Definitive dressing-(in)dependence test of (I_mm - I_pp)/I_pm, the CG-weight
combination of the diagonal-term section (5.4).  Build the 16 orbit-averaged
junction operators ONCE, sandwich each into every (k,W+-) eigenblock ONCE, then
for many dressings w (16-vec) form the combination as a cheap linear combination
and read the omega-binned plateau ratio.

RESULT (2026-08-21): the combination is DRESSING-INDEPENDENT, = the kinematic
ratio |C^{(tt)}_{W-->W-}/C^{(tt)}_{W+->W-}|^2 (the reduced spectral functions
f_{(1,1)} and f_{(tt)} cancel).  Plateau spread across 8 dressings (unit, the
definite-(tau,taubar) cap, 6 random) SHRINKS with L -- L=16 ~0.8-2.1, L=18
0.90-1.36 (std 0.14), L=20 0.95-1.13 (std 0.06) -- all converging to 1.  So the
unit-weight ("bare") string is not special; its L=28 value 1.000(10) IS the
kinematic ratio = 1.  Justifies stating the result with no arbitrary dressing.
Run: python eth_dressing_independence.py [L]   (L=18 ~15s, L=20 ~3min)
"""
import sys, time, numpy as np
sys.path.insert(0,'.')
import eth_string_multiplets as M
from eth_string_multiplets import phi
L, r = int(sys.argv[1]) if len(sys.argv)>1 else 18, 6
t0=time.time()
ch, states, index, T, blocks = M.build_blocks(L)
fam = M.string_family(L, states, index, 1, r)
jkeys = sorted(fam)                                  # 16 (tL,tR)
ops = [M.orbit_avg(fam[k], T, L) for k in jkeys]     # orbit-averaged
print(f"L={L} r={r}: 16 ops built ({time.time()-t0:.0f}s)")
edges=np.geomspace(3e-3,0.4,7); cen=np.sqrt(edges[:-1]*edges[1:])
# precompute per-block sandwiches of each op: S[chn][k] = list over ops of Mel
sand={}
for k,b in blocks.items():
    Bp,Ep,Bm,Em=b["Bp"],b["Ep"],b["Bm"],b["Em"]
    wp=slice(len(Ep)//4,3*len(Ep)//4); wm=slice(len(Em)//4,3*len(Em)//4)
    rp=0.5*len(Ep)/(Ep[3*len(Ep)//4]-Ep[len(Ep)//4]); rm=0.5*len(Em)/(Em[3*len(Em)//4]-Em[len(Em)//4])
    d={}
    Bpe,Epe=Bp[:,wp],Ep[wp]; Bme,Eme=Bm[:,wm],Em[wm]
    d["pp"]=([ (Bpe.conj().T@(O@Bpe)) for O in ops ], Epe, Epe, rp, True)
    d["mm"]=([ (Bme.conj().T@(O@Bme)) for O in ops ], Eme, Eme, rm, True)
    d["pm"]=([ (Bpe.conj().T@(O@Bme)) for O in ops ], Epe, Eme, np.sqrt(rp*rm), False)
    sand[k]=d
print(f"  sandwiches done ({time.time()-t0:.0f}s)")
def ratio_for(w):
    acc={c:[np.zeros(len(cen)),np.zeros(len(cen))] for c in ("pp","mm","pm")}
    for k,d in sand.items():
        for c,(Mels,EA,EB,rr,sym) in d.items():
            Mel=sum(wi*Mi for wi,Mi in zip(w,Mels))
            om=np.abs(EA[:,None]-EB[None,:]); o2=np.abs(Mel)**2
            if sym:
                iu=np.triu_indices(len(EA),1); om,o2=om[iu],o2[iu]
            else: om,o2=om.ravel(),o2.ravel()
            idx=np.digitize(om,edges)-1
            for bb in range(len(cen)):
                sel=idx==bb; acc[c][0][bb]+=rr*o2[sel].sum(); acc[c][1][bb]+=sel.sum()
    s={c:acc[c][0]/np.maximum(acc[c][1],1) for c in acc}
    return (s["mm"]-s["pp"])/s["pm"]
# dressings
R1=np.exp(4j*np.pi/5); Rt=np.exp(-3j*np.pi/5)
v_tt=np.array([phi**-0.5*R1, phi**-0.5*Rt, phi**-1.5*Rt, 1.0])
TY=M.TYPES  # {(0,1,1):0,(1,0,1):1,(1,1,0):2,(1,1,1):3}
def fac(wL,wR):
    w=np.zeros(16,complex)
    for i,(tL,tR) in enumerate(jkeys): w[i]=wL[tL]*wR[tR]
    return w
rng=np.random.default_rng(3)
tests={"unit":fac(np.ones(4),np.ones(4)), "def(tt)":fac(v_tt,v_tt)}
for j in range(6): tests[f"rand{j}"]=rng.standard_normal(16)+1j*rng.standard_normal(16)
print("  dressing   "+"  ".join(f"{w:6.3f}" for w in cen)+"    plateau-mean")
means=[]
for nm,w in tests.items():
    Rr=ratio_for(w); m=np.nanmean(Rr[2:]); means.append(m)
    print(f"  {nm:9s} "+"  ".join(f"{x:6.3f}" for x in Rr)+f"     {m:.3f}")
means=np.array(means)
print(f"\n  spread across dressings (plateau means): {means.min():.3f} .. {means.max():.3f}  std {means.std():.3f}")
