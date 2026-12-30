"""FS tail: PHYSICAL V vs RANDOM GOE V on the chain's own block spectra, vs pure GOE
(L=20, W-, D~547). NORMALIZATION LESSON: y = g / median(g) PER BLOCK (= Sierant's global
x=chi/N up to a constant). Dividing instead by a profile-smoothed local scale gbar_n
(as eth_fidelity_susceptibility.py does for x) DIVIDES OUT the smallest-gap fluctuation
and fakes a ~3.6 tail exponent -- that estimator must NOT be used for the tail.
RESULT (L=20, W-): physical 2.05(5), random-V-on-chain-spectra 2.02(2), pure GOE 2.02(3),
Sierant analytic 2.00; P(y>20) = 0.031 / 0.025 / 0.024 / 0.0228.
Run from code/: python eth_fs_randomV.py
"""
import sys, io, contextlib, numpy as np
import eth_boundary_ops as EBO, eth_fidelity_susceptibility as F
rng = np.random.default_rng(21)
def stats(y, name):
    xm=np.quantile(y,0.9); t=y[y>xm]; al=len(t)/np.sum(np.log(t/xm))
    print(f"  {name:>40}: n={len(y):6d}  P(y>5)={np.mean(y>5):.4f}  P(y>20)={np.mean(y>20):.5f}  tail exp={1+al:.2f}({al/np.sqrt(len(t)):.2f})")
def fs_of(E, M):
    dE=E[:,None]-E[None,:]; np.fill_diagonal(dE,np.inf)
    return (np.abs(M)**2/dE**2).sum(axis=1)
print("  analytic Sierant GOE (y=x/median): P(y>5)=0.0974  P(y>20)=0.02278  tail exp=2.00")
for L in (20,):
    Vu=F.nnn_untwisted(L)
    with contextlib.redirect_stdout(io.StringIO()):
        _,_,ub=EBO.untwisted_blocks_full(L)
    gp, gr, gr_ens = [], [], []
    for k,b in sorted(ub.items()):
        B,E=b['Bm'],b['Em']; n=len(E); lo,hi=int(.25*n),int(.75*n)
        # physical
        M=B.conj().T@(Vu@B); g=fs_of(E,M); gp.append(g[lo:hi]/np.median(g[lo:hi]))
        # random GOE V on the SAME spectrum (several realizations)
        for _ in range(5):
            Z=rng.standard_normal((n,n)); Z=(Z+Z.T)/np.sqrt(2)
            g=fs_of(E,Z); gr.append(g[lo:hi]/np.median(g[lo:hi]))
        # pure GOE spectrum + random V at the same N (matched finite-N reference)
        for _ in range(2):
            H=rng.standard_normal((n,n)); H=(H+H.T)/np.sqrt(2*n); Eg=np.linalg.eigvalsh(H)
            Z=rng.standard_normal((n,n)); Z=(Z+Z.T)/np.sqrt(2)
            g=fs_of(Eg,Z); gr_ens.append(g[lo:hi]/np.median(g[lo:hi]))
    print(f"\n===== L={L}, W- blocks (D~{int(np.mean([len(b['Em']) for b in ub.values()]))}) =====")
    stats(np.concatenate(gp), "PHYSICAL V on chain spectra")
    stats(np.concatenate(gr), "RANDOM GOE V on chain spectra")
    stats(np.concatenate(gr_ens), "random V on GOE spectra (same N)")
