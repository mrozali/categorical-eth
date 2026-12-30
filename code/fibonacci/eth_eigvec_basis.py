"""Is the integrable point REALLY blind? Two finer tests, W- sector, L=18.
(a) LINK basis: PR and kurtosis of eigenvector components in the computational
    (link) basis restricted to the eigenvector's support (real eigvecs Re/Im psi_k).
(b) IPR DISTRIBUTION in the resolved real basis: std/mean of per-eigenvector PR,
    and the 5th/95th percentiles -> GOE prediction: PR/D ~ 1/3 with relative width
    ~ sqrt(... ) small; integrable could be broad/bimodal even with the same mean.
(c) far tail of scaled components x=D c^2: P(x>10) -> PT gives 2*Q(sqrt(10)) = .00157."""
import sys, io, contextlib, numpy as np
import eth_boundary_ops as EBO
from fib_chain_L22 import momentum_orbits, momentum_basis, wtau_split, build_Wtau
from fib_syk_lib import Chain
from scipy.special import erfc
L=18
def run(lam):
    EBO.LAMBDA=lam
    with contextlib.redirect_stdout(io.StringIO()):
        ch,T,ub=EBO.untwisted_blocks_full(L)
    W=build_Wtau(L,ch.states,verbose=False); orbits,_=momentum_orbits(ch.states,L)
    pr_res, pr_link, sc_res, sc_link = [],[],[],[]
    for k in sorted(ub):
        if k>L-k: continue
        B,E=ub[k]["Bm"],ub[k]["Em"]
        Vk=momentum_basis(orbits,k,L,ch.D); Vk=Vk.toarray() if hasattr(Vk,'toarray') else np.asarray(Vk)
        _,Vm=wtau_split(Vk,W.astype(complex)); Vm=Vm.toarray() if hasattr(Vm,'toarray') else np.asarray(Vm)
        R=np.concatenate([Vm.real,Vm.imag],axis=1); U_,S_,_=np.linalg.svd(R,full_matrices=False)
        Qr=U_[:,:int((S_>1e-8*S_[0]).sum())]
        lo,hi=int(.25*len(E)),int(.75*len(E))
        for n in range(lo,hi):
            psi=B[:,n]
            for vec in (psi.real,psi.imag):
                nv=np.linalg.norm(vec)
                if nv<1e-8: continue
                vec=vec/nv
                # resolved basis
                c=Qr.T@vec; c/=np.linalg.norm(c); p=c**2; Dr=len(c)
                pr_res.append(1/(p**2).sum()/Dr); sc_res.append(p*Dr)
                # link basis on the support
                pl=vec**2; supp=pl>1e-14; Dl=supp.sum(); pl=pl[supp]; pl/=pl.sum()
                pr_link.append(1/(pl**2).sum()/Dl); sc_link.append(pl*Dl)
    out={}
    for name,pr,sc in (("resolved",pr_res,sc_res),("link",pr_link,sc_link)):
        pr=np.array(pr); sc=np.concatenate(sc)
        out[name]=dict(PR=pr.mean(), PRstd=pr.std()/pr.mean(), PR5=np.percentile(pr,5), PR95=np.percentile(pr,95),
                       kurt=(sc**2).mean()/sc.mean()**2, tail10=np.mean(sc>10))
    return out
pt_tail = erfc(np.sqrt(10/2))  # P(x>10) for chi^2_1 = erfc(sqrt(5))
print(f"PT predictions: PR/D=0.333, kurt=3, P(x>10)={pt_tail:.5f}\n")
for lam in (0.0, 1.25):
    o=run(lam)
    for b in ("resolved","link"):
        d=o[b]
        print(f"lam={lam:4.2f} {b:>8} basis: PR/D={d['PR']:.3f} (rel.std {d['PRstd']:.3f}, 5-95% {d['PR5']:.3f}-{d['PR95']:.3f})  kurt={d['kurt']:.3f}  P(x>10)={d['tail10']:.5f}")
