"""Generate the k,-k defect blocks used for the magnitude ratios.

The checks call solve(L, out) with a fresh scratch directory. The integer
k labels the target momentum. M0 uses the conjugate periodic source.
The negative physical source momentum is due to the orientation of the
periodic shift used by momentum_basis_sparse. Both numerical shifts have
the same eigenphase. Consequently projecting the unaveraged insertion
between the two blocks gives exactly its graded average at s=0 in the
code convention. The matrix element is unchanged by every term of the sum.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.linalg as la

def herm(x):
    return (x+x.conj().T)*0.5

def get_block(L,k,cu,hu,orbits,T,H,probe,fam):
    from fib_eth_lowmem import momentum_basis_sparse, flux_labels
    from eth_string_multiplets import win
    V,ic,amp=momentum_basis_sparse(orbits,k,L,cu.D)
    E,U=la.eigh(herm((V.conj().T@(hu@V)).toarray()))
    labels,ok,_,flux=flux_labels(V,U,cu.states,L,ic,amp)
    assert ok, (k,'flux labels')
    E=E[labels<0]
    lo,hi=win(E)
    Bu=V@U[:,labels<0][:,lo:hi]
    # A random probe projected onto W1, then onto the momentum eigenspace.
    # Rank and the entire spectrum are checked against the independent
    # periodic calculation before selecting the middle half of each spectrum.
    z=np.exp(2j*np.pi*k/L)
    acc=probe
    for _ in range(1,L):
        acc=T@acc
        acc*=z.conjugate()
        acc+=probe
    G=herm(acc.conj().T@acc)
    ev,rot=la.eigh(G)
    good=ev>1e-12*ev[-1]
    assert good.sum()==len(E),(k,good.sum(),len(E))
    basis=acc@(rot[:,good]/np.sqrt(ev[good]))
    del acc
    orth=abs(basis.conj().T@basis-np.eye(len(E))).max()
    assert orth<1e-9,orth
    B=herm(basis.conj().T@(H@basis))
    Et,U=la.eigh(B)
    spec=abs(Et-E).max()
    assert spec<1e-8,(k,spec)
    Bt=basis@U[:,lo:hi]
    del basis
    sn=la.norm(T@Bt-z*Bt)/np.sqrt(hi-lo)
    hn=la.norm(H@Bt-Bt*Et[lo:hi])/np.sqrt(hi-lo)
    assert max(sn,hn)<1e-8,(k,sn,hn)
    # The insertion of a specified junction is a partial permutation.
    M=np.stack([Bt[j.row].conj().T@Bu[j.col] for j in fam])
    # Complex conjugation on the real periodic chain reverses its
    # momentum. Keeping the target fixed now gives physical transfer zero.
    M0=np.stack([Bt[j.row].conj().T@Bu[j.col].conj() for j in fam])
    e=E[lo:hi]
    assert np.diff(e).min()>1e-8
    return dict(L=L,k=k,energies=e,M=M,M0=M0,spectrum_error=spec,momentum_error=sn,H_error=hn,orth_error=orth)

def solve(L,out,verbose=False):
    from fib_syk_lib import Chain, phi, fib
    from fib_chain_L22 import build_H_sparse
    from fib_eth_lowmem import momentum_orbits
    from twisted_sparse_stats import build_sparse
    from eth_boundary_ops import insertion_family,TYPES
    t=perf_counter()
    if L % 2 or L < 12:
        raise ValueError("Use an even length of at least 12")
    ks=[k for k in range(1,L) if k!=L//2 and not (out/f'L{L}_k{k}.npz').exists()]
    if not ks:return
    cu=Chain(L)
    hu=build_H_sparse(L,1.25,cu.states)
    orbits,_=momentum_orbits(cu.states,L)
    ct,T,H=build_sparse(L,1.25)
    assert TYPES==[(0,1,1),(1,1,0),(1,1,1),(1,0,1)]
    fam=[v.tocoo() for _,v in sorted(insertion_family(L,cu,ct).items())]
    assert all(np.all(j.data==1) for j in fam)
    rng=np.random.default_rng(20261230+L)
    sz=(ct.D,fib(L+1)//L+48)
    x=rng.standard_normal(sz)+1j*rng.standard_normal(sz)
    # P1 = (T^L + T^-L + phi I)/(2+phi)
    probe=phi*x
    for F in (T,T.conj().T.tocsr()):
        y=x
        for _ in range(L):y=F@y
        probe+=y
    del x,y
    probe/=2+phi
    if verbose: print('prepared',L,sz,round(perf_counter()-t,1),flush=True)
    for k in ks:
        res=get_block(L,k,cu,hu,orbits,T,H,probe,fam)
        if verbose: print('L',L,'k',k,'N',len(res['energies']),'max spectrum diff',format(res['spectrum_error'],'.3g'),'elapsed',round(perf_counter()-t,1),flush=True)
        np.savez(out/f'L{L}_k{k}.npz',**res)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('sizes',type=int,nargs='+')
    opt=ap.parse_args()
    sys.path[:0]=[str(opt.code.resolve()/'fibonacci'),str(opt.code.resolve())]
    opt.out.mkdir(parents=True,exist_ok=True)
    for n in opt.sizes:solve(n,opt.out.resolve(),verbose=True)
