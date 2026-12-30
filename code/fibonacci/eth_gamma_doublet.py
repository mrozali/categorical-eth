"""Compute direct magnitude ratios and blockwise Hoyt predictions.

Input: numerical blocks from eth_doublet_blocks.py. No diagonal pairs.
Statistical convention: RMS normalize within each chosen sample, then pool
the magnitudes with equal weight per matrix element. The predicted pooled
ratio uses the mean magnitude of each RMS-normalized cell. For a sensitivity
check delete a k,-k pair together. The chain has no disorder ensemble.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from scipy.special import ellipe
from scipy.linalg import norm

phi=(1+5**.5)/2
r=np.exp(.8j*np.pi)
t=np.exp(-.6j*np.pi)
a=1/phi
b=phi**-.5
# Caps following (S43), arranged by columns in junction order.
F=np.array([[b*r,b*t,b*a*t,1],[a*a*(r**2).conjugate(),a*a,1,a*b*r**2],
            [b,b,-b,1],[b*r**2,b*r,-b*r,1]],complex).T
F/=norm(F,axis=0)
FR=F  # also used by check_doublet_omega0.py
Q=np.array([[0,0,0,r/b],[a/t,0,1,0],[a*a*r*r,a,a*a,0],[a*b/r,a*b/t,a*b*r*r,0]])
G=np.array([[0,t,0,0],[t,0,0,0],[0,0,-a,b*t.conjugate()],[0,0,b*t.conjugate(),a*r.conjugate()]])
lam=np.array([r.conjugate(),-1,t,-1])
s=np.exp(.5j*np.angle(lam))
assert norm(F.conj().T@Q-np.diag([1,1,r,r.conjugate()])@F.conj().T)<1e-13
assert norm(G@F.conj()-F*lam)<1e-13
c=np.linalg.solve(F,np.ones(4))
c[2:]=0
dress=F@c

def gamma(q):
    return np.pi/2*(1+q*q)/ellipe(1-q*q)**2

def q_of(z):
    # antiunitary-real gauges, zero-mean second moments as in the work
    r2=np.mean(abs(z)**2)
    p=abs(np.mean(z*z))
    return np.sqrt(max(r2-p,0)/(r2+p))

def q_gram(S,coeff,phase=s):
    gram=S.conj()@S.T/S.shape[1]
    C=(phase.conj()[:,None]*gram*phase[None,:]).real
    d=coeff*phase.conj()
    B=np.stack([d.real,d.imag])
    lo,hi=np.linalg.eigvalsh(B@C@B.T)
    return np.sqrt(max(0,lo)/hi)

def cell_masks(om,rows,ne=5,nw=7):
    ie=np.clip(np.digitize(rows,np.linspace(rows.min(),rows.max()+1,ne+1))-1,0,ne-1)
    iw=np.clip(np.digitize(om,np.quantile(om,np.linspace(0,1,nw+1)))-1,0,nw-1)
    for i in range(ne*nw):
        take=(ie*nw+iw)==i
        if take.sum()>60:yield take

def analyze_block(input_path,channel):
    with np.load(input_path) as arr:
        L=int(arr['L']); k=int(arr['k'])
        e=arr['energies']; om=abs(e[:,None]-e[None,:]); keep=om>1e-8
        residual=max(float(arr[name]) for name in ('momentum_error','H_error','spectrum_error','orth_error'))
        M=arr[channel][:,keep]
    rows=np.nonzero(keep)[0]; om=om[keep]
    S=F.T@M
    assert norm(c@S-dress@M)<1e-11*norm(dress@M)
    # In an antiunitary-invariant basis conj(S_i)=lam_i S_i, hence
    # s_i S_i is real. Recover the phase common to all four caps separately
    # at each pair of eigenstates, without changing any modulus.
    rays=s[:,None]*S
    ref=rays[np.argmax(abs(rays),axis=0),np.arange(len(om))]
    aligned=rays*np.exp(-1j*np.angle(ref))
    phase_err=norm(aligned.imag)/norm(aligned)
    assert phase_err<1e-7,(L,k,phase_err)
    A=aligned.real*s[:,None].conj()
    z=c@A
    q=q_of(z)
    assert abs(q-q_gram(S,c))<1e-8
    assert norm(abs(z)-abs(dress@M))/norm(z)<1e-7
    # Use the unrotated matrix elements for the measurement. A common
    # elementwise phase cancels from |Z|. Only the covariance needs the
    # antiunitary gauge. In particular the checks also work in a complex basis.
    X=np.stack([dress@M,S[0],S[1]])
    Z=np.stack([z,A[0],A[1]])
    protocols={f'omega<{v}':[om<v] for v in (.05,.1,.15,.2)}
    protocols['cells5x7']=list(cell_masks(om,rows))
    protocols['cells10x14']=list(cell_masks(om,rows,10,14))
    records=[]
    for name,masks in protocols.items():
        if not masks:continue
        sums=np.zeros(3); n=0; pred=0.; sec=0.; pseudo=0j; ncell=0
        for mask in masks:
            Y=X[:,mask]; m=Y.shape[1]
            if not m:continue
            Y/=np.sqrt(np.mean(abs(Y)**2,axis=1))[:,None]
            aligned_cell=Z[0,mask]
            aligned_cell/=np.sqrt(np.mean(abs(aligned_cell)**2))
            qcell=q_of(aligned_cell)
            pred+=m/np.sqrt(gamma(qcell))
            sums+=abs(Y).sum(axis=1)
            sec+=np.sum(abs(Y[0])**2)
            pseudo+=np.sum(aligned_cell**2)
            n+=m; ncell+=1
        if not n:continue
        qk=np.sqrt(max(0,sec-abs(pseudo))/(sec+abs(pseudo)))
        records.append(dict(L=L,k=k,protocol=name,n=n,cells=ncell,p_over_2pi=((2*k+L//2)%L-L//2)/L if channel=='M' else 0.,
                       q=qk,Gamma_q=gamma(qk),q_full=q,Gamma_q_full=gamma(q),Gamma_pred=(n/pred)**2,
                       **dict(zip(['Gamma','cap1','cap2'],(n/sums)**2))))
    return records, residual, phase_err, q

def pool(group):
    w=np.array([x['n'] for x in group],float)
    w/=w.sum()
    ave=lambda key: (w@(np.array([x[key] for x in group])**-.5))**-2
    g,g1,g2,pr=map(ave,['Gamma','cap1','cap2','Gamma_pred'])
    return np.array([g,g1,g2,(g1+g2)/2-g,pr])

def summarize(group):
    L=group[0]['L']
    assert len(group)==L-2
    vals=pool(group)
    jack=np.array([pool([x for x in group if x['k'] not in (j,L-j)]) for j in range(1,L//2)])
    err=np.sqrt((len(jack)-1)*np.var(jack,axis=0))
    row=dict(L=L,protocol=group[0]['protocol'],elements=sum(x['n'] for x in group),
             cells=sum(x['cells'] for x in group),q_min=min(x['q'] for x in group),q_max=max(x['q'] for x in group))
    row['mean_Gamma_q_full']=np.mean([x['Gamma_q_full'] for x in group])
    for key,value,se in zip(['Gamma','cap1','cap2','gap','Gamma_pred'],vals,err):
        row[key]=value;row[key+'_jk']=se
    return row

def save(path,rows):
    with open(path,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)


def analyze(src,L,channel):
    blocks,qs=[],[]
    for k in range(1,L):
        if k==L//2: continue
        rec, err, phase_err, q = analyze_block(src/f'L{L}_k{k}.npz',channel)
        if err>1e-8 or phase_err>1e-7:
            raise ValueError((L,k,err,phase_err))
        blocks.extend(rec)
        qs.append(q)
    sums=[]
    for name in dict.fromkeys(x['protocol'] for x in blocks):
        group=[x for x in blocks if x['protocol']==name]
        if len(group)==L-2:
            sums.append(summarize(group))
    return blocks,sums,np.asarray(qs)


def main(mode='both'):
    import sys
    from tempfile import TemporaryDirectory
    code=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(code),str(code/'fibonacci')]
    from eth_doublet_blocks import solve
    from repo_paths import workdir
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sizes',type=int,nargs='*',default=[16,18,20])
    ap.add_argument('--out',type=Path,help='write per-momentum and pooled results in CSV format')
    opt=ap.parse_args()
    dest=opt.out.resolve() if opt.out else None
    if dest: dest.mkdir(exist_ok=True,parents=True)
    workdir()
    for L in opt.sizes:
        with TemporaryDirectory() as tmp:
            src=Path(tmp)
            import contextlib, io
            # Omit the machine-dependent timing printed by the Hamiltonian builder.
            with contextlib.redirect_stdout(io.StringIO()):
                solve(L,src)
            for channel,name in [('M','opposite'),('M0','matched')]:
                if mode=='direct' and channel=='M0': continue
                blocks,sums,qs=analyze(src,L,channel)
                if dest:
                    save(dest/f'{name}_L{L}_blocks.csv',blocks)
                    save(dest/f'{name}_L{L}_summary.csv',sums)
                if mode!='direct':
                    print(f"L={L} {name} pairs={len(qs)} full-block q={min(qs):.6f} to {max(qs):.6f} mean Gamma(q)={np.mean(gamma(qs)):.6f}")
                if mode!='covariance' or channel=='M':
                    for row in sums:
                        if not row['protocol'].startswith('cells'): continue
                        print(f"L={L} {name} {row['protocol']} N={row['elements']} Gamma={row['Gamma']:.6f} cap1={row['cap1']:.6f} cap2={row['cap2']:.6f} gap={row['gap']:.6f}")
                    if not any(row['protocol']=='cells5x7' for row in sums):
                        print(f"L={L} {name} insufficient entries for 5 x 7 binning")


if __name__=='__main__':
    main()
