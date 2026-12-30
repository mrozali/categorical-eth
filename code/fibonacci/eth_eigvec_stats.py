"""Porter-Thomas eigenvector statistics + lambda sweep, W- sector (paper sec 3,
"Eigenvector statistics and the onset of chaos", tab:sweep).

CONSTRUCTION (the one that passes the acceptance test <r>: Poisson .39 at lam=0,
GOE .53 at 1.25): take the VALIDATED complex blocks from
eth_boundary_ops.untwisted_blocks_full; H is real in the link basis and
T-invariant, so psi_{L-k} = conj(psi_k) with the same E; Re psi_k and Im psi_k are
real eigenvectors; measure their components in the REAL parity-resolved basis of
the (k,L-k) pair's W- subspace (orthonormalized span{Re V_k, Im V_k} ∩ W-).
FAILED ATTEMPTS (recorded so they are not repeated): (i) components in the
COMPLEX momentum basis -> spurious GUE values (kurt 2, PR/D 1/2) at ALL lambda
(basis artifact); (ii) a DIAGONAL "real gauge" within one k block -> does not
exist (CRT = parity*K maps k -> -k), scrambles H, gives fake perfect-GOE numbers
even at lam=0 (caught by <r>=.53 at the integrable point).
RESULT: PR/D .335-.341, kurt 2.97-3.00, P(x<.01) .080-.082 (PT .0797) at EVERY
lambda incl. 0 -- component statistics are blind to integrability in the
resolved basis (golden-chain conserved quantities not diagonal in momentum x W);
<r> .379/.389 -> .530/.528; FS rises 1e4 and moves already at lam=.02.
Run from code/: python eth_eigvec_stats.py
"""
import sys, io, contextlib, numpy as np, scipy.linalg as la
import eth_boundary_ops as EBO
from fib_chain_L22 import momentum_orbits, momentum_basis, wtau_split, build_Wtau
from fib_syk_lib import Chain
def r_ratio(E):
    d=np.diff(np.sort(E)); d=d[d>1e-12]; return (np.minimum(d[1:],d[:-1])/np.maximum(d[1:],d[:-1])).mean()
def run(L, lam):
    EBO.LAMBDA=lam
    with contextlib.redirect_stdout(io.StringIO()):
        ch,T,ub = EBO.untwisted_blocks_full(L)
    W = build_Wtau(L, ch.states, verbose=False)
    orbits,_ = momentum_orbits(ch.states, L)
    kurts, prs, rs, pooled = [], [], [], []
    for k in sorted(ub):
        if k > L-k: continue                    # each pair once
        B,E = ub[k]["Bm"], ub[k]["Em"]          # W- sector, complex eigvecs (full space)
        rs.append(r_ratio(E))
        # real parity-resolved basis of the pair's W- subspace:
        Vk = momentum_basis(orbits,k,L,ch.D); Vk = Vk.toarray() if hasattr(Vk,'toarray') else np.asarray(Vk)
        Vp,Vm = wtau_split(Vk, W.astype(complex))           # complex W- basis of block k
        Vm = Vm.toarray() if hasattr(Vm,'toarray') else np.asarray(Vm)
        R = np.concatenate([Vm.real, Vm.imag], axis=1)      # real span of {Vm, conj Vm}
        Qr,_ = np.linalg.qr(R); 
        # keep rank
        sv = np.linalg.svd(R, compute_uv=False); rank=int((sv>1e-8*sv[0]).sum()); 
        U_,S_,Vt_ = np.linalg.svd(R, full_matrices=False); Qr = U_[:, :rank]
        # real eigenvectors of the pair: u=Re psi, v=Im psi, normalized
        lo,hi = int(.25*len(E)), int(.75*len(E))
        for n in range(lo,hi):
            psi = B[:,n]
            for vec in (psi.real, psi.imag):
                nv = np.linalg.norm(vec)
                if nv < 1e-8: continue
                vec = vec/nv
                c = Qr.T @ vec                               # components in real resolved basis
                c = c/np.linalg.norm(c)
                p = c**2; pooled.append(p*len(c)); prs.append(1/(p**2).sum()/len(c))
    sc = np.concatenate(pooled)
    return np.mean(rs), np.mean(prs), (sc**2).mean()/sc.mean()**2, np.mean(sc<0.01), rank
for L in (16,18):
    print(f"\nL={L}:  lambda   <r>    PR/D   kurt   P(x<.01)   (basis rank)")
    for lam in (0.0, 0.02, 0.1, 0.35, 0.8, 1.25):
        r,pr,ku,pt,rk = run(L,lam)
        print(f"        {lam:5.2f}  {r:.3f}  {pr:.3f}  {ku:.3f}  {pt:.4f}     {rk}")
    print("        (GOE <r>=.531 PR/D=.333 kurt=3 PT=.0797; Poisson <r>=.386)")
