"""Finite-chain check of (S52) and the paragraph after (S53).

Use the same string away from the seam in the periodic and twisted chains.
The W_minus minus W_1 difference isolates the charged diagonal, while the
W_minus minus W_plus difference tests the sector dependence of the total
average. The periodic calculation through L = 20 is in check_clcg.py.
"""
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp

code=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(code), str(code/'fibonacci')]
from repo_paths import workdir
from fib_syk_lib import Chain, phi
from fib_chain_L22 import build_Wtau
from eth_charged_string import string_arc
from twisted_sparse_stats import build_sparse


def average(P,O):
    return P.multiply(O.T).sum().real / P.diagonal().sum().real


def measure(L):
    u=Chain(L)
    W=build_Wtau(L,u.states,verbose=False)
    plus=(W+sp.eye(u.D)/phi)/np.sqrt(5.)
    minus=sp.eye(u.D)-plus
    tw,T,_=build_sparse(L,1.25)
    rotation=sp.csr_matrix(T)**L
    one=(rotation+rotation.getH()+sp.eye(tw.D)*phi)/(2+phi)
    probe=np.random.default_rng(231).normal(size=(tw.D,4))
    residual=np.linalg.norm(one@(one@probe)-one@probe)/np.linalg.norm(probe)
    assert residual<1e-9 and abs(one.diagonal().sum()-minus.diagonal().sum())<1e-8
    for ell in (7,8,10,12):
        if ell>L-2: continue
        ou=string_arc(L,u.states,u.index,1,ell)
        ot=string_arc(L+1,tw.states,tw.index,1,ell)
        m=average(minus,ou)
        scale=phi**(2*(L-ell))
        charged=scale*(m-average(one,ot))
        periodic=scale*(m-average(plus,ou))
        print(f"L={L} ell={ell} scaled differences W- minus W1 {charged:.9f} W- minus W+ {periodic:.9f}")
        if ell==8 and L in (10,16):
            ref={10:(.379379,.613501),16:(.379388,.613582)}[L]
            np.testing.assert_allclose((charged,periodic),ref,rtol=0,atol=5e-7)
        if L==16 and ell==12:
            assert abs(charged-phi**-2)<1e-4 and abs(periodic-phi**-1)<1e-4


if __name__=="__main__":
    workdir()
    for L in (10,12,14,16):
        measure(L)
    print(f"Even-length limits in (S53) and the next paragraph: {phi**-2:.9f} and {phi**-1:.9f}")
