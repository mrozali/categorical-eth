import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import numpy as np, glob, re, sys
D=FIB
# At L >= 22 the stored om/o2 lists of the bank files are random subsamples capped at 200000 pairs per block
# (eth_lib.block_record max_pairs), drawn independently for the two banks, so they cannot be compared element by element.
for L in (14,16,18,20):
    try:
        u=np.load(D+f'eth_untw_L{L}_lam1.25.npz',allow_pickle=True); t=np.load(D+f'eth_tw_L{L}_lam1.25.npz',allow_pickle=True)
    except Exception as e:
        print(L,'missing',e); continue
    ub=sorted({k.split('|')[0] for k in u.files if k.endswith('|E') and k.split('|')[0].endswith('W-')})
    tb=sorted({k.split('|')[0] for k in t.files if k.endswith('|E') and k.startswith('s1')})
    worst={}
    for b in tb:
        Et=np.sort(t[b+'|E']); best=None;bd=1e9
        for a in ub:
            Eu=np.sort(u[a+'|E'])
            if len(Eu)==len(Et):
                d=np.max(abs(Eu-Et))
                if d<bd: bd,best=d,a
        if best is None or bd>1e-8: continue
        worst['nmatched']=worst.get('nmatched',0)+1
        worst['E']=max(worst.get('E',0),bd)
        for o in ('eps','c2','j'):
            for q in ('diag','om','o2'):
                x=t[f'{b}|{o}|{q}']; y=u[f'{best}|{o}|{q}']
                if q=='diag': x=np.abs(x);y=np.abs(y)
                k=f'{o}|{q}'
                if x.shape==y.shape: worst[k]=max(worst.get(k,0),np.max(abs(x-y)))
                else: worst[k]=np.nan
    print('L',L,'blocks',len(tb),{k:float(f'{v:.1e}') for k,v in worst.items()})
