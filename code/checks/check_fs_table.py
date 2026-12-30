"""Rebuild tab:fs (fidelity susceptibility, W_- sector) of the note under ONE block convention.
Blocks k=1..ceil(L/2)-1 each once, W_- sector, central half int(.25n):int(.75n) of each block.
Sources: the block files of data/fibonacci/fs_rerun/ (L=16..22) and data/fibonacci/fsrun/ (L=24).
Prints the rows of the table and compares them with the rows of tab:fs of the note (section "Chaos in every sector", subsection "Eigenvector analysis",
subsubsection "Fidelity susceptibility").  Usage: python code/checks/check_fs_table.py"""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import os, glob, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
MY=FIB+'fs_rerun/'
CL=FIB+'fsrun/'
SRC={16:MY,18:MY,20:MY,22:MY,24:CL}
LS=[16,18,20,22,24]
NOTE={16:('100','0.19','1.4e3','---','---','---'),18:('232','0.22','4.1e3','---','---','---'),
      20:('547','0.26','1.2e4','2.05(7)','2.08(7)','0.031'),22:('1302','0.31','3.3e4','2.06(4)','2.05(4)','0.023'),
      24:('3125','0.35','8.4e4','2.05(3)','2.07(3)','0.024')}   # rows of tab:fs of the note
def kset(L): return range(1,-(-L//2))   # 1..ceil(L/2)-1
def load(L,lam):
    B=[]
    for k in kset(L):
        z=np.load(f"{SRC[L]}eth_fs_L{L}_lam{lam}_k{k}.npz"); n=int(z['m_n'])
        g=z['m_g_full'][int(.25*n):int(.75*n)]
        assert np.allclose(g,z['m_g_win'],rtol=0,atol=0) or np.allclose(g,z['m_g_win'],rtol=1e-12)
        B.append(dict(k=k,n=n,g=g,E=z['m_E_full']))
    return B
def hill(y,q=0.9):
    xm=np.quantile(y,q); t=y[y>xm]; a=len(t)/np.sum(np.log(t/xm)); return 1+a,a/np.sqrt(len(t))
def rand_y(B,rng):
    out=[]
    for b in B:
        E=b['E']; n=len(E); dE=E[:,None]-E[None,:]; np.fill_diagonal(dE,np.inf)
        Z=rng.standard_normal((n,n)); Z=(Z+Z.T)/np.sqrt(2)
        g=(Z**2/dE**2).sum(axis=1)[int(.25*n):int(.75*n)]; out.append(g/np.median(g))
    return np.concatenate(out)
def sci(x): 
    m,e=f"{x:.1e}".split('e'); return f"{m}e{int(e)}"
def tex(x):
    m,e=f"{x:.1e}".split('e'); return f"$%s\\times10^{{%d}}$"%(m,int(e))
def tl(t,d=2): 
    return f"{t[0]:.{d}f}({int(round(t[1]*10**d))})"
def main():
    SEEDS=[20261110]+list(range(20261111,20261116))
    C={L:load(L,'1.25') for L in LS}; I={L:load(L,'0.0') for L in LS}
    R={s:{} for s in SEEDS}
    for s in SEEDS:
        rng=np.random.default_rng(s)
        for L in LS: R[s][L]=rand_y(C[L],rng)
    res={}
    for L in LS:
        n=[b['n'] for b in C[L]]
        gc=np.concatenate([b['g'] for b in C[L]]); gi=np.concatenate([b['g'] for b in I[L]])
        y=np.concatenate([b['g']/np.median(b['g']) for b in C[L]])
        r=dict(nb=len(n),dmean=np.mean(n),dmed=np.median(n),gi=np.median(gi),gc=np.median(gc),
               tp=hill(y),P20=np.mean(y>20),gD=np.median(gc)/np.mean(n),
               tr=hill(R[SEEDS[0]][L]),trs=[hill(R[s][L]) for s in SEEDS[1:]],ntail=int((y>np.quantile(y,.9)).sum()))
        res[L]=r
    lines=[]
    P=lambda s: lines.append(s)
    P("Single convention: W_-, blocks k=1..ceil(L/2)-1 once, central half of each block.")
    P("L | #blocks | D_b mean (median) | med g int | med g chaotic | tail phys | tail random (seed 20261110) | P(y>20) phys | g/D_b")
    for L in LS:
        r=res[L]
        P(f"{L} | {r['nb']} | {r['dmean']:.1f} ({r['dmed']:.0f}) | {r['gi']:.4f} | {r['gc']:.4e} | {tl(r['tp'],3)} | {tl(r['tr'],3)} | {r['P20']:.4f} | {r['gD']:.2f}")
    P("\nRandom-V exponent, seeds 20261110..20261115 (exponent 1+alpha):")
    for L in LS:
        r=res[L]; v=np.array([r['tr'][0]]+[t[0] for t in r['trs']])
        P(f"L={L}: "+" ".join(f"{x:.3f}" for x in v)+f" | mean {v.mean():.3f} sd {v.std(ddof=1):.3f} min {v.min():.3f} max {v.max():.3f} | typical hill err {r['tr'][1]:.3f}")
    P("\nLaTeX body rows (size, block dim, med g int, med g chaotic, tail phys, tail random, P(x>20) phys):")
    for L in LS:
        r=res[L]
        P(f"{L} & {int(round(r['dmean']))} & {r['gi']:.2f} & {tex(r['gc'])} & ${tl(r['tp'])}$ & ${tl(r['tr'])}$ & ${r['P20']:.3f}$\\\\")
    P("\nRows of tab:fs of the note (block dimension, median g integrable, median g chaotic, tail physical V, tail random V, P(x>20)):")
    for L in LS:
        r=res[L]; P(f"L={L}: note D={NOTE[L][0]} g_int={NOTE[L][1]} g_ch={NOTE[L][2]} tp={NOTE[L][3]} tr={NOTE[L][4]} P20={NOTE[L][5]}")
    same=True
    for L in LS:
        r=res[L]; n=NOTE[L]
        gen=(str(int(round(r['dmean']))), f"{r['gi']:.2f}", tex(r['gc']).replace('{','').replace('}','').replace('$',''), tl(r['tp']) if L>=20 else '---', tl(r['tr']) if L>=20 else '---', f"{r['P20']:.3f}" if L>=20 else '---')
        ref=(n[0], n[1], '%s\\times10^%d'%(n[2].split('e')[0], int(n[2].split('e')[1])), n[3], n[4], n[5])
        same = same and gen==ref
    P(f"Comparison: all five rows reproduced at the printed precision: {same}")
    out="\n".join(lines); print(out); return out
if __name__=='__main__': main()
