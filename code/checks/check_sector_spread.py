import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import re,collections
A=FIB+'eth_analysis.md'
obs=None; rows=collections.defaultdict(dict)
for ln in open(A):
    m=re.match(r'## observable (\w+)',ln)
    if m: obs=m.group(1); continue
    if ln.startswith('|') and obs and 'lam0' not in ln:
        c=[x.strip() for x in ln.strip().strip('|').split('|')]
        if c[0] in ('family','---'): continue
        try:
            fam,L=c[0],int(c[1]); sd=float(c[2].split('+-')[0]); gam=float(c[3].split('+-')[0]); sdsq=float(c[5])
        except: continue
        rows[(obs,L)][fam]=(sd,gam,sdsq)
for ob in ('eps','c2','j'):
    print(ob)
    for L in sorted({k[1] for k in rows if k[0]==ob}):
        d=rows[(ob,L)]
        if len(d)<2: continue
        v=[x[2] for x in d.values()]; g=[x[1] for x in d.values()]; r=[x[0] for x in d.values()]
        print(f"  L={L}: sectors {len(d)}  Sigma_d*sqrt(Db) spread (max-min) {max(v)-min(v):.3f} (rel {100*(max(v)-min(v))/(sum(v)/len(v)):.1f}%)  | Gamma spread {max(g)-min(g):.3f} | Sd2/Sod2 spread {max(r)-min(r):.3f}")
