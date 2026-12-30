import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import numpy as np
D=FIB
for L in (16,22,24):
    d=np.load(D+f'eth_string_diag_L{L}_r6.npz')
    print(f"L={L}: sd2/so2  W+ = {float(d['sd2_p']/d['so2_p']):.4f} (sd2={float(d['sd2_p']):.3e}, so2={float(d['so2_p']):.3e})   W- = {float(d['sd2_m']/d['so2_m']):.4f} (sd2={float(d['sd2_m']):.3e}, so2={float(d['so2_m']):.3e})")
    for label,(q1,q2,nb,minc) in {'script 8 bins, quartile window':(0.25,0.75,8,2),'50 bins, central 80% (b8_t3 convention, min count 5)':(0.10,0.90,50,5)}.items():
        Eall=np.concatenate([d['Ep'],d['Em']]); lo,hi=np.quantile(Eall,[q1,q2]); edges=np.linspace(lo,hi,nb+1)
        mp=[];mm=[]
        for b in range(nb):
            res=[]
            for E,x in ((d['Ep'],d['dp']),(d['Em'],d['dm'])):
                s=(E>=edges[b])&(E<edges[b+1]); res.append((x[s].mean() if s.sum()>=minc else np.nan))
            mp.append(res[0]);mm.append(res[1])
        mp=np.array(mp);mm=np.array(mm); ok=np.isfinite(mp)&np.isfinite(mm)
        diff=(mm-mp)[ok]; rng=np.ptp(np.concatenate([mp[ok],mm[ok]]))
        print(f"   {label}: max|W- - W+| = {np.max(abs(diff)):.2e}, max as % of binned-curve range = {100*np.max(abs(diff))/rng:.3f}%, nbins used {ok.sum()}, signs of diff: {''.join('+' if x>0 else '-' for x in diff)}")
