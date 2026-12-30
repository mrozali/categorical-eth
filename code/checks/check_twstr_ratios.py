import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import numpy as np
D=FIB
ld=lambda L: dict(np.load(D+f'eth_twstr_figdata_L{L}.npz'))
il=lambda xq,x,y: np.interp(np.log(xq),np.log(x),y)
d24,d26=ld(24),ld(26)
def band(c,r,lo=3e-3,hi=3e-1):
    m=(c>lo)&(c<hi)&np.isfinite(r); return float(np.mean(r[m])), float(np.std(r[m])), int(m.sum())
for L,d in ((24,d24),(26,d26)):
    c=d['cen_o1']; r=d['prof_o1']/il(c,d['cen_n2'],d['prof_n2'])
    ok=np.isfinite(r)
    print(f"L={L} chiral O1/n2: band(3e-3<w<0.3) mean {band(c,r)[0]:.4f} sd {band(c,r)[1]:.4f} n={band(c,r)[2]}; omega range of finite points {c[ok].min():.2e}..{c[ok].max():.2e} ({np.log10(c[ok].max()/c[ok].min()):.2f} decades); ratio min/max over all finite points {np.nanmin(r):.3f}/{np.nanmax(r):.3f}")
gm=np.sqrt(d24['prof_n1']*il(d24['cen_n1'],d24['cen_n2'],d24['prof_n2']))
c=d24['cen_o2']; r=d24['prof_o2']/il(c,d24['cen_n1'],gm); ok=np.isfinite(r)
print(f"L=24 O2/sqrt(n1 n2): band mean {band(c,r)[0]:.4f} sd {band(c,r)[1]:.4f}; omega {c[ok].min():.2e}..{c[ok].max():.2e} ({np.log10(c[ok].max()/c[ok].min()):.2f} decades); min/max {np.nanmin(r):.3f}/{np.nanmax(r):.3f}")
# decades covered by neutral/charged profiles in panel (a)
for k in ('o1','o2','n1','n2'):
    c=d24['cen_'+k]; p=d24['prof_'+k]; ok=np.isfinite(p)
    print(f"L=24 {k}: omega {c[ok].min():.2e}..{c[ok].max():.2e} = {np.log10(c[ok].max()/c[ok].min()):.2f} decades; prof {p[ok].min():.2e}..{p[ok].max():.2e}")
# ratio of o1 to n2 over the whole omega span in 4 sub-ranges
c=d24['cen_o1']; r=d24['prof_o1']/il(c,d24['cen_n2'],d24['prof_n2'])
for lo,hi in ((1e-3,1e-2),(1e-2,1e-1),(1e-1,1),(1,10)):
    m=(c>=lo)&(c<hi)&np.isfinite(r); print(f"  chiral ratio L=24 in [{lo:g},{hi:g}): n={m.sum()} mean {np.mean(r[m]) if m.sum() else float('nan'):.3f}")
