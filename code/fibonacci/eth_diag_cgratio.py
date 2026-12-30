"""CG ratio of the (tau,taubar) component of the open string between its
W- -> W- (diagonal block) and W- -> W+ (sector-changing) channels:
  (s_mm(omega) - s_pp(omega)) / s_pm(omega)  with s_ab = sqrt(rho_a rho_b) mean|M_ab|^2
Prediction from the categorical ansatz with sector-blind (1,1) part: = |C_--/C_-+|^2,
flat in omega.  L=22-28 r=6 figdata gives 1.00(2); here r=2,3,4,6 at L=16/18.
Run from code/: python eth_diag_cgratio.py 18
"""
import sys, io, contextlib, numpy as np
sys.path.insert(0, ".")
import eth_boundary_ops as EBO
from eth_charged_string import string_arc, orbit_average
L = int(sys.argv[1]) if len(sys.argv) > 1 else 16
with contextlib.redirect_stdout(io.StringIO()):
    ch, T, ub = EBO.untwisted_blocks_full(L)
keys = sorted(ub)
def rho(E):
    n = len(E); return 0.5 * n / (E[int(.75*n)] - E[int(.25*n)])
edges = np.geomspace(3e-3, 1.0, 9)
print(f"L={L}  omega-binned (s_mm - s_pp)/s_pm  [and s_mm/s_pp]")
print("  r  | " + " ".join(f"{np.sqrt(edges[i]*edges[i+1]):7.3f}" for i in range(len(edges)-1)))
for r in (2, 3, 4, 6, 8):
    S = string_arc(L, ch.states, ch.index, 0, r).astype(complex); O = orbit_average(S, T, L)
    acc = {c: [np.zeros(len(edges)-1), np.zeros(len(edges)-1)] for c in ("pp", "mm", "pm")}
    for k in keys:
        Bp, Ep, Bm, Em = ub[k]["Bp"], ub[k]["Ep"], ub[k]["Bm"], ub[k]["Em"]
        wp = slice(int(len(Ep)/4), int(3*len(Ep)/4)); wm = slice(int(len(Em)/4), int(3*len(Em)/4))
        rp, rm = rho(Ep), rho(Em)
        for c, (BA, EA, BB, EB, rr, sym) in {"pp": (Bp[:, wp], Ep[wp], Bp[:, wp], Ep[wp], rp, True),
                                             "mm": (Bm[:, wm], Em[wm], Bm[:, wm], Em[wm], rm, True),
                                             "pm": (Bp[:, wp], Ep[wp], Bm[:, wm], Em[wm], np.sqrt(rp*rm), False)}.items():
            M = BA.conj().T @ (O @ BB); om = np.abs(EA[:, None] - EB[None, :]); o2 = np.abs(M)**2
            if sym:
                iu = np.triu_indices(len(EA), 1); om, o2 = om[iu], o2[iu]
            else:
                om, o2 = om.ravel(), o2.ravel()
            idx = np.digitize(om, edges) - 1
            for b in range(len(edges)-1):
                sel = idx == b
                acc[c][0][b] += rr * o2[sel].sum(); acc[c][1][b] += sel.sum()
    s = {c: acc[c][0] / np.maximum(acc[c][1], 1) for c in acc}
    R = (s["mm"] - s["pp"]) / s["pm"]
    print(f"  {r:>2} | " + " ".join(f"{x:+7.3f}" for x in R) + f"   mean {R.mean():+.3f}+-{R.std():.3f}   [mm/pp " + " ".join(f"{x:5.2f}" for x in s["mm"]/s["pp"]) + "]")
