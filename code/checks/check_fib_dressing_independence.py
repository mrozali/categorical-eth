"""Dressing independence. Letter, section "Charged operators in the Fibonacci chain", subsection "Clebsch--Gordan structure", paragraph "The diagonal
term": "evaluated on eight dressings the combination (I_mm - I_pp)/I_pm converges to a common value as L grows, with a spread across dressings that falls
to 0.06 at L=20, while the individual I_ab do not."
Same pipeline as eth_dressing_independence.py (copied, because that file runs at import): 16 orbit-averaged junction
operators, sandwiched into every (k, W+-) block, omega bins geomspace(3e-3, 0.4, 7), plateau = mean over bins 2.. ,
same 8 dressings (unit, definite-(tau,taubar), 6 random with rng seed 3).
New here: besides R = (I_mm - I_pp)/I_pm the plateau means of the individual I_pp, I_mm, I_pm are printed per dressing,
and for each quantity the spread across the eight dressings: range, std, and std/mean (relative spread).  I_ab is
computed for the dressing vector w as given (not normalized) and for w/|w| (unit-norm dressing), both printed, because
the raw I_ab scale like |w|^2 and the random dressings have |w|^2 ~ 32 vs 16 for the unit one.
Usage (repository root): python code/checks/check_fib_dressing_independence.py L      (L=16 ~2 s, 18 ~25 s, 20 ~5 min and 5 GB, no stored data needed)
"""
import time
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import eth_string_multiplets as M
from eth_string_multiplets import phi
L, r = int(sys.argv[1]) if len(sys.argv) > 1 else 18, 6
t0 = time.time()
ch, states, index, T, blocks = M.build_blocks(L)
fam = M.string_family(L, states, index, 1, r)
jkeys = sorted(fam)
ops = [M.orbit_avg(fam[k], T, L) for k in jkeys]
print(f"L={L} r={r}: 16 ops built ({time.time()-t0:.0f}s)")
edges = np.geomspace(3e-3, 0.4, 7); cen = np.sqrt(edges[:-1]*edges[1:])
sand = {}
for k, b in blocks.items():
    Bp, Ep, Bm, Em = b["Bp"], b["Ep"], b["Bm"], b["Em"]
    wp = slice(len(Ep)//4, 3*len(Ep)//4); wm = slice(len(Em)//4, 3*len(Em)//4)
    rp = 0.5*len(Ep)/(Ep[3*len(Ep)//4]-Ep[len(Ep)//4]); rm = 0.5*len(Em)/(Em[3*len(Em)//4]-Em[len(Em)//4])
    d = {}
    Bpe, Epe = Bp[:, wp], Ep[wp]; Bme, Eme = Bm[:, wm], Em[wm]
    d["pp"] = ([(Bpe.conj().T@(O@Bpe)) for O in ops], Epe, Epe, rp, True)
    d["mm"] = ([(Bme.conj().T@(O@Bme)) for O in ops], Eme, Eme, rm, True)
    d["pm"] = ([(Bpe.conj().T@(O@Bme)) for O in ops], Epe, Eme, np.sqrt(rp*rm), False)
    sand[k] = d
print(f"  sandwiches done ({time.time()-t0:.0f}s)")

def spectra(w):
    acc = {c: [np.zeros(len(cen)), np.zeros(len(cen))] for c in ("pp", "mm", "pm")}
    for k, d in sand.items():
        for c, (Mels, EA, EB, rr, sym) in d.items():
            Mel = sum(wi*Mi for wi, Mi in zip(w, Mels))
            om = np.abs(EA[:, None]-EB[None, :]); o2 = np.abs(Mel)**2
            if sym:
                iu = np.triu_indices(len(EA), 1); om, o2 = om[iu], o2[iu]
            else:
                om, o2 = om.ravel(), o2.ravel()
            idx = np.digitize(om, edges)-1
            for bb in range(len(cen)):
                sel = idx == bb; acc[c][0][bb] += rr*o2[sel].sum(); acc[c][1][bb] += sel.sum()
    return {c: acc[c][0]/np.maximum(acc[c][1], 1) for c in acc}

R1 = np.exp(4j*np.pi/5); Rt = np.exp(-3j*np.pi/5)
v_tt = np.array([phi**-0.5*R1, phi**-0.5*Rt, phi**-1.5*Rt, 1.0])
def fac(wL, wR):
    w = np.zeros(16, complex)
    for i, (tL, tR) in enumerate(jkeys): w[i] = wL[tL]*wR[tR]
    return w
rng = np.random.default_rng(3)
tests = {"unit": fac(np.ones(4), np.ones(4)), "def(tt)": fac(v_tt, v_tt)}
for j in range(6): tests[f"rand{j}"] = rng.standard_normal(16)+1j*rng.standard_normal(16)

res = {}
print("\n  dressing   |w|^2    plateau means:   R=(Imm-Ipp)/Ipm      Ipp         Imm         Ipm     (raw w)   |  Ipp/|w|^2  Imm/|w|^2  Ipm/|w|^2")
for nm, w in tests.items():
    s = spectra(w)
    Rr = (s["mm"]-s["pp"])/s["pm"]
    pl = lambda x: np.nanmean(x[2:])
    n2 = float(np.vdot(w, w).real)
    res[nm] = dict(R=pl(Rr), pp=pl(s["pp"]), mm=pl(s["mm"]), pm=pl(s["pm"]), n2=n2)
    print(f"  {nm:9s} {n2:6.2f}   {res[nm]['R']:18.3f} {res[nm]['pp']:12.4e} {res[nm]['mm']:11.4e} {res[nm]['pm']:11.4e}    | "
          f"{res[nm]['pp']/n2:10.4e} {res[nm]['mm']/n2:10.4e} {res[nm]['pm']/n2:10.4e}", flush=True)

def stat(name, vals):
    v = np.array(vals)
    return f"  {name:28s} min {v.min():11.4e}  max {v.max():11.4e}  std {v.std():11.4e}  std/mean {v.std()/abs(v.mean()):7.3f}  max/min {v.max()/v.min():7.3f}"
print(f"\nSPREAD ACROSS THE EIGHT DRESSINGS, L={L} (std is the population std over the 8 plateau means, as in the original script)")
print(stat("R = (Imm-Ipp)/Ipm", [x["R"] for x in res.values()]))
print(f"    -> R range {min(x['R'] for x in res.values()):.3f} .. {max(x['R'] for x in res.values()):.3f}, std {np.std([x['R'] for x in res.values()]):.3f}")
for c in ("pp", "mm", "pm"):
    print(stat(f"I_{c} (raw w)", [x[c] for x in res.values()]))
for c in ("pp", "mm", "pm"):
    print(stat(f"I_{c} / |w|^2 (unit-norm w)", [x[c]/x["n2"] for x in res.values()]))
print(f"\nwall time {time.time()-t0:.0f} s")
