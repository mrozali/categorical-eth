"""
Categorical Wigner-Eckart demonstration (eq. wecharged): at fixed net charge
nu, the entropy-weighted spectral functions f^2_{Wa->Wb}(omega) in different
sector-changing channels are PROPORTIONAL -- ratio flat in omega, equal to a
pure Clebsch-Gordan constant |C^nu_{a->b}|^2 / |C^nu_{a'->b'}|^2.

All channels are computed dense at a single matched L (untwisted ring L, twisted
defect chain M=L+1, seam L->L+1), one binning, so the ratios are apples-to-apples:

  charge (tau,taubar):  pm   = W+->W-   (untwisted charged string)
                        o1   = W2->W3   (twisted string)
                        seam = W+->W1   (seam/defect creation, the third leg)
  charge (tau,1):       t1   = W3->W1   (twisted string, pure chiral)
  charge (1,taubar):    tb   = W2->W1   (twisted string, pure chiral, CRT of t1)
  neutral (1,1):        n1,n2,n3 = Wi->Wi

Writes eth_we_demo_L{L}.npz with cen_/prof_/rho_ per channel.

Run: python eth_we_demo.py [L]
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import os
import sys
import time
import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "..", "exploration"),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.dirname(os.path.abspath(__file__))):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,   # noqa
                              insertion_family, graded_averages, win)
from eth_string_multiplets import orbit_avg                                 # noqa
from eth_charged_string import string_arc                                   # noqa
from eth_twisted_string import twisted_graded                               # noqa

RES = {1: 0, 2: 2, 3: 3}          # twisted sector -> character residue m mod 5


def binned(om, o2, rho_bar, nb=28, minN=40):
    om = np.concatenate(om); o2 = np.concatenate(o2)
    pos = om > 0
    om, o2 = om[pos], o2[pos]
    edges = np.geomspace(om.min(), om.max() * 1.001, nb + 1)
    idx = np.digitize(om, edges) - 1
    cen, prof = [], []
    for b in range(nb):
        sel = idx == b
        if sel.sum() < minN:
            continue
        cen.append(np.sqrt(edges[b] * edges[b + 1]))
        prof.append(rho_bar * float(np.mean(o2[sel])))
    return np.array(cen), np.array(prof)


def measure(Bs, Es, Bt, Et, O):
    """rectangular sandwich Bt^dag O Bs, central 50% window -> (om, o2, rho)."""
    ls, hs = win(Es); lt, ht = win(Et)
    M = (Bt.conj().T @ (O @ Bs))[lt:ht, ls:hs]
    om = np.abs(Et[lt:ht, None] - Es[None, ls:hs]).ravel()
    o2 = np.abs(M).ravel() ** 2
    rho = np.sqrt(((hs - ls) / (Es[hs - 1] - Es[ls]))
                  * ((ht - lt) / (Et[ht - 1] - Et[lt])))
    return om, o2, rho


def run(L):
    t0 = time.time()
    r = max(2, (L + 1) // 3)
    out = {"L": L, "r": r}
    print(f"=== eq.29 demo, L={L}, r={r} ===")

    # ---- untwisted charged string: pm = W+ -> W- (charge (tau,taubar)) ----
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    S = string_arc(L, ch_u.states, ch_u.index, 1, r)
    So = orbit_avg((0.5 * (S + S.getH())).tocsr(), T_u, L).astype(complex)
    om, o2, rho = [], [], []
    for k, ub in ublocks.items():
        a, b, c = measure(ub["Bp"], ub["Ep"], ub["Bm"], ub["Em"], So)
        om.append(a); o2.append(b); rho.append(c)
    out["cen_pm"], out["prof_pm"] = binned(om, o2, float(np.mean(rho)))
    print(f"  pm  (W+->W-) done ({time.time()-t0:.0f}s)")

    # ---- twisted string channels ----
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    St = string_arc(L + 1, ch_t.states, ch_t.index, 1, r).astype(complex)
    Og = twisted_graded(St, T_t, L, classes=(0, 1, 2, 3))
    fiveL = 5 * L

    def tw(i, j, s, key):
        om, o2, rho = [], [], []
        for (ii, m), sb in tblocks.items():
            if ii != i:
                continue
            tb = tblocks.get((j, (m + s) % fiveL))
            if tb is None or len(sb["E"]) < 4 or len(tb["E"]) < 4:
                continue
            a, b, c = measure(sb["B"], sb["E"], tb["B"], tb["E"], Og[s])
            om.append(a); o2.append(b); rho.append(c)
        out[f"cen_{key}"], out[f"prof_{key}"] = binned(om, o2, float(np.mean(rho)))
        print(f"  {key:4s}(W{i}->W{j}, s={s}) done ({time.time()-t0:.0f}s)")

    tw(2, 3, 1, "o1")     # (tau,taubar)
    tw(3, 1, 2, "t1")     # (tau,1)
    tw(2, 1, 3, "tb")     # (1,taubar)  -- CRT of t1
    tw(1, 1, 0, "n1")     # neutral
    tw(2, 2, 0, "n2")
    tw(3, 3, 0, "n3")

    # ---- seam: W+ -> W1 (charge (tau,taubar), the third leg) ----
    fam = insertion_family(L, ch_u, ch_t)
    Og_s = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0,)) for mu in fam}
    Dbare0 = sum(Og_s[mu][0] for mu in fam).tocsr()      # class 0 -> sector 1
    # pairing: each untwisted k-block maps to a unique twisted (1, m) block
    sec1 = {m: tblocks[(1, m)] for (ii, m) in tblocks if ii == 1}
    om, o2, rho = [], [], []
    for k, ub in ublocks.items():
        OB = Dbare0 @ ub["Bp"]
        norms = {m: np.linalg.norm(tb["B"].conj().T @ OB) for m, tb in sec1.items()}
        mstar = max(norms, key=norms.get)
        tb = sec1[mstar]
        a, b, c = measure(ub["Bp"], ub["Ep"], tb["B"], tb["E"], Dbare0)
        om.append(a); o2.append(b); rho.append(c)
    out["cen_seam"], out["prof_seam"] = binned(om, o2, float(np.mean(rho)))
    print(f"  seam(W+->W1) done ({time.time()-t0:.0f}s)")

    np.savez_compressed(os.path.join(DATA_DIR, "fibonacci", f"eth_we_demo_L{L}.npz"), **out)
    print(f"  wrote eth_we_demo_L{L}.npz ({time.time()-t0:.0f}s)")

    # ---- quick ratio report ----
    WLO, WHI = 5e-3, 3e-1

    def il(xq, x, y):
        m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        return np.exp(np.interp(np.log(xq), np.log(x[m]), np.log(y[m])))

    def ratio(kn, kd):
        g = np.exp(np.linspace(np.log(WLO), np.log(WHI), 40))
        rr = il(g, out[f"cen_{kn}"], out[f"prof_{kn}"]) / il(g, out[f"cen_{kd}"], out[f"prof_{kd}"])
        return float(np.mean(rr)), float(np.std(rr) / np.mean(rr)), float(np.polyfit(np.log(g), np.log(rr), 1)[0])

    print("\n  eq.29 ratios (fixed nu -> flat, CG constant):")
    for lab, kn, kd in [("(t,tb): pm / o1     ", "pm", "o1"),
                        ("(t,tb): seam / o1   ", "seam", "o1"),
                        ("(t,tb): seam / pm   ", "seam", "pm"),
                        ("chiral: t1 / tb     ", "t1", "tb"),
                        ("neutral: n2 / n3    ", "n2", "n3")]:
        C, sp_, sl = ratio(kn, kd)
        print(f"    {lab}: C={C:.3f}  spread={sp_:.1%}  slope={sl:+.3f}")
    return out


if __name__ == "__main__":
    for L in ([int(a) for a in sys.argv[1:]] or [14]):
        run(L)
