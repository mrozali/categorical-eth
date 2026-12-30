"""Diagonal matrix elements of the open tau-string (bare, r=6) in the untwisted
(k, W+-) blocks at large L -- for (i) the charged-diagonal collapse check
(<O>_W- vs <O>_W+ curves) and (ii) the string variance ratio
Sigma_d^2/Sigma_od^2 -> 2 (GOE).  Mirrors eth_fs_lowmem's frugal per-block
pattern (momentum_basis_sparse + flux_labels + one eigh per k).

Run from code/:  python eth_string_diag_lowmem.py L [r]
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.join(_HERE, "..", "..", "exploration"),
           os.path.dirname(os.path.abspath(__file__))):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import Chain
from fib_chain_L22 import build_H_sparse
from fib_eth_lowmem import (momentum_orbits, momentum_basis_sparse,
                            flux_labels, eigh_lowmem)
from eth_charged_string import string_arc

LAM = float(os.environ.get("FIB_LAM", "1.25"))
WFRAC, CUT = 0.5, 6.0


def run(L, r=6):
    t0 = time.time()
    ch = Chain(L)
    H = build_H_sparse(L, LAM, ch.states).astype(complex)
    S = string_arc(L, ch.states, ch.index, 0, r).astype(complex)
    Ssym = (0.5 * (S + S.T)).tocsr()          # T-average implicit in k-blocks
    orbits, _ = momentum_orbits(ch.states, L)
    print(f"L={L} r={r} D={ch.D} built ({time.time()-t0:.0f}s)", flush=True)
    acc = {t: {"E": [], "d": [], "sd2": 0.0, "nd": 0, "o2": []} for t in ("p", "m")}
    for k in range(1, L // 2 + 1):
        Vm, row_col, row_amp = momentum_basis_sparse(orbits, k, L, ch.D)
        if Vm is None: continue
        Vh = Vm.conj().T.tocsr()
        Hb = (Vh @ (H @ Vm)).toarray(); Hb = 0.5 * (Hb + Hb.conj().T)
        E, U = eigh_lowmem(Hb, overwrite_a=True); del Hb
        Ob = U.conj().T @ ((Vh @ (Ssym @ Vm)).toarray() @ U)
        Ob = 0.5 * (Ob + Ob.conj().T)
        sec, clean, _, _ = flux_labels(Vm, U, ch.states, L, row_col, row_amp)
        del U
        for lab, t in ((+1, "p"), (-1, "m")):
            idx = np.where(sec == lab)[0]
            if idx.size < 12: continue
            Es = E[idx]; o = np.argsort(Es); idx = idx[o]; Es = Es[o]
            M = Ob[np.ix_(idx, idx)]
            n = len(Es); lo, hi = int((1 - WFRAC) / 2 * n), int((1 + WFRAC) / 2 * n)
            d = np.real(np.diag(M))
            acc[t]["E"].append(Es); acc[t]["d"].append(d)
            acc[t]["sd2"] += 0.5 * np.sum(np.abs(np.diff(d[lo:hi])) ** 2)
            acc[t]["nd"] += hi - lo - 1
            Ew, Mw = Es[lo:hi], M[lo:hi, lo:hi]
            om = np.abs(Ew[:, None] - Ew[None, :]); iu = np.triu_indices(len(Ew), 1)
            cut = CUT * (Ew[-1] - Ew[0]) / max(len(Ew), 1)
            acc[t]["o2"].append((np.abs(Mw[iu]) ** 2)[om[iu] < cut])
        print(f"  k={k}: Dk={len(E)} clean={clean} ({time.time()-t0:.0f}s)", flush=True)
    out = {}
    for t, lab in (("p", "W+"), ("m", "W-")):
        E = np.concatenate(acc[t]["E"]); d = np.concatenate(acc[t]["d"])
        sd2 = acc[t]["sd2"] / max(acc[t]["nd"], 1)
        so2 = np.concatenate(acc[t]["o2"]).mean()
        out[t] = (E, d, sd2, so2)
        print(f"  {lab}: n={len(E)}  Sigma_d^2={sd2:.3e}  Sigma_od^2={so2:.3e}  "
              f"ratio={sd2/so2:.3f}", flush=True)
    # binned diagonal collapse W+ vs W-
    Eall = np.concatenate([out["p"][0], out["m"][0]])
    lo, hi = np.quantile(Eall, [0.25, 0.75]); edges = np.linspace(lo, hi, 9)
    print("  binned <O>_nn:  E | W+ | W- | diff | sig")
    for b in range(8):
        rows = []
        for t in ("p", "m"):
            E, d = out[t][0], out[t][1]
            sel = (E >= edges[b]) & (E < edges[b + 1])
            rows.append((d[sel].mean(), d[sel].std(ddof=1) / np.sqrt(max(sel.sum(), 2)), sel.sum()))
        diff = rows[1][0] - rows[0][0]; sig = diff / np.hypot(rows[0][1], rows[1][1])
        print(f"    {0.5*(edges[b]+edges[b+1]):7.3f} | {rows[0][0]:+.4f} | {rows[1][0]:+.4f} | "
              f"{diff:+.4f} | {sig:+.1f}  (n {rows[0][2]}/{rows[1][2]})")
    np.savez_compressed(f"eth_string_diag_L{L}_r{r}.npz",
                        Ep=out["p"][0], dp=out["p"][1], Em=out["m"][0], dm=out["m"][1],
                        sd2_p=out["p"][2], so2_p=out["p"][3],
                        sd2_m=out["m"][2], so2_m=out["m"][3], L=L, r=r, lam=LAM)
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    L = int(sys.argv[1]); r = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    run(L, r)
