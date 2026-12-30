"""Note, section "Chaos in every sector", subsection "Eigenvector analysis", paragraph "Fidelity susceptibility": "with the cutoff set at one local
level spacing, the regularized mean tracks the median on our blocks, a factor 2.6--3.0 below it".
Regularized fidelity susceptibility / AGP norm (Pandey et al., Sels-Polkovnikov):
    g_n(mu) = sum_{m != n} |V_mn|^2 w^2/(w^2+mu^2)^2,   w = E_m - E_n   (-> g_n for mu -> 0).
W- blocks, lambda=1.25, V = dH/dlambda, k=1..L/2-1 each once, central half int(.25n):int(.75n), all block levels
in the sum (same conventions as check_fib_fs_all_sectors.py).  mu = c * (mean level spacing), c = 1,2,3,5, with two
readings of the spacing: (G) global mean spacing of the block, (Emax-Emin)/(D-1);  (L) local mean spacing around
level n, (E_{n+5}-E_{n-5})/10.  Prints ratio R = median(g) / <g_n(mu)>, where <.> is (a) the pooled mean over the
central-half levels of all blocks, (b) the mean over blocks of the block means.  Also <g>/median for the bare
(mu=0) sum, which is dominated by the smallest gap.
Usage: python check_fib_fs_regularized_mean.py "16,18,20"
"""
import os, time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
import numpy as np, scipy.linalg as la, scipy.sparse as sp
import eth_fidelity_susceptibility as F
from fib_syk_lib import Chain
from fib_chain_L22 import build_H_sparse, build_Wtau, momentum_orbits, momentum_basis, wtau_split

LAM = 1.25
CS = [0.25, 0.5, 1, 2, 3, 5]   # 1,2,3,5 are the requested values, 0.25 and 0.5 only for the diagnostic below

def blocks_Wm(L):
    ch = Chain(L)
    H = build_H_sparse(L, LAM, ch.states).astype(complex)
    V = F.nnn_untwisted(L)
    W = (sp.load_npz(f"Wtau_L{L}.npz") if os.path.exists(f"Wtau_L{L}.npz")
         else build_Wtau(L, ch.states, verbose=False)).astype(complex)
    orbits, _ = momentum_orbits(ch.states, L)
    for k in range(1, L // 2):
        Vk = momentum_basis(orbits, k, L, ch.D)
        _, Vm = wtau_split(Vk, W)
        Hb = Vm.conj().T @ (H @ Vm); E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
        Vb = Vm.conj().T @ (V @ Vm); M = U.conj().T @ (0.5 * (Vb + Vb.conj().T)) @ U
        yield k, E, M

def local_spacing(E, lo, hi, h=5):
    n = len(E); idx = np.arange(lo, hi)
    a = np.clip(idx - h, 0, n - 1); b = np.clip(idx + h, 0, n - 1)
    return (E[b] - E[a]) / (b - a)

if __name__ == "__main__":
    Ls = [int(x) for x in sys.argv[1].replace("+", ",").split(",")] if len(sys.argv) > 1 else [14, 16]
    t0 = time.time(); R = {}
    for L in Ls:
        g0, Dl = [], []
        gmu = {(c, r): [] for c in CS for r in "GL"}
        for k, E, M in blocks_Wm(L):
            n = len(E); lo, hi = int(.25 * n), int(.75 * n)
            om = E[None, :] - E[lo:hi, None]            # rows = window levels n, cols = m ; omega = E_m - E_n
            A2 = np.abs(M[lo:hi, :]) ** 2
            idx = np.arange(lo, hi); om[np.arange(hi - lo), idx] = np.inf
            A2[np.arange(hi - lo), idx] = 0.0
            g0.append((A2 / om ** 2).sum(axis=1)); Dl.append(n)
            sG = (E[-1] - E[0]) / (n - 1); sL = local_spacing(E, lo, hi)
            for c in CS:
                for r, s in (("G", sG), ("L", sL)):
                    mu = c * s
                    mu2 = (mu ** 2) if np.isscalar(mu) else (mu ** 2)[:, None]
                    w2 = om ** 2; w2[np.arange(hi - lo), idx] = 0.0   # diagonal term excluded (A2=0 there)
                    gmu[(c, r)].append((A2 * w2 / (w2 + mu2) ** 2).sum(axis=1))
        g = np.concatenate(g0); med = np.median(g)
        blk_len = [len(x) for x in g0]
        R[L] = dict(D=np.mean(Dl), med=med, mean0=g.mean(), nblk=len(Dl))
        R[L]["blockmean0"] = np.mean([x.mean() for x in g0])
        for key, lst in gmu.items():
            pooled = np.concatenate(lst).mean(); bm = np.mean([x.mean() for x in lst])
            R[L][key] = (med / pooled, med / bm)
        print(f"[L={L} done {time.time()-t0:.0f}s]", flush=True)
    print(f"\nW-, lambda={LAM}, physical V.  R = median(g) / <g_n(mu)>  (a: pooled mean over all central-half levels, b: mean of block means)")
    print("L     D_b    median g    <g>(mu=0)/median   [bare mean, dominated by smallest gap]")
    for L in Ls:
        r = R[L]; print(f"{L:2d} {r['D']:7.1f} {r['med']:11.4g} {r['mean0']/r['med']:12.2f}   (block-mean version {r['blockmean0']/r['med']:.2f})")
    for rd, name in (("G", "mu = c x global mean spacing of block"), ("L", "mu = c x local spacing (E_{n+5}-E_{n-5})/10")):
        print(f"\nReading {rd}: {name}")
        print("   c |" + "".join(f"   L={L} (a)   (b)  " for L in Ls) + " | spread over L of (a)")
        for c in CS:
            a = [R[L][(c, rd)][0] for L in Ls]
            print(f"  {c:4g} |" + "".join(f"  {R[L][(c, rd)][0]:7.3f} {R[L][(c, rd)][1]:6.3f}  " for L in Ls) + f" | max/min = {max(a)/min(a):.3f}")
    print("\nDiagnostic only (not a fit, nothing tuned): the cutoff c that WOULD give R = 2.6 at each L, by log-linear interpolation of (a)")
    for rd in "GL":
        out = []
        for L in Ls:
            cs = np.array(CS, float); Rv = np.array([R[L][(c, rd)][0] for c in CS])
            out.append(f"L={L}: c*={np.exp(np.interp(np.log(2.6), np.log(Rv), np.log(cs))) if Rv.min() < 2.6 < Rv.max() else float('nan'):.2f}" + ("" if Rv.min() < 2.6 < Rv.max() else " (2.6 outside range)"))
        print(f"  reading {rd}: " + ", ".join(out))
    rl = [R[L][(1, "L")][0] for L in Ls]
    print("\nPaper text (note): with the cutoff set at one local level spacing the regularized mean is a factor 2.6--3.0 below the median.")
    print("Comparison: reading L with c = 1 gives the ratio " + ", ".join(f"{x:.2f} (L={L})" for x, L in zip(rl, Ls)) + f", range {min(rl):.2f} to {max(rl):.2f}.")
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
