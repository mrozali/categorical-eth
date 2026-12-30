"""Scope of the fidelity-susceptibility statements (note, section "Chaos in every sector", subsection "Eigenvector analysis", subsubsection "Fidelity susceptibility":
"all sectors through L=20, the untwisted sectors to L=24", and "both perturbations and all symmetry sectors").  Median g and typical block dimension D_b for W-, W+, W1, W2 (W3 optional,
mirror of W2) at lambda = 1.25 and 0, physical perturbation V = dH/dlambda and random GOE V.
Conventions as in the caption of tab:fs of the note: g_n = sum_{m!=n}|V_mn|^2/(E_m-E_n)^2 with
ALL levels of the block as denominators, central half of every block (int(.25 n):int(.75 n)),
untwisted W+-: k=1..L/2-1 each once, W1: m=5k (the blocks matched to W-), W2 (and W3): all L blocks m=5j+2
(m=5j+3), each once.  D_b = mean block dimension (the table's convention).
Levels with a neighbour closer than 1e-9 (exact degeneracies at lambda=0) are excluded from the statistics
and counted (the note's footnote says they are excluded).  Random V: real symmetric Z=(G+G^T)/sqrt2 in the
block eigenbasis, NREP draws per block, seed fixed.  Blocks are processed one at a time (memory).
Usage: python check_fib_fs_all_sectors.py "16,18,20" [W3]    (the scratch files go to the work folder)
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
import eth_boundary_ops as EBO
import eth_fidelity_susceptibility as F
from fib_syk_lib import Chain, fib
from fib_chain_L22 import build_H_sparse, build_Wtau, momentum_orbits, momentum_basis, wtau_split
from twisted_sparse_stats import build_sparse

NREP = 3
EXCL = 1e-9

def g_levels(E, M):
    """g_n for all n of the block (M = V in eigenbasis), plus min neighbour gap."""
    n = len(E)
    dE = E[:, None] - E[None, :]; np.fill_diagonal(dE, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        G = (np.abs(M) ** 2 / dE ** 2).sum(axis=1)
    return G, np.abs(dE).min(axis=1)

def window(n): return int(0.25 * n), int(0.75 * n)

class Acc:
    def __init__(s): s.g = []; s.gr = []; s.D = []; s.excl = 0; s.nwin = 0; s.g_noexcl = []
    def add(s, E, M, rng):
        n = len(E); lo, hi = window(n)
        G, mg = g_levels(E, M)
        ok = (mg > EXCL)[lo:hi]
        s.D.append(n); s.nwin += hi - lo; s.excl += int((~ok).sum())
        s.g_noexcl.append(G[lo:hi]); s.g.append(G[lo:hi][ok])
        for _ in range(NREP):
            Z = rng.standard_normal((n, n)); Z = (Z + Z.T) / np.sqrt(2)
            Gr, _ = g_levels(E, Z)
            s.gr.append(Gr[lo:hi][ok])
    def summary(s):
        g = np.concatenate(s.g); gr = np.concatenate(s.gr); gn = np.concatenate(s.g_noexcl)
        D = np.array(s.D)
        return dict(nblk=len(D), Dmean=D.mean(), Dmed=float(np.median(D)), nlev=len(g), excl=s.excl,
                    med=float(np.median(g)), med_noexcl=float(np.nanmedian(gn[np.isfinite(gn)])) if np.isfinite(gn).any() else np.nan,
                    medr=float(np.median(gr)), n_nonfinite=int((~np.isfinite(gn)).sum()))

def untwisted(L, lam, rng):
    ch = Chain(L)
    H = build_H_sparse(L, lam, ch.states).astype(complex)
    V = F.nnn_untwisted(L)
    W = (sp.load_npz(f"Wtau_L{L}.npz") if os.path.exists(f"Wtau_L{L}.npz")
         else build_Wtau(L, ch.states, verbose=False)).astype(complex)
    orbits, _ = momentum_orbits(ch.states, L)
    acc = {"W-": Acc(), "W+": Acc()}
    for k in range(1, L // 2):
        Vk = momentum_basis(orbits, k, L, ch.D)
        Vp, Vm = wtau_split(Vk, W)
        for tag, Vs in (("W+", Vp), ("W-", Vm)):
            Hb = Vs.conj().T @ (H @ Vs); E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
            Vb = Vs.conj().T @ (V @ Vs); M = U.conj().T @ (0.5 * (Vb + Vb.conj().T)) @ U
            acc[tag].add(E, M, rng)
        del Vk, Vp, Vm
    return acc

def twisted(L, lam, rng, with_W3=False):
    EBO.LAMBDA = lam
    ch_t, T_t, H_t = build_sparse(L, lam)
    V_t = F.nnn_twisted(L)
    D = ch_t.D; fiveL = 5 * L
    rbuild = np.random.default_rng(5)
    ms = {1: [5 * k for k in range(1, L // 2)], 2: [5 * j + 2 for j in range(L)]}
    if with_W3: ms[3] = [5 * j + 3 for j in range(L)]
    acc = {f"W{i}": Acc() for i in ms}
    for i in ms:
        n_target = (fib(L + 1) if i == 1 else fib(L)) // L
        for m in ms[i]:
            Z = rbuild.standard_normal((D, n_target + 25)) + 1j * rbuild.standard_normal((D, n_target + 25))
            theta = 2 * np.pi * m / fiveL
            a = np.zeros_like(Z); cur = Z
            for n in range(fiveL):
                a += np.exp(-1j * theta * n) * cur
                if n < fiveL - 1: cur = T_t @ cur
            U0, sv, _ = np.linalg.svd(a, full_matrices=False)
            nb = int(np.sum(sv > 1e-7 * sv[0])); Q = U0[:, :nb]
            del Z, a, cur, U0
            Hb = Q.conj().T @ (H_t @ Q); E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
            Vb = Q.conj().T @ (V_t @ Q); M = U.conj().T @ (0.5 * (Vb + Vb.conj().T)) @ U
            acc[f"W{i}"].add(E, M, rng); del Q
    return acc

if __name__ == "__main__":
    Ls = [int(x) for x in sys.argv[1].replace("+", ",").split(",")] if len(sys.argv) > 1 else [14, 16]
    w3 = len(sys.argv) > 2 and sys.argv[2] == "W3"
    t0 = time.time(); rows = {}
    for L in Ls:
        for lam in (1.25, 0.0):
            rng = np.random.default_rng(20261116 + L)
            acc = untwisted(L, lam, rng); acc.update(twisted(L, lam, rng, with_W3=w3 and L == 16))
            for sec, a in acc.items():
                rows[(lam, sec, L)] = a.summary()
            print(f"[L={L} lam={lam} done, {time.time()-t0:.0f}s]", flush=True)
    for lam in (1.25, 0.0):
        print(f"\n===== lambda = {lam}:  median g and mean D_b (central half, all block levels as denominators) =====")
        print(f"{'sector':>6} {'L':>3} {'#blk':>4} {'D_b mean':>9} {'D_b med':>8} {'#lev':>6} {'#excl':>5} | {'med g phys':>11} {'g/D_b':>8} {'ratio to W-':>11} | {'med g rand':>11} {'g/D_b':>8} {'ratio to W-':>11}")
        for L in Ls:
            wm = rows[(lam, "W-", L)]
            for sec in ("W-", "W+", "W1", "W2", "W3"):
                if (lam, sec, L) not in rows: continue
                r = rows[(lam, sec, L)]
                print(f"{sec:>6} {L:3d} {r['nblk']:4d} {r['Dmean']:9.1f} {r['Dmed']:8.0f} {r['nlev']:6d} {r['excl']:5d} | "
                      f"{r['med']:11.4g} {r['med']/r['Dmean']:8.3f} {r['med']/wm['med']:11.3f} | "
                      f"{r['medr']:11.4g} {r['medr']/r['Dmean']:8.3f} {r['medr']/wm['medr']:11.3f}")
        print("  local exponent d ln(median g)/d ln(D_b) between consecutive L (g ~ D_b^p; p=1 is the ETH statement for a")
        print("  perturbation of fixed norm. The unit-variance random V of the scripts has p=2 expected, p-1 = fixed-norm value):")
        for sec in ("W-", "W+", "W1", "W2", "W3"):
            out = []
            for a, b in zip(Ls[:-1], Ls[1:]):
                if (lam, sec, a) in rows and (lam, sec, b) in rows:
                    ra, rb = rows[(lam, sec, a)], rows[(lam, sec, b)]
                    dl = np.log(rb["Dmean"] / ra["Dmean"])
                    out.append(f"L{a}->{b}: phys {np.log(rb['med']/ra['med'])/dl:6.2f}  rand {np.log(rb['medr']/ra['medr'])/dl:6.2f}")
            if out: print(f"   {sec:>3}: " + " | ".join(out))
        print("  (nonfinite g before exclusion, median without exclusion:)")
        for L in Ls:
            for sec in ("W-", "W+", "W1", "W2", "W3"):
                if (lam, sec, L) in rows:
                    r = rows[(lam, sec, L)]
                    if r["n_nonfinite"] or r["excl"]:
                        print(f"   {sec} L={L}: nonfinite {r['n_nonfinite']}, excluded {r['excl']}, median without exclusion {r['med_noexcl']:.4g} vs with {r['med']:.4g}")
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
