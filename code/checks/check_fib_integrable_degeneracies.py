"""Exact degeneracies at the integrable point. Note, section "Chaos in every sector", subsection "Eigenvector analysis", paragraph "Fidelity susceptibility",
footnote: "At lambda=0 the blocks at the two self-conjugate momenta contain exact degeneracies which the tube algebra does not resolve, due to the additional
symmetry of the integrable point: at L=16 there are 74 degenerate pairs in W_1, the same 74 in the isospectral W_-, and 24 in W_+. These blocks do not enter
the statistics. No such degeneracy occurs at lambda=1.25."
Counts degenerate neighbouring levels per momentum block, for the untwisted W+, W- blocks
(all k, including k=0 and k=L/2) and the twisted W_1, W_2, W_3 blocks, at lambda=0 and 1.25,
L=14,16,18 (argv overrides).  Spectra only (V is not needed).
Run (cwd must hold or be able to build Wtau_L*.npz): python check_fib_integrable_degeneracies.py [L ...]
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
from fib_syk_lib import Chain
from fib_chain_L22 import build_H_sparse, build_Wtau, momentum_orbits, momentum_basis, wtau_split

THR = [1e-14, 1e-13, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-5, 1e-4]

def diag(E):
    E = np.sort(E); g = np.diff(E)
    cnt = [int(np.sum(g < t)) for t in THR]
    # levels in clusters at 1e-9
    deg = g < 1e-9
    inv = np.zeros(len(E), bool); inv[:-1] |= deg; inv[1:] |= deg
    # largest multiplicity
    mult = 1; run = 1
    for d in deg:
        run = run + 1 if d else 1
        mult = max(mult, run)
    gpos = g[g >= 1e-6]
    return cnt, int(inv.sum()), mult, (gpos.min() if len(gpos) else np.nan), g

def untwisted_all(L, lam):
    ch = Chain(L)
    H = build_H_sparse(L, lam, ch.states).astype(complex)
    W = (sp.load_npz(f"Wtau_L{L}.npz") if os.path.exists(f"Wtau_L{L}.npz")
         else build_Wtau(L, ch.states, verbose=False)).astype(complex)
    orbits, _ = momentum_orbits(ch.states, L)
    res = {}
    for k in range(L):
        V = momentum_basis(orbits, k, L, ch.D)
        if V is None: continue
        Vp, Vm = wtau_split(V, W)
        for tag, Vs in (("W+", Vp), ("W-", Vm)):
            if Vs.shape[1] == 0: continue
            Hb = Vs.conj().T @ (H @ Vs)
            res[(tag, k)] = la.eigvalsh(0.5 * (Hb + Hb.conj().T))
    return res

def twisted_all(L, lam):
    EBO.LAMBDA = lam
    _, _, tb = EBO.twisted_blocks_vec(L)
    return {(f"W{i}", m): b["E"] for (i, m), b in tb.items()}

def report(L, lam, res):
    print(f"\n=== L={L} lambda={lam} ===")
    print(f"{'block':>10} {'dim':>6} " + " ".join(f"{'n<%g'%t:>8}" for t in THR) + f" {'levels@1e-9':>11} {'maxmult':>7} {'min gap>=1e-6':>13}")
    tot = {}
    for key in sorted(res, key=lambda k: (k[0], k[1])):
        cnt, nlev, mult, gmin, _ = diag(res[key])
        sec = key[0]
        t = tot.setdefault(sec, dict(blocks=0, blocks_deg=0, dim=0, cnt=np.zeros(len(THR), int), lev=0, mult=1))
        t["blocks"] += 1; t["dim"] += len(res[key]); t["cnt"] += np.array(cnt); t["lev"] += nlev
        t["blocks_deg"] += int(cnt[4] > 0); t["mult"] = max(t["mult"], mult)
        print(f"{key[0]+' '+('k' if key[0] in ('W+','W-') else 'm')+'='+str(key[1]):>10} {len(res[key]):6d} " +
              " ".join(f"{c:7d}" for c in cnt) + f" {nlev:11d} {mult:7d} {gmin:13.3e}")
    print(f"--- sector totals (L={L}, lambda={lam}); n<thr = number of neighbouring-level gaps below threshold")
    for sec, t in sorted(tot.items()):
        print(f"{sec:>4}: blocks {t['blocks']}, blocks with a gap<1e-9: {t['blocks_deg']}, total dim {t['dim']}, "
              f"gaps<thr " + ", ".join(f"{THR[i]:g}:{t['cnt'][i]}" for i in range(len(THR))) +
              f", levels in degenerate clusters (1e-9): {t['lev']}, max multiplicity {t['mult']}")
    return tot

if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or [14, 16, 18]
    t0 = time.time()
    TOT = {}
    for L in Ls:
        for lam in (0.0, 1.25):
            res = untwisted_all(L, lam); res.update(twisted_all(L, lam))
            TOT[(L, lam)] = report(L, lam, res)
            print(f"[elapsed {time.time()-t0:.0f}s]", flush=True)
    if (16, 0.0) in TOT:
        t = TOT[(16, 0.0)]
        print("\nPaper text (note): at L=16, lambda=0 there are 74 degenerate pairs in W_1, the same 74 in W_-, and 24 in W_+, and no such degeneracy at lambda=1.25.")
        print("Comparison: gaps below 1e-9 at L=16, lambda=0: " + ", ".join(f"{sec} {t[sec]['cnt'][4]}" for sec in ("W1", "W-", "W+", "W2", "W3") if sec in t)
              + ", and at lambda=1.25 in any block: " + str(sum(int(v['cnt'][4]) for v in TOT[(16, 1.25)].values())) + ".")
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
