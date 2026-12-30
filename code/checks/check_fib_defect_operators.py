"""Defect-creating (boundary-changing) operators, note subsection "Defect-creating operators" (pooled Gamma about 1.8, strength against momentum, convergence of Gamma).
Part 1, per momentum block of every channel W+- -> sector (1),(2),(3) (bare insertion, graded class s mod 5 = 0,2,3,
the construction of eth_boundary_ops.run, central window win() in both blocks, source momenta k != 0, L/2):
   strength_k = mean(rho) <|M|^2>,  Gamma_k = <|M|^2>/<|M|>^2  (real Gaussian pi/2 = 1.5708, complex 4/pi = 1.2732),
   r4_k = <|M|^4>/<|M|^2>^2 (a gauge-invariant fourth moment: 3 for a real Gaussian = the kurtosis, 2 for a complex one),
   and the cell-standardized versions (cells of 200 elements sorted by omega, each normalized to unit mean square,
   as in b6_common.cell_moments_1d) that remove the omega envelope inside a block.
   Pooled values: naive (raw |M| of all blocks concatenated), per-block unit-rms normalized, per-block cell standardized.
Part 2: strength against the label k (compare k and k+L/2), asymmetry strength(k)/strength(-k). The graded class pairs the blocks k and -k (see
        eth_boundary_ops), so the momentum transfer is p = 2k up to the spin, and a function of p has the period L/2 in k. Against p: check_doublet_omega0.py.
Part 3: eth_gamma_doublet_direct.run(L) in place: single caps, doublet projection, bare, Gaussian calibrations.
Part 4: the same per-block statistics from the stored per-channel pair arrays DATA/eth_step3_boundary_L{14,16,18}.npz
        (window |M|^2 pooled per channel with the block sizes nk), which reaches L=18 without recomputation
        (the recomputation at L=18 needs more than 10 GB), and a consistency check against Part 1 where both exist.
Usage: python check_fib_defect_operators.py "12+14+16" "16" "14+16+18"
        (arg1: sizes for Parts 1+2 (recomputed), arg2: sizes for Part 3, arg3: sizes for Part 4 (stored))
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
import numpy as np
import eth_boundary_ops as EB
from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec, insertion_family, graded_averages, win, SECTOR_CLASS)
import eth_gamma_doublet_direct as GD

def cell_std(a, om, ncell=200):
    order = np.argsort(om); out = []
    for cell in np.array_split(order, max(1, len(order) // ncell)):
        m = np.sqrt((a[cell] ** 2).mean())
        if m > 0: out.append(a[cell] / m)
    return np.concatenate(out)

def mom(a):
    """Gamma = <a^2>/<a>^2 and r4 = <a^4>/<a^2>^2 for magnitudes a."""
    return (a ** 2).mean() / a.mean() ** 2, (a ** 4).mean() / (a ** 2).mean() ** 2

def channels(L):
    ch_u, T_u, ub = untwisted_blocks_full(L); ch_t, T_t, tb = twisted_blocks_vec(L)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0, 2, 3)) for mu in fam}
    Obare = {sc: sum(Og[mu][sc] for mu in fam) for sc in (0, 2, 3)}
    fiveL = 5 * L; pair = {}
    for k, u in ub.items():
        OB = {sc: Obare[sc] @ u["Bm"] for sc in (0, 2, 3)}
        for i, sc in SECTOR_CLASS.items():
            norms = {m: np.linalg.norm(b["B"].conj().T @ OB[sc]) for (jj, m), b in tb.items() if jj == i}
            pair[(k, i)] = max(norms, key=norms.get)
    res = {}
    for i, sc in SECTOR_CLASS.items():
        for w in ("p", "m"):
            rows = []
            for k, u in sorted(ub.items()):
                t = tb[(i, pair[(k, i)])]; Bu, Eu = u["B" + w], u["E" + w]; Et = t["E"]
                lu, hu = win(Eu); lt, ht = win(Et)
                M = (t["B"].conj().T @ (Obare[sc] @ Bu))[lt:ht, lu:hu]
                om = np.abs(Et[lt:ht, None] - Eu[None, lu:hu]); a = np.abs(M).ravel()
                rho = np.sqrt((hu - lu) / (Eu[hu - 1] - Eu[lu]) * (ht - lt) / (Et[ht - 1] - Et[lt]))
                rows.append(dict(k=k, m=pair[(k, i)], a=a, om=om.ravel(), rho=rho, dim=len(Eu)))
            res[(i, w)] = rows
    return res

def report(L, res):
    print(f"\n================ L = {L} ================")
    for (i, w), rows in sorted(res.items()):
        lab = f"W{'+' if w == 'p' else '-'} -> ({i})"
        print(f"\n--- channel {lab}: per momentum block (source k, partner twisted m, dim of source block, strength, Gamma, r4, cell-standardized Gamma, r4)")
        G, R4, GC, R4C, S = [], [], [], [], []
        for r in rows:
            a = r["a"]; g, r4 = mom(a); gc, r4c = mom(cell_std(a, r["om"]))
            s = r["rho"] * (a ** 2).mean(); r["s"] = s
            G.append(g); R4.append(r4); GC.append(gc); R4C.append(r4c); S.append(s)
            print(f"   k={r['k']:2d} m={r['m']:3d} D={r['dim']:4d}  strength {s:.4e}  Gamma {g:.4f}  r4 {r4:.3f}  cellGamma {gc:.4f}  cell r4 {r4c:.3f}")
        n = len(rows)
        def ms(x): x = np.array(x); return f"{x.mean():.4f} +- {x.std(ddof=1)/np.sqrt(n):.4f} (sd {x.std(ddof=1):.3f})"
        print(f"   per-block means over {n} blocks: Gamma {ms(G)} | r4 {ms(R4)} | cell Gamma {ms(GC)} | cell r4 {ms(R4C)}")
        araw = np.concatenate([r["a"] for r in rows])
        anorm = np.concatenate([r["a"] / np.sqrt((r["a"] ** 2).mean()) for r in rows])
        acell = np.concatenate([cell_std(r["a"], r["om"]) for r in rows])
        for nm, x in (("pooled naive (raw)", araw), ("pooled, blocks rms-normalized", anorm), ("pooled, blocks cell-standardized", acell)):
            g, r4 = mom(x); print(f"   {nm:>34}: Gamma {g:.4f}  r4 {r4:.3f}")
        # momentum structure
        ks = np.array([r["k"] for r in rows]); s = np.array(S); d = dict(zip(ks, s))
        per = [(k, d[k], d[k + L // 2]) for k in ks if k + L // 2 in d]
        rel = [abs(a_ - b_) / (0.5 * (a_ + b_)) for k, a_, b_ in per]
        asym = [(k, d[k] / d[L - k]) for k in ks if k < L / 2 and (L - k) in d]
        print(f"   strength(k) vs strength(k+L/2): max/mean relative difference {max(rel):.3f}/{np.mean(rel):.3f} over {len(per)} pairs "
              f"(correlation {np.corrcoef([p[1] for p in per], [p[2] for p in per])[0, 1]:.4f}); max/min strength over k = {s.max()/s.min():.2f}, argmax k = {ks[np.argmax(s)]}")
        print(f"   asymmetry strength(k)/strength(L-k=-k), k=1..L/2-1: " + ", ".join(f"{k}:{x:.3f}" for k, x in asym))
        # period comparison with a non-periodic benchmark
        sh = [abs(d[k] - d[k + 1]) / (0.5 * (d[k] + d[k + 1])) for k in ks if k + 1 in d]
        print(f"   (for scale: mean relative difference between neighbours k, k+1 = {np.mean(sh):.3f})")

def part4(L, mine=None):
    z = np.load(os.path.join(DATA, f"eth_step3_boundary_L{L}.npz"), allow_pickle=True)
    print(f"\n================ stored data, L = {L} ================")
    for i in (1, 2, 3):
        for w in ("p", "m"):
            key = f"{i}{w}"; o2 = z[f"{key}|o2"]; nk = z[f"{key}|nk"]; ks = z[f"{key}|ks"]; sk = z[f"{key}|sk"]
            assert nk.sum() == len(o2), (nk.sum(), len(o2))
            idx = np.cumsum(nk)[:-1]; blocks = np.split(np.sqrt(o2), idx)
            G, R4 = [], []
            for a in blocks:
                g, r4 = mom(a); G.append(g); R4.append(r4)
            araw = np.sqrt(o2); anorm = np.concatenate([a / np.sqrt((a ** 2).mean()) for a in blocks])
            gp, r4p = mom(araw); gn, r4n = mom(anorm); n = len(blocks)
            line = (f"W{'+' if w == 'p' else '-'} -> ({i}): {n} blocks | per-block Gamma {np.mean(G):.4f} +- {np.std(G, ddof=1)/np.sqrt(n):.4f} (sd {np.std(G, ddof=1):.3f}), "
                    f"r4 {np.mean(R4):.3f} +- {np.std(R4, ddof=1)/np.sqrt(n):.3f} | pooled naive Gamma {gp:.4f} r4 {r4p:.3f} | pooled rms-normalized Gamma {gn:.4f} r4 {r4n:.3f} | "
                    f"strength max/min over k {sk.max()/sk.min():.2f}")
            if mine and (i, w) in mine:
                sm = np.array([r["s"] for r in mine[(i, w)]]); line += f" | max rel. diff of strength_k vs Part 1: {np.max(np.abs(sm - sk) / sk):.1e}"
            print("  " + line)

if __name__ == "__main__":
    Ls = [int(x) for x in sys.argv[1].replace("+", ",").split(",")] if len(sys.argv) > 1 and sys.argv[1] else []
    L3 = [int(x) for x in sys.argv[2].replace("+", ",").split(",")] if len(sys.argv) > 2 and sys.argv[2] else []
    L4 = [int(x) for x in sys.argv[3].replace("+", ",").split(",")] if len(sys.argv) > 3 and sys.argv[3] else []
    t0 = time.time(); mine = {}
    for L in Ls:
        res = channels(L); report(L, res); mine[L] = res
        print(f"[L={L}: {time.time()-t0:.0f}s]", flush=True)
    print("\n\n######## Part 3: eth_gamma_doublet_direct.run(L) (cell-standardized direct Gamma, r4) ########")
    for L in [x for x in L3 if x >= 16]:      # at L=14 the 5x7 cells of the script are empty
        GD.run(L); print(f"[L={L}: {time.time()-t0:.0f}s]", flush=True)
    print("\n\n######## Part 4: stored per-channel pair arrays (eth_step3_boundary_L*.npz) ########")
    for L in L4:
        part4(L, mine.get(L))
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
