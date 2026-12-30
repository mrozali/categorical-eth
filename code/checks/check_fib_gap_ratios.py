"""Level-spacing ratios, the isospectrality of W_- and W_1, the largest block and the integrable exponent, from banked data only.
Reproduces the numbers that eth_fig_sectorstats.py and eth_fig_diagfluct.py print when run (no figures made here).
The statements are those of the Letter, section "Non-invertible symmetry: the Fibonacci chain", subsection "Chaos in every sector", paragraph "Level
statistics" (the note says the same in its subsection "Symmetry-resolved spectral statistics"), and of Letter Table II, Fibonacci column:
  <r> 0.5312(5), 0.5303(3) (W_+, W_- at L=30), 0.5309(9) (W_1 at L=26), 0.5307(5) (chiral pair at L=28), table cell 0.530--0.531,
  unresolved parity at L=22: 0.5202, resolved: 0.5301(21), W_- and W_1 agree level by level "within 1e-13", largest block 4.5e4,
  integrable exponent D_b^-0.14 (Letter, subsection "Diagonal and off-diagonal ETH").
Logic copied from eth_fig_sectorstats.py (pooled_r, untw_blocks, tw_blocks, L=22 completions) with r_stat(E, drop=0.05) of fib_syk_lib.
The quoted error is std(r)/sqrt(number of pooled ratios), as in the script.  Reference values: GOE 0.5307, Poisson 0.3863.
Usage (repository root): python code/checks/check_fib_gap_ratios.py     (about 20 s, archive `fibonacci_bank`)
"""
import os, re
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
DATA = FIB.rstrip("/")           # the L = 26 to 30 banks are read through eth_fir_load (DATA_DIR/fibonacci/eth_fir_data)
from fib_syk_lib import r_stat
from eth_fir_load import fir_flat_untw, fir_flat_tw
D = lambda f: os.path.join(DATA, f)

def pooled_r(Es, drop=0.05):
    r = np.concatenate([r_stat(E, drop=drop) for E in Es if len(E) > 12])
    return r, float(np.mean(r)), float(np.std(r) / np.sqrt(len(r)))

def untw_blocks(L, w):
    f = D(f"eth_untw_L{L}_lam1.25.npz")
    d = np.load(f) if os.path.exists(f) else fir_flat_untw(L)
    return [] if d is None else [d[k] for k in d.keys() if re.fullmatch(rf"k\d+W\{w}\|E", k)]

def tw_blocks(L, cls):
    f = D(f"eth_tw_L{L}_lam1.25.npz")
    d = np.load(f) if os.path.exists(f) else fir_flat_tw(L)
    if d is None: return []
    out = []
    for k in d.keys():
        mm = re.fullmatch(r"s(\d)m(\d+)\|E", k)
        if not mm: continue
        s, m = int(mm.group(1)), int(mm.group(2))
        if cls == "s1" and s == 1 and m not in (0, 5 * L // 2) and m < 5 * L // 2: out.append(d[k])
        if cls == "chiral" and s == 2: out.append(d[k])
    return out

classes = {"W_+": (tuple([*range(14, 25, 2), 26, 28, 30]), lambda L: untw_blocks(L, "+")),
           "W_-": (tuple([*range(14, 25, 2), 26, 28, 30]), lambda L: untw_blocks(L, "-")),
           "W_1": ((14, 16, 18, 20, 24, 26, 28), lambda L: tw_blocks(L, "s1")),
           "W_2,W_3": ((14, 16, 18, 20, 24, 26, 28), lambda L: tw_blocks(L, "chiral"))}
print("=== <r> per class and size (pooled over blocks, drop=0.05); GOE 0.5307, Poisson 0.3863 ===")
last = {}
for name, (Ls, get) in classes.items():
    row = []
    for L in Ls:
        b = get(L)
        if not b: continue
        r, rb, se = pooled_r(b)
        row.append((L, rb, se, len(r))); last[name] = (L, rb, se, len(r))
    print(f"{name:8s}: " + "  ".join(f"L={L}: {rb:.4f}({se*1e4:.0f})" for L, rb, se, n in row))
print("\n=== Largest-L value per class (Letter Table II cell) ===")
for name, (L, rb, se, n) in last.items():
    print(f"{name:8s}: L={L}  <r> = {rb:.4f}({se:.4f})  ({n} pooled ratios)   = {rb:.4f}({round(se*1e4)})")
vals = [v[1] for v in last.values()]
print(f"Table II Fibonacci cell: range of the four = {min(vals):.4f} .. {max(vals):.4f}  (Table II: 0.530--0.531)")
print("Paper text (Letter, Level statistics): 0.5312(5) and 0.5303(3) for W_+, W_- at L=30, 0.5309(9) for W_1 at L=26 and 0.5307(5) for the chiral pair at L=28")
dimL30 = max(len(E) for w in "+-" for E in untw_blocks(30, w))
print(f"Largest block dimension at L=30 (longest E array of the untwisted L=30 banks): {dimL30}   (Table II: largest block 4.5e4)")

# L=22: sector 1 with and without the parity resolution
tw22 = np.load(D("twisted_sparse_L22.npz")); sc = np.load(D("eth_s1selfconj_L22.npz")); u22 = np.load(D("eth_untw_L22_lam1.25.npz"))
r_un = tw22["r_s1"]
r_res = np.concatenate([r_stat(u22[f"k{k}W-|E"], drop=0.05) for k in range(1, 11)] + [r_stat(sc[k], drop=0.05) for k in sc.keys() if "W-" in k])
r_ch22 = tw22["r_s2"]
print("\n=== L=22 sector 1, parity ===")
print(f"unresolved (self-conjugate blocks left unresolved, r_s1 of twisted_sparse_L22.npz): <r> = {r_un.mean():.4f}({r_un.std()/np.sqrt(len(r_un)):.4f}), {len(r_un)} ratios   [Letter: 0.5202]")
print(f"resolved (generic banked W_- blocks k=1..10 + parity-resolved k=0, L/2 blocks of eth_s1selfconj_L22.npz): <r> = {r_res.mean():.4f}({r_res.std()/np.sqrt(len(r_res)):.4f}), {len(r_res)} ratios   [Letter: 0.5301(21)]")
print(f"chiral pair at L=22 (twisted_sparse_L22.npz r_s2): <r> = {r_ch22.mean():.4f}({r_ch22.std()/np.sqrt(len(r_ch22)):.4f}), {len(r_ch22)} ratios")

# isospectrality W_- vs W_1 (as Fig. B of eth_fig_sectorstats.py)
print("\n=== Isospectrality W_- <-> W_1 level by level (Fig. B of eth_fig_sectorstats.py) ===")
for L in (18, 20):
    u = np.load(D(f"eth_untw_L{L}_lam1.25.npz")); t = np.load(D(f"eth_tw_L{L}_lam1.25.npz"))
    tkeys = [k for k in t.keys() if re.fullmatch(r"s1m\d+\|E", k)]; worst = 0.0
    for k in range(1, L // 2):
        Eu = u[f"k{k}W-|E"]; best = None
        for tk in tkeys:
            if len(t[tk]) == len(Eu):
                dev = np.max(np.abs(t[tk] - Eu)); best = dev if best is None or dev < best else best
        worst = max(worst, best)
    print(f"L={L}: max |Delta E| over matched blocks = {worst:.2e}   [Letter: within 1e-13]")

# integrable exponent
z = np.load(D("_diagfluct_cache_v2.npz"), allow_pickle=True); ch, ins = z["ch"].item(), z["ins"].item()
LCH = [14, 16, 18, 20, 22, 24, 26, 28, 30]; LIN = [14, 16, 18, 20, 22, 24]
ac = np.polyfit(np.log([ch[L]["Db"] for L in LCH]), np.log([ch[L]["sd_c2"] for L in LCH]), 1)[0]
ai = np.polyfit(np.log([ins[L]["Db"] for L in LIN]), np.log([ins[L]["sd_c2"] for L in LIN]), 1)[0]
print("\n=== Diagonal fluctuation exponent of O_c, untwisted W_-, from the stored cache _diagfluct_cache_v2.npz (as eth_fig_diagfluct.py) ===")
print(f"chaotic (lambda=1.25, L={LCH[0]}..{LCH[-1]}, {len(LCH)} sizes): D_b^{ac:.3f}      [Letter: fitted exponent -0.48 for O_c pooled over the sectors, see check_fib_diag_exponent]")
print(f"integrable (lambda=0, L={LIN[0]}..{LIN[-1]}, {len(LIN)} sizes): D_b^{ai:.3f}     [Letter: D_b^-0.14]")
