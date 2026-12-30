"""Dependence of the matrix elements on the string length. Letter, main text, paragraph "Locality and sector blindness": the matrix elements "depend only weakly on the length of the string". The Letter, subsection "Sector-changing ETH", gives the number: "For 4 <~ l < L/2 the matrix elements depend only weakly on the length of the string, at the 10% level".
Stored data: DATA_DIR/fibonacci/eth_string_replot.log (e^S <|O|^2> and Gamma per string length r, L=16 and 18, written by eth_string_lowmem.py/eth_plots)
and eth_string_data.npz (the raw (omega, |O_mn|^2) lists per L, r, channel pm/mm/pp).
Here r = string length l.  Prints, per L and per channel (pm = W_+ -> W_-, mm = W_- -> W_-), the per-r values, the spread over 4 <= r < L/2
((max-min)/mean and std/mean), and the jump at r = L/2.  The npz means are recomputed independently (mean |O|^2 over all pairs and
over the window 0.01 < omega < 0.2) as a cross-check that they are proportional to the logged e^S<|O|^2> (same density factor for every r).
Usage (repository root): python code/checks/check_fib_string_length.py     (about 2 s)
"""
import re
import numpy as np
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
DATA = FIB.rstrip("/")
log = open(f"{DATA}/eth_string_replot.log").read()
npz = np.load(f"{DATA}/eth_string_data.npz")
tab = {}
SPREAD = []
for blk in log.split("=== charged string")[1:]:
    L = int(re.search(r"L = (\d+)", blk).group(1))
    for m in re.finditer(r"r = (\d+): .*e\^S<\|O\|\^2>: pm ([\d.e+-]+), mm ([\d.e+-]+) \| Gamma\(pm\) = ([\d.]+), Gamma\(mm\) = ([\d.]+)", blk):
        r = int(m.group(1)); tab[(L, r)] = tuple(float(m.group(i)) for i in range(2, 6))
for L in (16, 18):
    rs = sorted(r for (l, r) in tab if l == L)
    print(f"=== L = {L}: e^S <|O|^2> per string length r (stored log), L/2 = {L//2} ===")
    print("  r    pm          mm       |  npz mean|O|^2 pm, mm (all pairs)  | window 0.01<w<0.2: pm, mm   | Gamma(pm) Gamma(mm)")
    for r in rs:
        o = {c: npz[f"L{L}|r{r}|{c}|o2"] for c in ("pm", "mm")}
        w = {c: npz[f"L{L}|r{r}|{c}|om"] for c in ("pm", "mm")}
        win = {c: o[c][(w[c] > 0.01) & (w[c] < 0.2)].mean() for c in o}
        print(f"  {r:<3d} {tab[(L,r)][0]:.3e}  {tab[(L,r)][1]:.3e} |  {o['pm'].mean():.4e} {o['mm'].mean():.4e}        |  {win['pm']:.4e} {win['mm']:.4e}  |  {tab[(L,r)][2]:.4f} {tab[(L,r)][3]:.4f}")
    plateau = [r for r in rs if 4 <= r < L/2]
    for ci, c in enumerate(("pm", "mm")):
        v = np.array([tab[(L, r)][ci] for r in plateau])
        j = tab[(L, L//2)][ci] / v.mean()
        SPREAD.append((100*(v.max()-v.min())/v.mean(), 100*v.std()/v.mean()))
        print(f"  channel {c}: plateau r = {plateau[0]}..{plateau[-1]}: (max-min)/mean = {100*(v.max()-v.min())/v.mean():.1f}%, std/mean = {100*v.std()/v.mean():.1f}%, "
              f"max/min = {v.max()/v.min():.3f};  r = L/2 = {L//2}: {tab[(L, L//2)][ci]:.3e}, ratio to the plateau mean = {j:.2f}")
    g = np.array([tab[(L, r)][2:4] for r in plateau])
    print(f"  Gamma over the plateau r: pm {g[:,0].min():.4f}-{g[:,0].max():.4f}, mm {g[:,1].min():.4f}-{g[:,1].max():.4f}; "
          f"r=2,3 (below the window): pm {tab[(L,2)][2]:.3f}, {tab[(L,3)][2]:.3f}, e^S<|O|^2> pm {tab[(L,2)][0]:.2e}, {tab[(L,3)][0]:.2e} vs plateau {np.mean([tab[(L,r)][0] for r in plateau]):.2e}")
    # proportionality npz mean vs log
    ratio = [npz[f"L{L}|r{r}|pm|o2"].mean() / tab[(L, r)][0] for r in rs]
    print(f"  npz mean / logged e^S<|O|^2> (pm) over r: min {min(ratio):.4f} max {max(ratio):.4f} (constant = common density factor if the string-length dependence is the same in both)\n")
print("Paper text: the matrix elements depend only weakly on the string length, at the 10% level, for 4 <~ l < L/2.")
print(f"Comparison: over the plateau 4 <= r < L/2 (L = 16, 18, channels pm and mm) the spread (max-min)/mean is {min(a for a, b in SPREAD):.1f}% to {max(a for a, b in SPREAD):.1f}% "
      f"and std/mean is {min(b for a, b in SPREAD):.1f}% to {max(b for a, b in SPREAD):.1f}%. At r = L/2 the value jumps by the factors given above.")
