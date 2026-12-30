"""Variance ratio Sigma_d^2/Sigma_od^2. Note, section "Neutral operators in the Fibonacci chain", subsection "Off-diagonal ETH and the symmetry class":
the ratio "approaches 2 in every sector and converges at the largest size", and the caption of the figure on the off-diagonal diagnostics: it "approaches the
GOE value 2 in every sector".  Parses DATA/eth_analysis.md (written by eth_plots.py) and lists,
for every chaotic family (untw W-, untw W+, tw s1, s2, s3) and observable (eps, c2, j), the ratio against L with its
error, marking entries at or below 2 and the deviation in sigma units.  lambda=0 rows are skipped (ratio infinite).
Usage: python check_fib_variance_ratio.py
"""
import os, re
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
FAM = ["untw W-", "untw W+", "tw s1", "tw s2", "tw s3"]
txt = open(os.path.join(DATA, "eth_analysis.md")).read()
rows = {}; obs = None
for line in txt.splitlines():
    m = re.match(r"## observable (\w+)", line)
    if m: obs = m.group(1); continue
    m = re.match(r"\| ([\w+\- ]+?) \| (\d+) \| ([\d.]+) \+- ([\d.]+) \|", line)
    if m and obs and m.group(1) in FAM:
        rows.setdefault((obs, m.group(1)), []).append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
n_below = 0; n_total = 0; n_below_1s = 0
for o in ("eps", "c2", "j"):
    print(f"\n===== observable {o}: ratio Sigma_d^2/Sigma_od^2 = ratio +- err   ('<=2' marks ratio <= 2, '(x.x sigma)' = (ratio-2)/err when below) =====")
    for fam in FAM:
        r = rows.get((o, fam), [])
        cells = []
        for L, v, e in r:
            tag = ""
            if v <= 2.0:
                tag = f" <=2 ({(v-2)/e:+.1f}s)"; n_below += 1
                if (v - 2) / e < -1: n_below_1s += 1
            cells.append(f"L{L}:{v:.3f}({e:.3f}){tag}")
            n_total += 1
        print(f"  {fam:>8}: " + "  ".join(cells))
print(f"\nTOTAL entries {n_total}; at or below 2: {n_below}; more than 1 sigma below 2: {n_below_1s}")
print("Entries at L>=22 only:")
tot = lo = 0
for (o, fam), r in sorted(rows.items()):
    for L, v, e in r:
        if L >= 22:
            tot += 1; lo += v <= 2.0
print(f"  {tot} entries, {lo} at or below 2, {tot-lo} above 2")
print("Largest-L entry per (observable, family):")
for (o, fam), r in sorted(rows.items()):
    L, v, e = max(r)
    print(f"  {o:>3} {fam:>8} L={L}: {v:.3f}+-{e:.3f}  ({(v-2)/e:+.1f} sigma from 2)")
last = [max(r) for r in rows.values()]
print(f"\nPaper text: the ratio approaches 2 in every sector and converges at the largest size. Comparison: at the largest L of each family and observable the ratios lie between {min(x[1] for x in last):.3f} and {max(x[1] for x in last):.3f}, "
      f"within {max(abs(x[1]-2)/x[2] for x in last):.1f} sigma of 2 at most.")
