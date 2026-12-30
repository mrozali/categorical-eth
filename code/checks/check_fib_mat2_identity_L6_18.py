"""Cross-sector identities between the periodic and the twisted chain, L = 6..18. Letter, section "Neutral operators in the Fibonacci chain",
subsection "Exact cross-sector identities": the identity holds to 3e-14 up to L=12 and to 3e-11 up to L=18, the pairing of W_2 and W_3 to 1e-12.

Runs run(L) of eth_mat2_identity.py (neutral matrix elements |eps|, |c2|, |j| of the untwisted W_- blocks vs the
twisted sector 1, and the chiral pair (2,m) vs (3,5L-m)) for every L, and the signed-diagonal parity test of
check_mat2_chiral_pairing.py (eps, c2 even, j odd under m -> 5L-m).  Prints the per-block lines and a table of the
worst residual per L and per observable.  Nothing is tuned: the residuals are what the dense routine returns.
This is the routine of check_mat2_identity.py and check_mat2_chiral_pairing.py (which run L = 8 to 14 in the quick tier) extended to L = 6 to 18 with the per-L table.
Usage (repository root): python code/checks/check_fib_mat2_identity_L6_18.py [L ...]    (default 6 8 10 12 14 16 18, about 2 min, 1 GB, no stored data needed)
"""
import io, re, time, contextlib
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np
import eth_mat2_identity as M

Ls = [int(a) for a in sys.argv[1:]] or [6, 8, 10, 12, 14, 16, 18]
rows = {}
t00 = time.time()
for L in Ls:
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        M.run(L)
    txt = buf.getvalue()
    print(txt, end="")
    w1 = re.search(r"WORST over blocks: max\|dE\| = (\S+), \|eps\|: (\S+), \|c2\|: (\S+), \|j\|: (\S+)", txt)
    w2 = re.search(r"WORST chiral pair: \|eps\|: (\S+), \|c2\|: (\S+), \|j\|: (\S+)", txt)
    # parity test of check_mat2_chiral_pairing.py (signed diagonals)
    tb = M.twisted_blocks(L, 1.25, (2, 3)); fiveL = 5 * L
    par = {'eps': [0, 0], 'c2': [0, 0], 'j': [0, 0]}
    for (i, m), (E, mats) in tb.items():
        if i != 2: continue
        E3, m3 = tb[(3, (fiveL - m) % fiveL)]
        for n in par:
            a = np.real(np.diag(mats[n])); b = np.real(np.diag(m3[n]))
            par[n][0] = max(par[n][0], np.max(abs(a - b))); par[n][1] = max(par[n][1], np.max(abs(a + b)))
    print(f"\n--- L = {L}: signed-diagonal parity test (sector (2,m) vs (3,5L-m)), as check_mat2_chiral_pairing.py ---")
    for n, v in par.items():
        print(f"  {n}: same-sign dev {v[0]:.1e}, opposite-sign dev {v[1]:.1e}")
    rows[L] = (w1.groups(), w2.groups(), par, time.time() - t0)
    print(f"  [L={L} wall time {time.time()-t0:.0f} s]", flush=True)

print("\n\n==== TABLE: worst residual per L and per observable ====")
print("Untwisted W_- vs twisted sector 1 (identity |O_tw| = |O_untw|, max over blocks and matrix elements)")
print(f"{'L':>3} {'max|dE|':>9} {'|eps|':>9} {'|c2|':>9} {'|j|':>9}   |  chiral pair (2,m)-(3,5L-m):  {'|eps|':>9} {'|c2|':>9} {'|j|':>9}   | parity: eps same-sign, c2 same-sign, j opposite-sign")
for L, (a, b, par, _) in rows.items():
    print(f"{L:>3} {a[0]:>9} {a[1]:>9} {a[2]:>9} {a[3]:>9}   |  {'':30}{b[0]:>9} {b[1]:>9} {b[2]:>9}   | {par['eps'][0]:.1e}  {par['c2'][0]:.1e}  {par['j'][1]:.1e}")
big = [L for L in rows if L <= 12]
fl = lambda x: max(float(x[i]) for L in Ls if L <= 12 for x in [rows[L][0]] for i in (1, 2, 3))
print("\nComparison with the bounds quoted in the Letter:")
print("  identity, worst over eps/c2/j and L<=12 : %.1e   (quoted 3e-14)" % max(float(rows[L][0][i]) for L in Ls if L <= 12 for i in (1, 2, 3)) if any(L <= 12 for L in Ls) else "")
print("  identity, worst over eps/c2/j and L<=18 : %.1e   (quoted 3e-11)" % max(float(rows[L][0][i]) for L in Ls for i in (1, 2, 3)))
print("  chiral pair, worst over eps/c2/j, all L : %.1e   (quoted 1e-12)" % max(float(rows[L][1][i]) for L in Ls for i in (0, 1, 2)))
print("  chiral pair, worst over eps/c2/j, L<=12 : %.1e" % max(float(rows[L][1][i]) for L in Ls if L <= 12 for i in (0, 1, 2)))
print(f"Total wall time {time.time()-t00:.0f} s")
