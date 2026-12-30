"""Letter, section "Charged operators in the Fibonacci chain", subsection "Clebsch--Gordan structure", paragraph "Normalization": "every matrix element
that the categorical ETH predicts to vanish does vanish."
Enumerates the channels of the charged-operator section that selection rules forbid and prints the largest matrix
element between eigenstates (all eigenstates of the two blocks, no window) in each, next to the allowed channels.
Sector types (Z(Fib) = Fib x Fibbar):  W+ = (1,1), W- = (tau,taubar), W1 = (tau,taubar), W2 = (tau,1), W3 = (1,taubar).
A channel a -> b of an operator of definite charge nu is allowed iff b is in a x nu.
 Part A  defect-creating operators D: H_untw -> H_tw, sources W+- (momentum k != 0, L/2 as in eth_boundary_ops).
   A0: bare insertion, graded class s = 0..4: forbidden = classes 1, 4 into every sector, and class 0 -> W2,W3,
       class 2 -> W1,W3, class 3 -> W1,W2 (allowed: s = 0,2,3 -> W1,W2,W3).  Max over ALL twisted blocks of the sector.
   A1: the four operators of definite charge nu (dual frame of the caps, the right eigenvectors of Q), and for comparison the caps themselves as dressings,
       which mix charges (columns of the frame FR of b6_common: caps 1,2 = (tau,taubar), cap 3 = (tau,1), cap 4 = (1,taubar)), graded class matched to the target sector.
       Fusion-forbidden: nu=(tau,taubar): W+ -> W2, W3.  nu=(tau,1): W+ -> W1, W3 and W- -> W2.
       nu=(1,taubar): W+ -> W1, W2 and W- -> W3.
 Part B  open tau-string on the twisted chain (bare, equal-weight dressing, arc r = M//3), grades s = 0..4, every
   sector pair i -> j.  The kinematically connected pairs are those of eth_twisted_string.SEC_PAIRS (9 of the 45
   (i,j,s) combinations): all others are forbidden by the spin grade.
 NOT covered: the untwisted open string with definite-charge dressings (the dressing/cap convention of the string
   endpoints was not rebuilt here), and the string-body and local-operator commutation statements (check_string_commutators.py covers them).
Usage: python check_fib_forbidden_channels.py "12,14"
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
import numpy as np, scipy.sparse as sp
import eth_boundary_ops as EB
from eth_boundary_ops import untwisted_blocks_full, twisted_blocks_vec, insertion_family, graded_averages, SECTOR_CLASS
import b6_common as B6
from eth_twisted_string import twisted_graded, SEC_PAIRS
from eth_charged_string import string_arc
from twisted_sparse_stats import build_sparse

CLASS_OF = {1: 0, 2: 2, 3: 3}          # target sector -> graded class
NU = ["(tau,taubar) cap1", "(tau,taubar) cap2", "(tau,1)", "(1,taubar)"]
SRC = {"p": "W+", "m": "W-"}
# allowed targets (fusion rules) for the defect-creating operator of charge nu from source W+ / W-
ALLOWED = {0: {"p": {1}, "m": {1, 2, 3}}, 1: {"p": {1}, "m": {1, 2, 3}},
           2: {"p": {2}, "m": {1, 3}}, 3: {"p": {3}, "m": {1, 2}}}

def project_all(OBu, tb, j):
    """matrix elements B_t^dag (O B_u) for every twisted block (j, m): returns list of |M| arrays."""
    return [np.abs(b["B"].conj().T @ OBu) for (jj, m), b in tb.items() if jj == j]

def stats(arrs):
    if not arrs: return np.nan, np.nan
    mx = max(a.max() for a in arrs); rms = np.sqrt(np.mean(np.concatenate([a.ravel() ** 2 for a in arrs])))
    return mx, rms

def part_A(L):
    ch_u, T_u, ub = untwisted_blocks_full(L); ch_t, T_t, tb = twisted_blocks_vec(L)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0, 1, 2, 3, 4)) for mu in fam}
    print(f"\n--- A0: bare insertion, graded class s against target sector (max |M| over all eigenstate pairs, all twisted blocks of the sector; source k != 0, L/2) ---")
    print(f"{'class s':>8} {'source':>6} {'-> target':>9} {'status':>14} {'max |M|':>10} {'rms |M|':>10}")
    worstF = 0.0; allowed_rows = []
    for s in range(5):
        Obare = sum(Og[mu][s] for mu in fam)
        for w in ("p", "m"):
            for j in (1, 2, 3):
                arrs = []
                for k, u in ub.items():
                    arrs += project_all(Obare @ u["B" + w], tb, j)
                mx, rms = stats(arrs)
                allowed = (CLASS_OF[j] == s)
                if allowed: allowed_rows.append(mx)
                else: worstF = max(worstF, mx)
                print(f"{s:8d} {SRC[w]:>6} {'W%d' % j:>9} {'ALLOWED' if allowed else 'forbidden':>14} {mx:10.3e} {rms:10.3e}")
    print(f"  A0 summary: largest forbidden-channel element {worstF:.2e}; allowed channels max |M| range {min(allowed_rows):.2e} - {max(allowed_rows):.2e}")
    FRi = np.linalg.inv(B6.FR)
    worstF1, allowed1 = 0.0, []
    for zname, Z in (("A1a: DUAL frame inv(FR)^dagger (the operators D_alpha that project the bare insertion on the caps)", FRi.conj().T),
                     ("A1b: LITERAL frame columns FR[:,alpha] used directly as dressing vectors", B6.FR)):
        print(f"\n--- {zname}; graded class matched to the target sector ---")
        print(f"{'nu (frame column)':>20} {'source':>6} {'-> target':>9} {'fusion':>10} {'max |M|':>10} {'rms |M|':>10}")
        wf, al = 0.0, []
        for a in range(4):
            for w in ("p", "m"):
                for j in (1, 2, 3):
                    O = sum(Z[mu, a] * Og[mu][CLASS_OF[j]] for mu in fam)
                    arrs = []
                    for k, u in ub.items():
                        arrs += project_all(O @ u["B" + w], tb, j)
                    mx, rms = stats(arrs)
                    allowed = j in ALLOWED[a][w]
                    if allowed: al.append(mx)
                    else: wf = max(wf, mx)
                    print(f"{NU[a]:>20} {SRC[w]:>6} {'W%d' % j:>9} {'ALLOWED' if allowed else 'forbidden':>10} {mx:10.3e} {rms:10.3e}")
        print(f"  {zname[:3]} summary: largest fusion-forbidden element {wf:.2e}; allowed channels max |M| range {min(al):.2e} - {max(al):.2e}")
        if zname.startswith("A1a"): worstF1, allowed1 = wf, al
    # convention variants: which dressing vectors are the definite-charge ones?  (reported for transparency, none is preferred)
    print("\n--- A1 variants: other readings of 'the dressing of definite charge' (summary only: largest forbidden / smallest allowed max|M|) ---")
    variants = {"frame columns (as above)": B6.FR, "conj(frame columns)": B6.FR.conj(),
                "dual frame inv(FR)^dagger": FRi.conj().T, "dual frame inv(FR)^T": FRi.T}
    for vname, Z in variants.items():
        for swap in (False, True):
            allow = {0: ALLOWED[0], 1: ALLOWED[1], 2: ALLOWED[3 if swap else 2], 3: ALLOWED[2 if swap else 3]}
            fb, al = 0.0, []
            for a in range(4):
                for w in ("p", "m"):
                    for j in (1, 2, 3):
                        O = sum(Z[mu, a] * Og[mu][CLASS_OF[j]] for mu in fam)
                        mx = max(x.max() for k, u in ub.items() for x in project_all(O @ u["B" + w], tb, j))
                        if j in allow[a][w]: al.append(mx)
                        else: fb = max(fb, mx)
            print(f"   {vname:>28}, caps (tau,1)/(1,taubar) {'swapped' if swap else 'as listed':>9}: largest forbidden {fb:.2e}, smallest allowed {min(al):.2e}")
    return worstF, worstF1, allowed_rows, allowed1

def part_B(L):
    ch_t, T_t, H_t = build_sparse(L, EB.LAMBDA); M = L + 1; fiveL = 5 * L
    _, _, tb = twisted_blocks_vec(L)
    r = max(2, M // 3)
    S = string_arc(M, ch_t.states, ch_t.index, 1, r).astype(complex)
    Og = twisted_graded(S, T_t, L, classes=(0, 1, 2, 3, 4))
    print(f"\n--- B: twisted open tau-string, M={M}, arc r={r}, grade s, sector pair i -> j (max |M| over all eigenstate pairs and all block pairs) ---")
    allowed = {(i, j, s) for i, j, s in SEC_PAIRS}
    res = {}
    for s in range(5):
        for (i, m), bi in tb.items():
            OB = Og[s] @ bi["B"]
            for (j, m2), bj in tb.items():
                x = np.abs(bj["B"].conj().T @ OB)
                key = (i, j, s)
                mx, ss, n = res.get(key, (0.0, 0.0, 0))
                res[key] = (max(mx, x.max()), ss + (x ** 2).sum(), n + x.size)
    print(f"{'i->j':>6} {'s':>2} {'status':>20} {'max |M|':>10} {'rms |M| (all block pairs)':>26}")
    worstF = 0.0; allowed_mx = []
    for s in range(5):
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                mx, ss, n = res[(i, j, s)]; ok = (i, j, s) in allowed
                if ok: allowed_mx.append(mx)
                else: worstF = max(worstF, mx)
                print(f"{i}->{j:>4} {s:2d} {'kinematically allowed' if ok else 'forbidden by grade':>20} {mx:10.3e} {np.sqrt(ss/n):26.3e}")
    print(f"  B summary: largest forbidden element {worstF:.2e}; the 9 allowed (i,j,s): max |M| range {min(allowed_mx):.2e} - {max(allowed_mx):.2e}")
    return worstF, allowed_mx

if __name__ == "__main__":
    Ls = [int(x) for x in sys.argv[1].replace("+", ",").split(",")]; t0 = time.time()
    for L in Ls:
        print(f"\n================ L = {L} ================")
        part_A(L); part_B(L)
        print(f"[L={L}: {time.time()-t0:.0f}s]", flush=True)
    print(f"\nTOTAL runtime {time.time()-t0:.0f}s")
