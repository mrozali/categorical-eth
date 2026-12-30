"""Stage 1 (untwisted): transfer-matrix evaluation of F2_u = Tr[P_+ O P_- O].

O = (1/L) sum_d T^d Ssym T^{-d}, Ssym = (S(a=0,r) + S^T)/2 (bare-endpoint arc).
Identity used:  F2_u = (1/L) sum_d Tr[P_+ Ssym_d P_- Ssym_0]  ([P_pm, T] = 0),
P_+ = (W + 1/phi)/rt5, P_- = (phi - W)/rt5, rt5 = phi + 1/phi, so per d:

 Tr[P_+ X P_- Y] = ( phi Tr[WXY] - Tr[WXWY] + Tr[XY] - (1/phi) Tr[XWY] ) / 5.

Every factor is an aligned product of local link factors, so each trace is a
ring product of site matrices on stacked binary link variables (one line per
operator interface), with per-line Fibonacci admissibility (no adjacent 00).

Gates (all against independent sparse/dense lattice objects):
  g0: W_tau entrywise == product of WLoc            (L=8)
  g1: S(a,r) entrywise == product of local factors  (L=8, r=3,4)
  g2: each Tr[W^a Ssym_d W^b Ssym] == dense         (L=8, spot d)
  g3: F2_u(transfer) == F2_u(dense stage0)          (L=10,12, all r, rtol 1e-10)

Run: python ov_stage1_untw.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys, os, json, itertools
import numpy as np


phi = (1 + np.sqrt(5)) / 2
F = np.array([[1 / phi, 1 / np.sqrt(phi)],
              [1 / np.sqrt(phi), -1 / phi]])
HERE = os.path.dirname(os.path.abspath(__file__))
OVN = str(DATA_DIR / "fibonacci" / "overnight")   # stored overnight data in the data tree
FAILS = []

def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def wloc(xm, qm, xi, qi):
    """<x|W|x'> = prod_i wloc(x_{i-1}, x'_{i-1}, x_i, x'_i)  (eth_cmatrix_verify)."""
    if qi == 0 and xi == 0:
        return 0.0
    if qm == 1 and xi == 1:
        return F[qi, xm]
    return 1.0


def sfac(L, a, r, j, ym, xm, yj, xj):
    """Local factor of <y|S(a,r)|x> at site j (couples links j-1 -> j).
    Returns None if forbidden. Body links: {a..a+r-1} mod L; interior factor
    sites {a+1..a+r-1} mod L; outside body y=x; body pair (x,y)=(0,0) forbidden."""
    body = {(a + t) % L for t in range(r)}
    interior = {(a + t) % L for t in range(1, r)}
    for (lnk, x, y) in ((j - 1) % L, xm, ym), (j, xj, yj):
        if lnk in body:
            if x == 0 and y == 0:
                return None
        else:
            if x != y:
                return None
    if j in interior and xm == 1 and yj == 1:
        return F[xj, ym]
    return 1.0


# ------------------------------------------------- generic layered ring trace
def site_matrix(L, layers, j):
    """Site-j transfer matrix on stacked link variables.
    layers = list of ops; op = ("W",) | ("S", a, r) | ("ST", a, r).
    Line i = interface in front of op i; op i maps <c_i| op |c_{i+1 mod k}>.
    Matrix indexed [tuple(link j-1 bits), tuple(link j bits)], k lines."""
    k = len(layers)
    dim = 1 << k
    M = np.zeros((dim, dim))
    for pm in range(dim):
        prev = [(pm >> i) & 1 for i in range(k)]
        for cm in range(dim):
            cur = [(cm >> i) & 1 for i in range(k)]
            # per-line admissibility (no adjacent 00)
            if any(prev[i] == 0 and cur[i] == 0 for i in range(k)):
                continue
            val = 1.0
            for i, op in enumerate(layers):
                ip = (i + 1) % k
                if op[0] == "W":      # bra line i, ket line ip
                    val *= wloc(prev[i], prev[ip], cur[i], cur[ip])
                elif op[0] == "S":    # <y|S|x>: y = line i, x = line ip
                    f = sfac(L, op[1], op[2], j, prev[i], prev[ip], cur[i], cur[ip])
                    if f is None:
                        val = 0.0; break
                    val *= f
                elif op[0] == "ST":   # <y|S^T|x> = <x|S|y>: swap line roles
                    f = sfac(L, op[1], op[2], j, prev[ip], prev[i], cur[ip], cur[i])
                    if f is None:
                        val = 0.0; break
                    val *= f
                if val == 0.0:
                    break
            M[pm, cm] = val
    return M


def ring_trace(L, layers):
    Ms = [site_matrix(L, layers, j) for j in range(L)]
    P = Ms[0]
    for j in range(1, L):
        P = P @ Ms[j]
    return np.trace(P)


def trace_term(L, wa, wb, s1, s2, d, r):
    """Tr[W^wa (T^d S1 T^-d) W^wb S2_0]; s1, s2 in {"S","ST"}.
    Lattice identity (verified ov_debug_stage1.py): T^d S T^{-d} = arc at
    position a = (L-d) % L in the site_matrix labeling."""
    layers = []
    if wa: layers.append(("W",))
    layers.append((s1, (L - d) % L, r))
    if wb: layers.append(("W",))
    layers.append((s2, 0, r))
    return ring_trace(L, layers)


def F2_transfer(L, r):
    """F2_u = Tr[P_+ O P_- O] by transfer matrices."""
    tot = 0.0
    for d in range(L):
        for s1, s2 in itertools.product(("S", "ST"), repeat=2):
            t_11 = trace_term(L, 0, 0, s1, s2, d, r)          # Tr[X Y]
            t_W1 = trace_term(L, 1, 0, s1, s2, d, r)          # Tr[W X Y]
            t_1W = trace_term(L, 0, 1, s1, s2, d, r)          # Tr[X W Y]
            t_WW = trace_term(L, 1, 1, s1, s2, d, r)          # Tr[W X W Y]
            tot += 0.25 * (phi * t_W1 - t_WW + t_11 - t_1W / phi)
    return tot / (5 * L)


# ----------------------------------------------------------------- gates
def run_gates():
    import scipy.sparse as sp
    from fib_chain_L22 import build_Wtau, fib_states_int
    from eth_charged_string import string_arc, shift_perm, orbit_average

    L = 8
    states = fib_states_int(L)
    index = {int(s): i for i, s in enumerate(states)}
    N = len(states)
    cfg = np.array([[(int(s) >> i) & 1 for i in range(L)] for s in states])
    W = build_Wtau(L, states, verbose=False).toarray()

    # g0: W from wloc products
    Wt = np.zeros((N, N))
    for ii in range(N):
        for jj in range(N):
            v = 1.0
            for j in range(L):
                v *= wloc(cfg[ii, j - 1], cfg[jj, j - 1], cfg[ii, j], cfg[jj, j])
                if v == 0.0: break
            Wt[ii, jj] = v
    gate("g0: W_tau == prod wloc (L=8)", np.abs(Wt - W).max())

    # g1: S from local factors
    for r in (3, 4):
        S = string_arc(L, states, index, 0, r).toarray()
        St = np.zeros((N, N))
        for ii in range(N):      # bra y
            for jj in range(N):  # ket x
                v = 1.0
                for j in range(L):
                    f = sfac(L, 0, r, j, cfg[ii, j - 1], cfg[jj, j - 1],
                             cfg[ii, j], cfg[jj, j])
                    if f is None:
                        v = 0.0; break
                    v *= f
                St[ii, jj] = v
        gate(f"g1: S(r={r}) == prod sfac (L=8)", np.abs(St - S).max())

    # g2: individual traces, L=8, r=3, spot-check d and W-insertions
    T = shift_perm(L, states, index)
    Slat = string_arc(L, states, index, 0, 3).toarray()
    Td = T.toarray()
    for d in (0, 2, 5):
        Sd = np.linalg.matrix_power(Td, d) @ Slat @ np.linalg.matrix_power(Td.T, d)
        for wa, wb in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ref = Sd @ Slat
            if wb: ref = W @ ref                     # Tr[W^wa Sd W^wb S]
            Aref = Sd @ (W @ Slat if wb else Slat)
            Aref = (W @ Aref if wa else Aref)
            ref_tr = np.trace(Aref)
            tt = trace_term(L, wa, wb, "S", "S", d, 3)
            gate(f"g2: Tr[W^{wa} S_{d} W^{wb} S] (L=8,r=3)",
                 abs(tt - ref_tr) / max(abs(ref_tr), 1e-15))

    # g3: F2 vs stage0 dense
    fn = os.path.join(OVN, "data", "stage0.json")
    if os.path.exists(fn):
        with open(fn) as f:
            s0 = json.load(f)
        for Ls in ("10", "12"):
            if Ls not in s0["untw"]: continue
            for r_str, rec in s0["untw"][Ls]["r"].items():
                got = F2_transfer(int(Ls), int(r_str))
                ref = rec["F2_full"]
                gate(f"g3: F2_u transfer == dense (L={Ls}, r={r_str})",
                     abs(got - ref) / abs(ref))
    else:
        print("  [WARN] stage0.json not found; g3 skipped")
    print("ALL PASS" if not FAILS else f"FAILURES: {FAILS}")


if __name__ == "__main__":
    run_gates()
