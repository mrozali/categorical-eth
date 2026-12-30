"""
The open tau-string in the TWISTED sector -- a charged (sector-changing)
string operator living ON the marked-defect chain (M = L+1), the "double
defect" companion of the untwisted open string of eth_charged_string.py.

Construction.  Take the same bare open tau-string S = string_arc(M, ., a, r)
(F-product on body links, transparent body, endpoint charge), now on the
M = L+1 defect chain, and SPIN-GRADED orbit-average it with the TWISTED
translation T = g0^{-1} tau_cyc (which generates Z_{5L}):

    O_s = (1/5L) sum_{n=0}^{5L-1} e^{-2 pi i s n / 5L} T^n [(S+S^dag)/2] T^{-n}.

Unlike the untwisted string (plain T-average, s=0, connecting W+ <-> W- at
fixed momentum), on the defect chain the character momentum m ALREADY carries
the sector (sector <-> m mod 5 in {0,2,3}: 1<->0, 2<->2, 3<->3).  So the s=0
average is sector-DIAGONAL (neutral within each twisted sector), and the
sector-CHANGING (charged) operators are the s != 0 grades: T O_s T^{-1} =
e^{2 pi i s/5L} O_s shifts m -> m+s, i.e. residue c -> (c+s) mod 5.  Requiring
both endpoints non-empty gives the kinematic selection

    s mod 5 = 1 : 2 -> 3      s mod 5 = 4 : 3 -> 2     (chiral pair, charged)
    s mod 5 = 2 : 1 -> 2, 3 -> 1
    s mod 5 = 3 : 1 -> 3, 2 -> 1

WHICH s actually survive is fixed by the tau-charge of the string and is
measured here (the selection-map gate), exactly as the empty spin classes were
for defect creation (eth_boundary_ops).

Gates (this file, small-L dense): T-covariance T O_s T^dag = e^{2pi i s/5L} O_s;
transparency profile ||[S, e_k]|| (body transparent, charge at endpoints);
the ||O_s|| selection map; s=0 Hermiticity.  Matrix-element statistics across
the connected sectors (GOE class, strength vs r) are the large-L Fir job
(frugal driver), the twisted counterpart of eth_charged_string's battery.

Run:  python eth_twisted_string.py [L]
"""
import numpy as np
import scipy.sparse as sp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.getcwd(),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.join(_HERE, "..", "..", "exploration")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import phi, fib                          # noqa: E402
from twisted_sparse_stats import build_sparse             # noqa: E402  (twisted chain)
from eth_charged_string import (string_arc, window_pairs,  # noqa: E402
                                 small_omega)              # (bare string + stats)

LAMBDA = 1.25
SECTOR_OF = {0: 1, 2: 2, 3: 3}     # character residue m mod 5 -> tube sector
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def twisted_graded(S, T, L, classes):
    """O_s = (1/5L) sum_n e^{-2pi i s n/5L} T^n [(S+S^dag)/2] T^{-n} for each s
    in classes.  T is unitary so T^{-1} = T^dag (NOT T.T -- T is complex)."""
    fiveL = 5 * L
    Ssym = (0.5 * (S + S.getH())).tocsr()
    acc = {s: sp.csr_matrix(S.shape, dtype=complex) for s in classes}
    X = Ssym.astype(complex).tocsr()
    Tdag = T.getH().tocsr()
    for n in range(fiveL):
        for s in classes:
            acc[s] = acc[s] + np.exp(-2j * np.pi * s * n / fiveL) * X
        if n < fiveL - 1:
            X = (T @ X @ Tdag).tocsr()
            if X.nnz:
                X.data[np.abs(X.data) < 1e-13 * np.abs(X.data).max()] = 0
                X.eliminate_zeros()
    return {s: (A / fiveL).tocsr() for s, A in acc.items()}


def char_projector(T, L, m):
    """Dense character-momentum-m projector P_m = (1/5L) sum_n e^{-i n th} T^n
    (small-L only; used for the sector-resolved selection map)."""
    fiveL = 5 * L
    th = 2 * np.pi * m / fiveL
    D = T.shape[0]
    P = np.zeros((D, D), dtype=complex)
    Tn = sp.identity(D, dtype=complex, format="csr")
    for n in range(fiveL):
        P += np.exp(-1j * th * n) * Tn.toarray()
        Tn = (T @ Tn).tocsr()
    return P / fiveL


# ---------------------------------------------------- channel statistics
#
# The selection map (measured above, gated to 1e-15): sector <-> residue
# m mod 5 is {1: 0, 2: 2, 3: 3}; grade s shifts m -> m+s, connecting:
#   s=0 : 1->1, 2->2, 3->3 (neutral, within-sector)
#   s=1 : 2->3        s=4 : 3->2      (charged chiral pair)
#   s=2 : 1->2, 3->1
#   s=3 : 1->3, 2->1
SEC_PAIRS = [(1, 1, 0), (2, 2, 0), (3, 3, 0),
             (2, 3, 1), (3, 2, 4),
             (1, 2, 2), (3, 1, 2),
             (1, 3, 3), (2, 1, 3)]
RES_OF = {1: 0, 2: 2, 3: 3}          # sector -> residue m mod 5


def channel_stats(L, r=None, lam=LAMBDA):
    """DENSE reference for the twisted charged-string channel statistics
    For each connected sector pair
    (i -> j, grade s) of the selection map: builds every twisted (sector,
    momentum) block by DENSE character projection (char_projector -> eigh,
    keep eigenvalue > 0.5 -> Q_m; Hb = Q_m^H H Q_m -> eigh -> E, B_m = Q_m U);
    for every source momentum m in sector i (m % 5 == residue(i)) forms the
    rectangular sandwich M = B_{m+s}^H (O_s B_m), windows the CENTRAL 50% of
    BOTH blocks (window_pairs, exactly the eth_charged_string convention),
    and pools |M|^2 and omega over all such m.  Reports, per sector pair, the
    Gamma statistic (mean|M|^2 / mean|M|^2... -> pi/2 for real-Gaussian/GOE,
    small_omega) and the entropy-weighted strength e^{Sbar} mean|M|^2.
    Includes the neutral s=0 within-sector channel (diag_skip=True, as the
    "mm"/"pp" channels of eth_charged_string.channel_data).

    Validated against the frugal driver eth_twisted_string_lowmem.py
    (measure/reduce modes) to ~1e-8 in Gamma/strength."""
    print(f"\n=== twisted string channel stats (DENSE), L={L}, M={L + 1}, "
          f"lambda={lam} ===")
    t0 = time.time()
    ch, T, H = build_sparse(L, lam)
    M, D = L + 1, ch.D
    fiveL = 5 * L
    if r is None:
        r = max(2, M // 3)
    a = 1
    S = string_arc(M, ch.states, ch.index, a, r).astype(complex)
    Og = twisted_graded(S, T, L, classes=(0, 1, 2, 3, 4))
    print(f"  chain (dim {D}) + string (r={r}) + graded O_s built "
          f"({time.time() - t0:.0f}s)")

    cache = {}

    def block(m):
        if m in cache:
            return cache[m]
        P = char_projector(T, L, m)
        w, V = np.linalg.eigh(0.5 * (P + P.conj().T))
        Q = V[:, w > 0.5]
        Hb = Q.conj().T @ (H @ Q)
        Hb = 0.5 * (Hb + Hb.conj().T)
        E, U = np.linalg.eigh(Hb)
        B = Q @ U
        cache[m] = (E, B)
        return E, B

    results = {}
    print(f"\n  {'sector-pair':>11} | {'s':>2} | {'Gamma':>8} | "
          f"{'strength':>10} | npairs")
    for i, j, s in SEC_PAIRS:
        oms, o2s, rhos, nspacs, spans = [], [], [], [], []
        for m in range(RES_OF[i], fiveL, 5):
            mt = (m + s) % fiveL
            assert mt % 5 == RES_OF[j], (i, j, s, m, mt)
            Em, Bm = block(m)
            Emt, Bmt = block(mt)
            if len(Em) < 4 or len(Emt) < 4:
                continue
            Msand = Bmt.conj().T @ (Og[s] @ Bm)         # (nb_t, nb_m)
            om, o2 = window_pairs(Emt, Em, Msand, diag_skip=(s == 0))
            oms.append(om)
            o2s.append(o2)
            rA = 0.5 * len(Em) / (Em[int(0.75 * len(Em))]
                                  - Em[int(0.25 * len(Em))])
            rB = 0.5 * len(Emt) / (Emt[int(0.75 * len(Emt))]
                                  - Emt[int(0.25 * len(Emt))])
            rhos.append(np.sqrt(rA * rB))
            nspacs.append(len(Emt))
            spans.append(Emt[-1] - Emt[0])
        if not oms:
            print(f"  {i}->{j:>9} | {s:>2} |    -- (no connected blocks)")
            continue
        om = np.concatenate(oms)
        o2 = np.concatenate(o2s)
        rho_bar = float(np.mean(rhos))
        nspac = int(np.mean(nspacs))
        span = float(np.mean(spans))
        _, gam = small_omega(om, o2, nspac // 2, span / 2)
        strength = rho_bar * float(np.nanmean(o2))
        results[(i, j, s)] = {"gamma": gam, "strength": strength,
                              "npairs": len(om)}
        print(f"  {i}->{j:>9} | {s:>2} | {gam:>8.4f} | {strength:>10.3e} | "
              f"{len(om)}")
    print(f"  done ({time.time() - t0:.0f}s)")
    return results


def run(L):
    print(f"\n=== twisted open string, M = L+1 = {L + 1}, lambda = {LAMBDA} ===")
    t0 = time.time()
    ch, T, H = build_sparse(L, LAMBDA)
    M, D = L + 1, ch.D
    fiveL = 5 * L
    print(f"  twisted chain: M={M} sites, dim {D}  ({time.time()-t0:.0f}s)")

    # --- bare string on the defect chain (body away from the seam at site 0)
    r = max(2, M // 3)
    a = 1
    S = string_arc(M, ch.states, ch.index, a, r).astype(complex)

    # --- transparency: body links transparent, charge at the endpoints
    prof = np.array([sp.linalg.norm(S @ (ch.e(k) / phi) - (ch.e(k) / phi) @ S)
                     / sp.linalg.norm(S) for k in range(M)])
    body_int = [(a + t) % M for t in range(1, r - 1)]
    interior = prof[body_int].max() if body_int else 0.0
    print(f"  transparency (a={a}, r={r}): interior body max {interior:.2e}, "
          f"endpoints {prof[[a, (a + r - 1) % M]].max():.2f}")
    gate("string body transparent (interior)", float(interior), tol=1e-12)

    # --- spin-graded operators + T-covariance
    Og = twisted_graded(S, T, L, classes=(0, 1, 2, 3, 4))
    rng = np.random.default_rng(0)
    Z = (rng.standard_normal((D, 3)) + 1j * rng.standard_normal((D, 3)))
    Tdag = T.getH().tocsr()
    for s in range(5):
        O = Og[s]
        # T O_s T^dag = e^(2pi i s/5L) O_s  =>  T (O (T^dag Z)) = e^(iph) (O Z)
        lhs = T @ (O @ (Tdag @ Z))
        rhs = np.exp(2j * np.pi * s / fiveL) * (O @ Z)
        cov = np.linalg.norm(lhs - rhs) / max(np.linalg.norm(O @ Z), 1e-300)
        gate(f"T-covariance  T O_{s} T^dag = e^(2pi i {s}/5L) O_{s}", cov)
    gate("s=0 Hermitian", sp.linalg.norm(Og[0] - Og[0].getH())
         / max(sp.linalg.norm(Og[0]), 1e-300))

    # --- SELECTION MAP: ||O_s|| and its sector-resolved content ||P_c' O_s P_c||
    print("  selection map  ||O_s||  and dominant sector shift(s):")
    # sector projectors (sum of character projectors over each residue class)
    ms = [m for m in range(fiveL) if m % 5 in SECTOR_OF]
    Pm = {m: char_projector(T, L, m) for m in ms}
    Psec = {}
    for c, i in SECTOR_OF.items():
        Psec[i] = sum(Pm[m] for m in ms if m % 5 == c)
    for s in range(5):
        Os = Og[s].toarray()
        nrm = np.linalg.norm(Os)
        conns = []
        for ci, i in SECTOR_OF.items():
            for cj, j in SECTOR_OF.items():
                w = np.linalg.norm(Psec[j] @ Os @ Psec[i])
                if w > 1e-9 * max(nrm, 1e-30):
                    conns.append(f"{i}->{j}:{w/max(nrm,1e-30):.2f}")
        print(f"    s={s} (mod5={s%5}): ||O_s||={nrm:.3e}  "
              f"[{', '.join(conns) if conns else 'annihilates'}]")

    print(f"  done ({time.time()-t0:.0f}s)")
    print("ALL PASS" if not FAILS else "FAILURES: " + str(FAILS))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "channels":
        for L in (int(a) for a in (sys.argv[2:] or [10, 12])):
            channel_stats(L)
    else:
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
