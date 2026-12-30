"""
Endpoint multiplets of the TWISTED open tau-string from ETH Gram matrices
-- the twisted-sector companion of eth_string_multiplets.py.

The untwisted analysis (eth_string_multiplets.py) never uses the momentum
label to assign charge: it builds the 16-dim dressing family O(w), w = vL (x) vR,
forms the entropy-weighted Gram G_ab[mu,nu] = e^{Sbar} mean conj(M^mu) M^nu over
the four sector-pair blocks (+,-)/(-,+)/(-,-)/(+,+), and reads the endpoint
content off the integer RANKS (13,13,15,5) and the pencil tiers.  The momentum
only decides WHICH blocks connect; the charge content is a categorical
measurement on the dressing space.

Here we repeat that measurement on the TWISTED defect chain (M = L+1).  Same 16
endpoint windows per end, same dressing space, so the same V_end =
(tau,1)+(1,taubar)+2(tau,taubar).  What changes: (i) the chain is the M=L+1
defect chain; (ii) the average is the twisted grade
    O_s[mu] = (1/5L) sum_n e^{-2pi i s n/5L} T^n S[mu] T^{-n}    (RAW, no Herm.),
paralleling orbit_avg of the untwisted script (which also does NOT Hermitize);
(iii) the connected blocks are twisted (sector, momentum) blocks, sector = m mod5
(0->W1=(tau,taubar), 2->W2=(tau,1), 3->W3=(1,taubar)).

The sharp check: the grade-s=1 charged block W2->W3 is (tau,1)->(1,taubar), and
among the tube charges ONLY (tau,taubar) takes W2->W3
  [ (tau,1)(x)(tau,taubar) = (1,taubar) + (tau,taubar) ],
so it carries EXACTLY the (tau,taubar) transport -- the twisted twin of the
untwisted charged block pm (W+->W-).  Prediction:
  * the twisted-block Gram RANKS reproduce the same V_end decomposition
    (same integers up to the translation null), assigning (tau,taubar) to the
    2->3 transport WITHOUT invoking the momentum residue;
  * the 2->3 pencil TIERS match the untwisted pm tiers -- the whole-Gram version
    of the cross-Hilbert f^2 result.

Run:  python eth_twstr_multiplets.py [L ...]
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE,
           os.path.join(_HERE, "..", "..", "exploration"),
           os.path.join(_HERE, "..", "..", "common", "code"),
           os.path.dirname(os.path.abspath(__file__))):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fib_syk_lib import phi                                    # noqa: E402
from twisted_sparse_stats import build_sparse                 # noqa: E402
from eth_charged_string import string_arc, window_pairs       # noqa: E402
from eth_string_multiplets import string_family               # noqa: E402  (16 dressings)
from eth_twisted_string import char_projector                 # noqa: E402

LAMBDA = 1.25
RES_OF = {1: 0, 2: 2, 3: 3}          # sector -> character residue m mod 5
SEC_OF = {0: 1, 2: 2, 3: 3}          # residue -> sector
# connected pairs (source sector i, target sector j, grade s) -- selection map
# gated to 1e-15 in eth_twisted_string; transports:
#   s=0 neutral (1,1); s=1: 2->3 and s=4: 3->2 carry (tau,taubar) [chiral pair]
SEC_PAIRS = [(1, 1, 0), (2, 2, 0), (3, 3, 0),
             (2, 3, 1), (3, 2, 4),
             (1, 2, 2), (3, 1, 2),
             (1, 3, 3), (2, 1, 3)]
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)


def grade_raw(S, T, L, classes):
    """RAW twisted grade (no Hermitization, paralleling orbit_avg):
    O_s = (1/5L) sum_n e^{-2pi i s n/5L} T^n S T^{-n}, for each s in classes."""
    fiveL = 5 * L
    acc = {s: sp.csr_matrix(S.shape, dtype=complex) for s in classes}
    X = S.astype(complex).tocsr()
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


def win(E, f=0.5):
    lo, hi = int((1 - f) / 2 * len(E)), int((1 + f) / 2 * len(E))
    return lo, hi


def gen_eigs(GA, GB, cut=1e-8):
    """Generalized eigenvalues of the pencil (GA, GB) on the range of GB."""
    w, U = la.eigh(GB)
    keep = w > cut * w.max()
    Ub = U[:, keep] / np.sqrt(w[keep])
    A = Ub.conj().T @ GA @ Ub
    return np.sort(la.eigvalsh(0.5 * (A + A.conj().T)))[::-1], int(keep.sum())


def rank_of(G, cut=1e-8):
    ev = la.eigvalsh(0.5 * (G + G.conj().T))
    return int(np.sum(ev > cut * ev.max()))


def run(L, r=None, lam=LAMBDA):
    print(f"\n=== twisted endpoint multiplets, L={L}, M={L + 1}, lam={lam} ===")
    t0 = time.time()
    ch, T, H = build_sparse(L, lam)
    M, D, fiveL = L + 1, ch.D, 5 * L
    if r is None:
        r = max(2, M // 3)
    a = 1
    print(f"  defect chain dim {D}, arc a={a} r={r}  ({time.time()-t0:.0f}s)")

    # --- 16 dressings on the defect chain; gate they sum to the bare string
    fam = string_family(M, ch.states, ch.index, a, r)
    keys = sorted(fam)
    bare = sum(fam.values())
    Sref = string_arc(M, ch.states, ch.index, a, r)
    gate("family sums to bare string_arc",
         sp.linalg.norm(bare - Sref) / sp.linalg.norm(Sref))

    # --- raw twisted grade of every dressing, all grades needed
    grades = sorted({s for _, _, s in SEC_PAIRS})
    Og = {key: grade_raw(fam[key], T, L, grades) for key in keys}
    print(f"  {len(keys)} dressings x {len(grades)} grades built "
          f"({time.time()-t0:.0f}s)")
    # sanity: raw grade is T-covariant, T O_s T^dag = e^{2pi i s/5L} O_s
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((D, 2)) + 1j * rng.standard_normal((D, 2))
    Tdag = T.getH().tocsr()
    Osum = {s: sum(Og[key][s] for key in keys) for s in grades}
    for s in grades:
        lhs = T @ (Osum[s] @ (Tdag @ Z))
        rhs = np.exp(2j * np.pi * s / fiveL) * (Osum[s] @ Z)
        cov = np.linalg.norm(lhs - rhs) / max(np.linalg.norm(Osum[s] @ Z), 1e-300)
        gate(f"T-covariance grade s={s}", cov)

    # --- twisted (sector, momentum) blocks: char projection -> eigh
    cache = {}

    def block(m):
        if m in cache:
            return cache[m]
        P = char_projector(T, L, m)
        w, V = np.linalg.eigh(0.5 * (P + P.conj().T))
        Q = V[:, w > 0.5]
        Hb = Q.conj().T @ (H @ Q)
        E, U = np.linalg.eigh(0.5 * (Hb + Hb.conj().T))
        cache[m] = (E, Q @ U)
        return cache[m]

    # --- Gram over the 16-dim dressing space for each connected block
    nb = len(keys)
    Gram, rho = {}, {}
    for i, j, s in SEC_PAIRS:
        G = np.zeros((nb, nb), dtype=complex)
        npair, rhos = 0, []
        for m in range(RES_OF[i], fiveL, 5):
            mt = (m + s) % fiveL
            assert mt % 5 == RES_OF[j]
            Em, Bm = block(m)
            Et, Bt = block(mt)
            if len(Em) < 4 or len(Et) < 4:
                continue
            lm, hm = win(Em)
            lt, ht = win(Et)
            Mst = []
            for key in keys:
                Msand = Bt.conj().T @ (Og[key][s] @ Bm)   # (nb_t, nb_m)
                Mst.append(Msand[lt:ht, lm:hm].ravel())
            Mst = np.array(Mst)                            # (16, win)
            G += Mst.conj() @ Mst.T
            npair += Mst.shape[1]
            rA = (hm - lm) / (Em[hm - 1] - Em[lm])
            rB = (ht - lt) / (Et[ht - 1] - Et[lt])
            rhos.append(np.sqrt(rA * rB))
        if npair == 0:
            continue
        G = 0.5 * (G + G.conj().T) * float(np.mean(rhos)) / npair
        Gram[(i, j, s)] = G
        rho[(i, j, s)] = float(np.mean(rhos))

    # --- report ranks (the categorical, integer readout)
    print("\n  block            transport      rank(G)/16")
    trans = {(1, 1, 0): "(1,1)", (2, 2, 0): "(1,1)", (3, 3, 0): "(1,1)",
             (2, 3, 1): "(tau,taubar)", (3, 2, 4): "(tau,taubar)",
             (1, 2, 2): "-> W2", (3, 1, 2): "-> W1",
             (1, 3, 3): "-> W3", (2, 1, 3): "-> W1"}
    ranks = {}
    for key in SEC_PAIRS:
        if key not in Gram:
            continue
        rk = rank_of(Gram[key])
        ranks[key] = rk
        i, j, s = key
        print(f"  W{i}->W{j} (s={s})   {trans[key]:>14}     {rk}")

    # --- pencil tiers.  The untwisted analog is (G_pm, G_mm): the charged
    # (tau,taubar) block over the NEUTRAL block of the (tau,taubar) sector.
    # On the twisted chain the (tau,taubar) sector is W1, so the true analog
    # reference is W1->W1 (rank 15) -- reproduces the "near-unity + suppressed
    # + zero" tier structure.  We also show the target-chiral reference.
    print("\n  pencil tiers of the charged (tau,taubar) block 2->3 (and 3->2):")
    for (i, j, s) in [(2, 3, 1), (3, 2, 4)]:
        if (i, j, s) not in Gram:
            continue
        for refkey in [(1, 1, 0), (j, j, 0)]:
            if refkey not in Gram:
                continue
            lam_t, nk = gen_eigs(Gram[(i, j, s)], Gram[refkey])
            print(f"    W{i}->W{j}(s={s}) / W{refkey[0]}->W{refkey[1]}(s=0)  "
                  f"[{nk} modes]:")
            print("      " + ", ".join(f"{x:.4f}" for x in lam_t))
    print(f"  done ({time.time()-t0:.0f}s)")
    return {"L": L, "ranks": ranks, "Gram": Gram}


if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]] or [12, 14]
    out = {}
    for L in Ls:
        out[L] = run(L)
    print("\n=== rank stability across L (block: rank/16) ===")
    allkeys = sorted({k for L in out for k in out[L]["ranks"]})
    for key in allkeys:
        row = "  ".join(f"L{L}:{out[L]['ranks'].get(key, '-')}" for L in out)
        print(f"  W{key[0]}->W{key[1]} (s={key[2]}):  {row}")
    print("\nUNTWISTED reference (eth_string_multiplets): "
          "(pm,mp,mm,pp) = (13,13,15,5)")
    print("ALL PASS" if not FAILS else "FAILURES: " + str(FAILS))
