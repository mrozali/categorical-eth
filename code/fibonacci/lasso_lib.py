"""
Shared machinery for the E_21 lasso-network search.

Spectral target: E_21 restricted to the (Q1, Vm) coordinate bases equals
U^dag, with U the canonical intertwiner of eth_doublet_we.build_doublet
(+ run_K_completion).  U pairs twisted momentum block k_t with untwisted
block k_u = -k_t; per block pair the target is (U^dag)_k = Qt^dag U^dag Qu.

Candidates X : H_untw(L) -> H_tw(L+1) are built from F/R data only:
seam insertions D_mu (eth_boundary_ops.insertion_family, 4 admissible
types), braid words on the twisted chain (R-symbols), and open tau-string
bodies (F-symbols, eth_charged_string.string_arc) on either side.  Each
bank entry is a 4-dim mu-multiplet (linear span over mu = arbitrary
endpoint dressing w).

Fit model ("global fit"): coefficients c_i shared across ALL momentum
blocks, per-block free complex scalar z_k:

    sum_i c_i B_k(X_i) = z_k (U^dag)_k        for every k,

Phi^2 = max_c  [ sum_k |<(U^dag)_k, M_k(c)>|^2 / n_k ]  /  ||M(c)||^2,
a generalized eigenproblem; Phi = 1 iff the network operator equals E_21
blockwise up to momentum-dependent complex normalization.

"""

import os
import sys
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


from fib_syk_lib import Chain, phi, A_KAUFF                     # noqa: E402
from eth_doublet_we import build_doublet, run_K_completion      # noqa: E402
from eth_boundary_ops import insertion_family, TYPES            # noqa: E402
from eth_charged_string import string_arc                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ state

def get_state(L, verbose=True):
    """build_doublet + K-completion; adds U_K and per-block target data."""
    state = build_doublet(L)
    U_K, kb, ka = run_K_completion(state, L)
    state["U_K"] = U_K
    state["K_before_after"] = (kb, ka)
    # per-block bases and targets
    blocks = []
    for b in state["block_info"]:
        Qt, Qu = b["Qt"], b["Qu"]           # coords: Q1-space / Vm-space
        tK = Qt.conj().T @ U_K.conj().T @ Qu    # (U_K^dag)_k : ku -> kt coords
        tH = Qt.conj().T @ state["U"].conj().T @ Qu
        blocks.append(dict(kt=b["kt"], ku=b["ku"], Qt=Qt, Qu=Qu,
                           n=Qt.shape[1], tK=tK, tH=tH,
                           Va=b["Va_b"], Vb=b["Vb_b"]))
    state["blocks"] = blocks
    if verbose:
        dims = [(b["kt"], b["ku"], b["n"]) for b in blocks]
        print(f"  [lasso_lib] block pairs (kt, ku=-kt, n): {dims}")
    return state


def matrix_unit_gates(state):
    """Gate: E12 E21 = E11, E21 E12 = E22, E12^2 = 0 at machine precision,
    for BOTH the H-only U and the K-completed U (embedded full matrices)."""
    Vm, Q1 = state["Vm"], state["Q1"]
    out = {}
    for tag, U in (("H-only", state["U"]), ("K-completed", state["U_K"])):
        E12 = Vm @ U @ Q1.conj().T          # H_tw -> H_untw
        E21 = E12.conj().T
        E11 = Vm @ Vm.conj().T
        E22 = Q1 @ Q1.conj().T
        r1 = np.linalg.norm(E12 @ E21 - E11)
        r2 = np.linalg.norm(E21 @ E12 - E22)
        out[tag] = (r1, r2)
        print(f"  [GATE {tag}] ||E12 E21 - E11|| = {r1:.2e}   "
              f"||E21 E12 - E22|| = {r2:.2e}")
    return out


# ------------------------------------------------------------- candidates

def braid_words(ch_t, nmax, dagger=False):
    """G(n) = g_{n-1} ... g_1 g_0 (dense), n = 1..nmax: the defect anyon
    braided past n physical anyons (over if dagger=False, under if True)."""
    D = ch_t.D
    out = {}
    G = np.eye(D, dtype=complex)
    for n in range(1, nmax + 1):
        g = ch_t.g(n - 1)
        g = g.getH().toarray() if dagger else g.toarray()
        G = g @ G
        out[n] = G.copy()
    return out


def build_bank(state, with_braids=True, with_strings=True,
               with_untw=True, verbose=True):
    """Candidate bank: {name: [X_mu, mu=0..3]} with X: H_untw -> H_tw dense.
    Every entry is the 4-dim seam-type multiplet with one extra dressing."""
    ch_u, ch_t = state["ch_u"], state["ch_t"]
    L, M = ch_u.M, ch_t.M
    fam = insertion_family(L, ch_u, ch_t)
    D_mu = [fam[mu].toarray().astype(complex) for mu in range(len(TYPES))]
    bank = {"bare": D_mu}

    if with_braids:
        for tag, dag in (("brP", False), ("brM", True)):
            Gs = braid_words(ch_t, M, dagger=dag)
            for n, G in Gs.items():
                bank[f"{tag}{n:02d}"] = [G @ X for X in D_mu]

    if with_strings:
        for a in (0, 1):
            for r in range(2, M + 1):
                if a == 1 and r == M:
                    continue
                S = string_arc(M, ch_t.states, ch_t.index, a, r)
                S = S.toarray().astype(complex)
                bank[f"sT{a}r{r:02d}"] = [S @ X for X in D_mu]

    if with_untw:
        for r in range(2, L + 1):
            Su = string_arc(L, ch_u.states, ch_u.index, 0, r)
            Su = Su.toarray().astype(complex)
            bank[f"sUr{r:02d}"] = [X @ Su for X in D_mu]

    if verbose:
        print(f"  [lasso_lib] bank: {len(bank)} mu-multiplets "
              f"({4 * len(bank)} candidates)")
    return bank


# ---------------------------------------------------------------- fitting

def block_restrict(state, X):
    """[B_k(X)] for all block pairs: B_k = Qt^dag (Q1^dag X Vm) Qu."""
    Vm, Q1 = state["Vm"], state["Q1"]
    Xblk = Q1.conj().T @ X @ Vm
    return [b["Qt"].conj().T @ Xblk @ b["Qu"] for b in state["blocks"]]


def occupancy(state, X):
    """Full momentum-transfer occupancy: W[it, iu] = ||Qt_i^dag Xblk Qu_j||_F^2
    over ALL (kt, ku) combinations (not just the U-pairing)."""
    Vm, Q1 = state["Vm"], state["Q1"]
    Xblk = Q1.conj().T @ X @ Vm
    bs = state["blocks"]
    W = np.zeros((len(bs), len(bs)))
    for i, bi in enumerate(bs):
        Yi = bi["Qt"].conj().T @ Xblk
        for j, bj in enumerate(bs):
            W[i, j] = np.linalg.norm(Yi @ bj["Qu"]) ** 2
    return W


def global_fit(state, Xs, target="K", rcond=1e-11):
    """Global fit over candidates Xs (list of full operators):
    max_c Phi^2(c) with per-block free z_k.  Returns dict with Phi, c, z_k,
    per-block cosines and residuals, effective #params."""
    key = "tK" if target == "K" else "tH"
    bs = state["blocks"]
    Blists = [block_restrict(state, X) for X in Xs]   # [cand][block]
    p = len(Xs)
    Gt = np.zeros((p, p), dtype=complex)
    Hm = np.zeros((p, p), dtype=complex)
    hks = []
    for kidx, b in enumerate(bs):
        n = b["n"]
        T = b[key]
        V = np.array([Bl[kidx].ravel() for Bl in Blists])    # p x n^2
        Gt += V.conj() @ V.T
        h = V.conj() @ T.ravel()                              # <B_i, T>
        hks.append(h)
        Hm += np.outer(h, h.conj()) / n
    # generalized eigenproblem on range(Gt)
    ev, W = np.linalg.eigh(Gt)
    keep = ev > rcond * ev.max()
    Wr = W[:, keep] / np.sqrt(ev[keep])
    Heff = Wr.conj().T @ Hm @ Wr
    q, u = np.linalg.eigh(0.5 * (Heff + Heff.conj().T))
    Phi2 = float(q[-1])
    c = Wr @ u[:, -1]
    # per-block numbers at optimal c
    cos_k, res_k, z_k, ns = [], [], [], []
    for kidx, b in enumerate(bs):
        n = b["n"]
        T = b[key]
        Mk = sum(ci * Bl[kidx] for ci, Bl in zip(c, Blists))
        nz = np.linalg.norm(Mk)
        ov = np.vdot(T, Mk)                    # <T, Mk>
        z = ov / n
        cos = abs(ov) / max(nz * np.sqrt(n), 1e-300)
        res = np.linalg.norm(Mk - z * T) / max(nz, 1e-300)
        cos_k.append(float(cos)); res_k.append(float(res))
        z_k.append(complex(z)); ns.append(n)
    neq = int(sum(n * n for n in ns))
    return dict(Phi=float(np.sqrt(max(Phi2, 0.0))), c=c,
                cos_k=cos_k, res_k=res_k, z_k=z_k, ns=ns,
                nparams=int(keep.sum()), neq=neq,
                baseline=float(np.sqrt(keep.sum() / neq)))


def per_block_span(state, Xs, target="K", rcond=1e-11):
    """Unstructured upper bound: per-block LS of the target onto
    span{B_k(X_i)} with FREE coefficients per block.  Returns per-block
    (omega_k, rank_k, n_k)."""
    key = "tK" if target == "K" else "tH"
    bs = state["blocks"]
    Blists = [block_restrict(state, X) for X in Xs]
    out = []
    for kidx, b in enumerate(bs):
        n = b["n"]
        T = b[key].ravel()
        V = np.array([Bl[kidx].ravel() for Bl in Blists])     # p x n^2
        G = V.conj() @ V.T
        h = V.conj() @ T
        ev, W = np.linalg.eigh(G)
        keep = ev > rcond * max(ev.max(), 1e-300)
        r = int(keep.sum())
        if r == 0:
            out.append((0.0, 0, n))
            continue
        Wr = W[:, keep] / np.sqrt(ev[keep])
        proj2 = float(np.linalg.norm(Wr.conj().T @ h) ** 2)
        omega = np.sqrt(proj2 / n)
        out.append((float(omega), r, n))
    return out


# ----------------------------------------------------- energy diagnostics

def energy_diag(state, Xs, c, kidx, target="K"):
    """In the paired H(1.25) eigenbases of block kidx: returns
    (diag of M(c), diag of target, energies?) -- for phase/magnitude
    profiles of the fitted candidate vs the target phases."""
    key = "tK" if target == "K" else "tH"
    b = state["blocks"][kidx]
    Va, Vb = b["Va"], b["Vb"]
    Bl = [block_restrict(state, X)[kidx] for X in Xs]
    Mk = sum(ci * Bi for ci, Bi in zip(c, Bl))
    Mee = Va.conj().T @ Mk @ Vb
    Tee = Va.conj().T @ b[key] @ Vb
    return np.diag(Mee), np.diag(Tee), Mee, Tee


def recognize(x, tol=5e-3):
    """Try to recognize |x| as phi^{p/4} and arg(x) as a multiple of pi/10.
    Returns a string or None."""
    if abs(x) < 1e-12:
        return "0"
    lp = np.log(abs(x)) / np.log(phi)
    p4 = round(lp * 4)
    ok_mag = abs(lp * 4 - p4) < tol * 4
    ang = np.angle(x) / np.pi * 10
    a10 = round(ang)
    ok_ang = abs(ang - a10) < tol * 20
    if ok_mag and ok_ang:
        s = f"phi^({p4}/4)"
        if a10 % 20:
            s += f" * e^(i pi {a10}/10)"
        return s
    return None
