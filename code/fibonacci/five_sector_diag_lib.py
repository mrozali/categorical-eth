"""Large-L drivers for the five-sector diagonal of the bare r=6 open tau-string.

Untwisted (W+-):  copy of eth_string_diag_lowmem.py's per-k pattern
  (momentum_basis_sparse + eigh) but (i) k = 0..L/2 stored PER k, (ii) a ROBUST
  W_tau labeller: flux_labels uses ONE reference config x* and drops every
  eigenstate whose amplitude at x* is too small to give a clean +phi/-1/phi
  ratio (~4-5% of states in the stored string-diagonal files); here we use up to NREF
  reference configs and, per eigenstate, the one with the largest |psi(x*)|.
  The script's original single-x* labels are stored too ('clean1'), so the
  stored files can be reproduced exactly.

Twisted (W1, W2, W3): (sector, m) Z_{5L} character blocks of T_tw = g0^dag tau
  on the M = L+1 chain, built by the 5L-term character sum of a random probe
  (numba-parallel sparse T apply, column-chunked), then Rayleigh-Ritz in the
  NON-orthonormal probe span: G = X^H X, Hx = X^H H X, Sx = X^H Ssym X (three
  D x ncols^2 gemms), rank cut on G, eigh in the small space.  Since every
  block eigenstate is a T_tw eigenstate, diag(O_0) = diag(Ssym) exactly (gated
  at small L in check_smallL.py), so the bare Ssym is used.
"""
import os, sys, time, resource
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from numba import njit, prange

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..")]           # code/fibonacci/ and code/ (repo_paths)
from repo_paths import DATA_DIR  # noqa: E402

from fib_syk_lib import phi, fib                                        # noqa
from fib_chain_L22 import build_H_sparse, wtau_row                      # noqa
from fib_eth_lowmem import (fib_states_recursive, momentum_orbits,      # noqa
                            momentum_basis_sparse, eigh_lowmem, Fttt)
from fib_eth_twisted_lowmem import build_twisted                        # noqa
from eth_charged_string import string_arc                               # noqa

LAM = 1.25
WFRAC, CUT = 0.5, 6.0
FIVE = DATA_DIR / "fibonacci" / "five_sector"          # outputs of this campaign
SCR = str(FIVE / "blocks")                              # per-block pickles (resume-safe, not archived)


def ensure_scratch():
    os.makedirs(SCR, exist_ok=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


# ------------------------------------------------------------- numba kernels

@njit(parallel=True, cache=True)
def csr_mm(indptr, indices, data, X, out):
    """out = A @ X  (A csr, X (n, c) complex, out (m, c))."""
    nr = out.shape[0]; c = X.shape[1]
    for i in prange(nr):
        for q in range(c):
            out[i, q] = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]; a = data[p]
            for q in range(c):
                out[i, q] += a * X[j, q]


@njit(parallel=True, cache=True)
def t_step(indptr, indices, data, cur, new, acc, ph):
    """new = T @ cur ; acc += ph * new   (fused)."""
    nr = new.shape[0]; c = cur.shape[1]
    for i in prange(nr):
        for q in range(c):
            new[i, q] = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]; a = data[p]
            for q in range(c):
                new[i, q] += a * cur[j, q]
        for q in range(c):
            acc[i, q] += ph * new[i, q]


def spmm(A, X, out=None):
    if out is None:
        out = np.empty((A.shape[0], X.shape[1]), dtype=complex)
    csr_mm(A.indptr, A.indices, A.data, X, out)
    return out


# ---------------------------------------------------------------- strings

def cached_string(tag, M, states, index, a, r):
    ensure_scratch()
    fn = os.path.join(SCR, f"tdiag_string_{tag}_M{M}_a{a}_r{r}.npz")
    if os.path.exists(fn):
        return sp.load_npz(fn).tocsr()
    t0 = time.time()
    S = string_arc(M, states, index, a, r).tocsr()
    sp.save_npz(fn, S)
    print(f"  string {tag} M={M} built nnz={S.nnz} ({time.time()-t0:.0f}s)", flush=True)
    return S


# ============================================================ UNTWISTED

def robust_labels(V, U, states, L, row_col, row_amp, nref=12):
    """W_tau eigenvalue of every block eigenstate psi_n = V U[:, n] using up to
    nref lowest-tau-weight reference configs; per state the reference with the
    largest |psi(x*)| is used.  Also returns the single-x* labels of
    fib_eth_lowmem.flux_labels (ref 0 = its x*) for reproducing the stored files."""
    supp = np.where(row_col >= 0)[0]
    pc = np.array([bin(int(states[i])).count("1") for i in supp])
    order = np.argsort(pc, kind="stable")
    refs, seen = [], set()
    for o in order:                       # one reference per ORBIT (column)
        c = int(row_col[supp[o]])
        if c in seen:
            continue
        seen.add(c); refs.append(supp[o])
        if len(refs) == nref:
            break
    assert refs[0] == supp[np.argmin(pc)]
    nb = U.shape[1]
    best_den = np.zeros(nb); w_best = np.full(nb, np.nan + 0j); w_first = None
    for x in refs:
        ys, vals = wtau_row(L, int(states[x]), states, Fttt)
        yc = row_col[ys]; keep = yc >= 0
        ys, vals, yc = ys[keep], vals[keep], yc[keep]
        numer = (vals * row_amp[ys]) @ U[yc, :]
        denom = row_amp[x] * U[row_col[x], :]
        w = numer / denom
        if w_first is None:
            w_first = w
        upd = np.abs(denom) > best_den
        best_den[upd] = np.abs(denom[upd]); w_best[upd] = w[upd]
    def lab(w):
        plus = np.abs(w - phi) < 1e-5; minus = np.abs(w + 1 / phi) < 1e-5
        return np.where(plus, 1, np.where(minus, -1, 0))
    return lab(w_best), lab(w_first), best_den


def untwisted_run(L, r=6, kset=None, verbose=True):
    t0 = time.time()
    states = fib_states_recursive(L)
    D = states.size
    index = {int(s): i for i, s in enumerate(states)}
    H = build_H_sparse(L, LAM, states).astype(complex)
    S = cached_string("untw", L, states, index, 0, r)
    Ssym = (0.5 * (S + S.T)).astype(complex).tocsr()
    orbits, _ = momentum_orbits(states, L)
    if verbose:
        print(f"[untw L={L}] D={D} built ({time.time()-t0:.0f}s) rss {rss_gb():.1f}GB", flush=True)
    out = {}
    ks = range(0, L // 2 + 1) if kset is None else kset
    for k in ks:
        tk = time.time()
        Vm, row_col, row_amp = momentum_basis_sparse(orbits, k, L, D)
        if Vm is None:
            continue
        Vh = Vm.conj().T.tocsr()
        Hb = (Vh @ (H @ Vm)).toarray(); Hb = 0.5 * (Hb + Hb.conj().T)
        E, U = eigh_lowmem(Hb, overwrite_a=True); del Hb
        Sk = (Vh @ (Ssym @ Vm)).toarray()
        Ob = U.conj().T @ (Sk @ U); del Sk
        Ob = 0.5 * (Ob + Ob.conj().T)
        lab, lab1, den = robust_labels(Vm, U, states, L, row_col, row_amp)
        del U
        rec = {"nb": len(E), "nunl": int((lab == 0).sum()), "nunl1": int((lab1 == 0).sum())}
        for s, t in ((1, "p"), (-1, "m")):
            idx = np.where(lab == s)[0]
            Es = E[idx]; o = np.argsort(Es); idx = idx[o]; Es = Es[o]
            Mx = Ob[np.ix_(idx, idx)]
            d = np.real(np.diag(Mx)).copy()
            sd2, nd, o2 = window_stats(Es, d, Mx)
            rec[t] = {"E": Es, "d": d, "clean1": (lab1[idx] == s),
                      "sd2": sd2, "nd": nd, "o2": o2}
        out[k] = rec
        if verbose:
            print(f"  k={k:2d} nb={len(E)} W+/W-={len(rec['p']['E'])}/{len(rec['m']['E'])} "
                  f"unlabelled robust={rec['nunl']} single-x*={rec['nunl1']} "
                  f"({time.time()-tk:.0f}s, rss {rss_gb():.1f}GB)", flush=True)
    return out


def window_stats(Es, d, Mx):
    """sd2 sum / count and |O_mn|^2 small-omega list in the central-50% window
    (exactly eth_string_diag_lowmem.py)."""
    n = len(Es)
    if n < 12:
        return 0.0, 0, np.array([])
    lo, hi = int((1 - WFRAC) / 2 * n), int((1 + WFRAC) / 2 * n)
    sd2 = 0.5 * np.sum(np.abs(np.diff(d[lo:hi])) ** 2)
    nd = hi - lo - 1
    Ew, Mw = Es[lo:hi], Mx[lo:hi, lo:hi]
    om = np.abs(Ew[:, None] - Ew[None, :]); iu = np.triu_indices(len(Ew), 1)
    cut = CUT * (Ew[-1] - Ew[0]) / max(len(Ew), 1)
    o2 = (np.abs(Mw[iu]) ** 2)[om[iu] < cut]
    return float(sd2), int(nd), o2


# ============================================================== TWISTED

def twisted_ctx(L, r=6, a=1):
    t0 = time.time()
    ch, T, H = build_twisted(L, LAM)
    S = cached_string("tw", ch.M, ch.states, ch.index, a, r)
    Ssym = (0.5 * (S + S.getH())).astype(complex).tocsr()
    T = T.tocsr(); H = H.tocsr()
    for A in (T, H, Ssym):
        A.sort_indices()
    print(f"[tw L={L}] M={ch.M} D={ch.D} nnz T/H/S per row = {T.nnz/ch.D:.2f}/"
          f"{H.nnz/ch.D:.1f}/{Ssym.nnz/ch.D:.1f} ({time.time()-t0:.0f}s) rss {rss_gb():.1f}GB",
          flush=True)
    return {"L": L, "ch": ch, "T": T, "Tdag": T.getH().tocsr(), "H": H, "S": Ssym, "D": ch.D}


SEC_OF = {0: 1, 2: 2, 3: 3}


def char_probe(ctx, m, ncols, rng, sweep_bytes=1.5e9):
    """X = P_m R (D x ncols), P_m = (1/5L) sum_n e^{-i th n} T^n (normalisation
    irrelevant), R complex Gaussian; column-chunked fused numba sweep."""
    L, D, T = ctx["L"], ctx["D"], ctx["T"]
    fiveL = 5 * L
    th = 2 * np.pi * m / fiveL
    X = np.empty((D, ncols), dtype=complex)
    cw = max(16, min(ncols, int(sweep_bytes / (16 * D))))
    for c0 in range(0, ncols, cw):
        c1 = min(c0 + cw, ncols)
        cur = np.empty((D, c1 - c0), dtype=complex)
        rng.standard_normal(out=cur.view(np.float64))      # no real temporaries
        acc = cur.copy()
        new = np.empty_like(cur)
        for n in range(1, fiveL):
            t_step(T.indptr, T.indices, T.data, cur, new, acc, np.exp(-1j * th * n))
            cur, new = new, cur
        X[:, c0:c1] = acc
        del acc
    del cur, new
    return X


def rr_products(ctx, X, chunk_bytes=1.2e9):
    """G = X^H X, Hx = X^H H X, Sx = X^H Ssym X (ncols x ncols)."""
    D, nc = X.shape
    H, S = ctx["H"], ctx["S"]
    G = np.empty((nc, nc), dtype=complex); Hx = np.empty_like(G); Sx = np.empty_like(G)
    cw = max(16, min(nc, int(chunk_bytes / (16 * D))))
    Y = np.empty((D, cw), dtype=complex)
    for c0 in range(0, nc, cw):
        c1 = min(c0 + cw, nc); w = c1 - c0
        Xc = np.ascontiguousarray(X[:, c0:c1])
        Yv = Y[:, :w]
        for A, out in ((None, G), (H, Hx), (S, Sx)):
            if A is None:
                np.conj(Xc, out=Yv)
            else:
                spmm(A, Xc, Yv)
                np.conj(Yv, out=Yv)
            out[:, c0:c1] = (Yv.T @ X).conj().T          # = X^H (A X[:, c])
        del Xc
    return G, Hx, Sx


def twisted_block(ctx, m, pad=30, rng=None, nchk=8):
    L, D = ctx["L"], ctx["D"]
    i = SEC_OF[m % 5]
    t0 = time.time()
    n_target = (fib(L + 1) if i == 1 else fib(L)) // L
    ncols = n_target + pad
    if rng is None:
        rng = np.random.default_rng(7_000_000 + 1000 * L + m)
    X = char_probe(ctx, m, ncols, rng)
    t1 = time.time()
    G, Hx, Sx = rr_products(ctx, X)
    t2 = time.time()
    G = 0.5 * (G + G.conj().T)
    wg, Vg = np.linalg.eigh(G)
    keep = wg > 1e-14 * wg[-1]
    nb = int(keep.sum())
    gap_ratio = wg[keep][0] / wg[-1]
    junk_ratio = wg[~keep][-1] / wg[-1] if (~keep).any() else 0.0
    W = Vg[:, keep] / np.sqrt(wg[keep])
    Hb = W.conj().T @ Hx @ W; Hb = 0.5 * (Hb + Hb.conj().T)
    E, U = np.linalg.eigh(Hb)
    C = W @ U                                             # ncols x nb
    SxC = Sx @ C
    d_c = np.einsum("ij,ij->j", C.conj(), SxC)
    d = d_c.real
    imag = float(np.abs(d_c.imag).max())
    # windowed off-diagonal (same conventions as the untwisted script)
    n = len(E)
    lo, hi = int((1 - WFRAC) / 2 * n), int((1 + WFRAC) / 2 * n)
    Mw = C[:, lo:hi].conj().T @ SxC[:, lo:hi]
    Mw = 0.5 * (Mw + Mw.conj().T)
    Mfull_diag_win = np.real(np.diag(Mw))
    sd2 = 0.5 * np.sum(np.abs(np.diff(Mfull_diag_win)) ** 2); nd = hi - lo - 1
    Ew = E[lo:hi]
    om = np.abs(Ew[:, None] - Ew[None, :]); iu = np.triu_indices(len(Ew), 1)
    cut = CUT * (Ew[-1] - Ew[0]) / max(len(Ew), 1)
    o2 = (np.abs(Mw[iu]) ** 2)[om[iu] < cut]
    # gates on a few eigenvectors in full space: residual, T-eigen, orthonormality
    sel = np.unique(np.linspace(0, n - 1, nchk).astype(int))
    B = X @ C[:, sel]
    HB = spmm(ctx["H"], np.ascontiguousarray(B))
    res = np.linalg.norm(HB - B * E[sel]) / max(np.abs(E).max(), 1e-300) / np.sqrt(len(sel))
    TB = spmm(ctx["T"], np.ascontiguousarray(B))
    teig = np.linalg.norm(TB - np.exp(2j * np.pi * m / (5 * L)) * B) / np.sqrt(len(sel))
    orth = np.linalg.norm(B.conj().T @ B - np.eye(len(sel)))
    SB = spmm(ctx["S"], np.ascontiguousarray(B))
    ddir = np.einsum("ij,ij->j", B.conj(), SB).real
    ddiff = float(np.abs(ddir - d[sel]).max())
    del X, B, HB, TB, SB
    t3 = time.time()
    rec = {"m": m, "sector": i, "E": E, "d": d, "nb": nb, "sd2": float(sd2), "nd": nd,
           "o2": o2, "gates": {"res": float(res), "teig": float(teig), "orth": float(orth),
                                "ddiff": ddiff, "imag": imag, "gram_gap": float(gap_ratio),
                                "gram_junk": float(junk_ratio)},
           "t": (t1 - t0, t2 - t1, t3 - t2)}
    print(f"  m={m:3d} s{i} nb={nb:5d} res={res:.1e} Teig={teig:.1e} orth={orth:.1e} "
          f"dchk={ddiff:.1e} gram[{gap_ratio:.1e}|{junk_ratio:.1e}] "
          f"t sweep/gemm/rest {t1-t0:.0f}/{t2-t1:.0f}/{t3-t2:.0f}s rss {rss_gb():.1f}GB",
          flush=True)
    return rec
