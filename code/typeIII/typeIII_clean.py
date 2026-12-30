"""
typeIII_clean: self-contained library for the translation-invariant ("clean") Z2^3 type-III qubit chain.

Conventions follow code/typeIII/typeIII_run.py (the earlier disordered chain, kept as the reference of the self-test) exactly:
  sites j = 1..L (L even), bit of site j = (s >> (j-1)) & 1,
  eta_o = prod_{j odd} X_j, eta_e = prod_{j even} X_j, eta_c = prod_j CZ_{j,j+1} (periodic),
  H = sum_j [ h (X_j + Z_{j-1} X_j Z_{j+1}) + J Z_j Z_{j+2} + K (X_j X_{j+2} + Z_{j-1} X_j X_{j+2} Z_{j+3}) ],
  uniform couplings (h, J, K) = HJK_DEFAULT = (1, 1, 1/2).
Twisted sector: eta_e defect on link (L,1).  Twisted generators eta_o, eta_e, eta_c^(e) = eta_c Z_1.

Spatial symmetries of the twisted chain:
  Tt = X_2 T^2  (T = one-site shift j -> j+1), Tt^{L/2} = eta_e, commutes with H_e, eta_o, eta_e, eta_c^(e).
  R  = site-centred reflection about site 1 (bit i -> -i mod L), commutes with everything above, R Tt R = Tt^{-1}.
Blocks (eps, q, k, p): eps = eta_e eigenvalue, q = eta_o eigenvalue, k = Tt momentum, p = R parity (k = 0, pi only).

Basis: orbits of the abelian group <Tt, eta_o> (order 2L), extended by R (order 4L) for self-conjugate k.  The
isometry Q (2^L x D) has exactly one nonzero per row, so it is stored as (col, amp) arrays of length 2^L.
Operators are sums of Pauli strings  coef * X^{xm} Z^{zm}  (Z acts first), optionally followed by a diagonal factor f
(f = 'ec' for eta_c^(e), 'etac' for eta_c, 'z1' for Z_1) applied at the output basis state.
"""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
import time, os, sys

HJK_DEFAULT = (1.0, 1.0, 0.5)


# ----------------------------------------------------------------------------- resources
def peak_rss_mb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(r) / (1 << 20) if sys.platform == "darwin" else float(r) / (1 << 10)
    except Exception:
        return float("nan")


# ----------------------------------------------------------------------------- bit utilities
_PAR = None


def parity(a):
    """Parity of popcount, for 0 <= a < 2^32 (int ndarray) -> int8 array."""
    global _PAR
    if _PAR is None:
        t = np.arange(1 << 16, dtype=np.int64); tab = np.zeros(1 << 16, dtype=np.int8)
        for i in range(16):
            tab ^= ((t >> i) & 1).astype(np.int8)
        _PAR = tab
    a = np.asarray(a, dtype=np.int64)
    return _PAR[a & 0xFFFF] ^ _PAR[(a >> 16) & 0xFFFF]


def psign(a):
    return 1.0 - 2.0 * parity(a)


def mask(sites):
    m = 0
    for s in sites:
        m |= 1 << (s - 1)
    return m


def popc(x):
    return bin(int(x)).count("1")


# ----------------------------------------------------------------------------- model
def terms_at(L, j, hJK, twist="e"):
    """The five Pauli terms of H attached to site j, as (coef, xmask, zmask).  twist in {False, 'e', 'o'}:
    defect of eta_e (or eta_o) on link (L,1): sites on the far side of the defect have their Z conjugated."""
    h, J, K = hJK

    def emit(coef, sites, kinds):
        fwd = any(s > L for s in sites); bwd = any(s < 1 for s in sites)
        assert not (fwd and bwd)
        sign = 1.0; xm = 0; zm = 0
        for s, k in zip(sites, kinds):
            right = (fwd and s > L) or (bwd and s >= 1)
            sw = (s - 1) % L + 1
            if twist and right and k == "Z" and (sw % 2 == 0 if twist in (True, "e") else sw % 2 == 1):
                sign = -sign
            if k == "X":
                xm |= 1 << (sw - 1)
            else:
                zm |= 1 << (sw - 1)
        return (coef * sign, xm, zm)

    return [emit(h, [j], ["X"]), emit(h, [j - 1, j, j + 1], ["Z", "X", "Z"]), emit(J, [j, j + 2], ["Z", "Z"]),
            emit(K, [j, j + 2], ["X", "X"]), emit(K, [j - 1, j, j + 2, j + 3], ["Z", "X", "X", "Z"])]


def H_terms_full(L, hJK=HJK_DEFAULT, twist="e"):
    out = []
    for j in range(1, L + 1):
        out += terms_at(L, j, hJK, twist)
    return [(c, x, z, None) for c, x, z in out]


def jO_of(L):
    """Odd site near L/2+1, well away from the seam (needs jO-1 >= 1 and jO+3 <= L)."""
    return 2 * (L // 4) + 1


def H_terms_seed(L, hJK=HJK_DEFAULT):
    """One unit cell (sites jO-1, jO) of the Hamiltonian, away from the seam; the full block matrix is (L/2) Q^dag h Q."""
    jO = jO_of(L)
    out = terms_at(L, jO - 1, hJK, "e") + terms_at(L, jO, hJK, "e")
    return [(c, x, z, None) for c, x, z in out]


# ---- Pauli algebra on term lists
def pmul(t1, t2):
    """(c1 X^x1 Z^z1)(c2 X^x2 Z^z2) = c1 c2 (-1)^{|z1 & x2|} X^{x1^x2} Z^{z1^z2}.  Only t1 may carry a diagonal tag
    (it acts last, so it stays leftmost)."""
    c1, x1, z1, f1 = t1; c2, x2, z2, f2 = t2
    assert f2 is None
    s = -1.0 if (popc(z1 & x2) & 1) else 1.0
    return (c1 * c2 * s, x1 ^ x2, z1 ^ z2, f1)


def omul(A, B):
    """Operator product A B (B acts first).  A may carry a diagonal tag (applied last, i.e. leftmost); B must be untagged."""
    return [pmul(a, b) for a in A for b in B]


def oscale(A, s):
    return [(c * s, x, z, f) for (c, x, z, f) in A]


def oadd(*As):
    out = []
    for A in As:
        out += A
    return out


def ETA_O(L): return [(1.0, mask(range(1, L + 1, 2)), 0, None)]
def ETA_E(L): return [(1.0, mask(range(2, L + 1, 2)), 0, None)]
def ECT(L): return [(1.0, 0, 0, "ec")]          # eta_c^(e) = eta_c Z_1
def ETAC(L): return [(1.0, 0, 0, "etac")]
def Z1D(L): return [(1.0, 0, 0, "z1")]
def ONE(L): return [(1.0, 0, 0, None)]


def Zop(j): return [(1.0, 0, 1 << (j - 1), None)]
def Xop(j): return [(1.0, 1 << (j - 1), 0, None)]


def seeds(L):
    """Local seeds placed around site jO (odd).  Returns dict name -> (terms, charges (q_o, q_c))."""
    j = jO_of(L)
    ZXZ = omul(omul(Zop(j - 1), Xop(j)), Zop(j + 1))
    ZXXZ = omul(omul(omul(Zop(j - 1), Xop(j)), Xop(j + 2)), Zop(j + 3))
    Xc = oadd(Xop(j), oscale(ZXZ, -1.0))                                   # X_j - Z_{j-1} X_j Z_{j+1}
    return {
        "zz": (omul(Zop(j), Zop(j + 2)), (0, 0)),
        "field": (oadd(Xop(j), ZXZ), (0, 0)),
        "pair": (oadd(omul(Xop(j), Xop(j + 2)), ZXXZ), (0, 0)),
        "Q10": (Zop(j), (1, 0)),
        "Q01": (Xc, (0, 1)),
        "Q11": (omul(Zop(j + 2), Xc), (1, 1)),
        "Q10seam": (Zop(1), (1, 0)),                                         # Z_1: eta_c^(e) Z_1 = eta_c
    }


def g_of(L, charges):
    """g_q of typeIII_local_charged.py: 1, eta_c^(e), eta_o, i eta_c^(e) eta_o."""
    if charges == (0, 0): return ONE(L)
    if charges == (1, 0): return ECT(L)
    if charges == (0, 1): return ETA_O(L)
    if charges == (1, 1): return oscale(omul(ECT(L), ETA_O(L)), 1j)
    raise ValueError(charges)


# ----------------------------------------------------------------------------- diagonal operators and full-space ops
_DIAG = {}


def diag_vals(L, name):
    """Diagonal operators as float arrays over 0..2^L-1: 'ec' = eta_c^(e), 'etac' = eta_c, 'z1' = Z_1."""
    key = (L, name)
    if key in _DIAG:
        return _DIAG[key]
    x = np.arange(1 << L, dtype=np.int64)
    y = (x >> 1) | ((x & 1) << (L - 1))
    etac = psign(x & y)
    z1 = 1.0 - 2.0 * (x & 1)
    v = {"etac": etac, "z1": z1, "ec": etac * z1}[name]
    if len(_DIAG) > 6:
        _DIAG.clear()
    _DIAG[key] = v
    return v


def apply_terms(L, terms, v):
    """Matrix-free (sum of Pauli strings with optional output diagonal) applied to a vector."""
    N = 1 << L; idx = np.arange(N, dtype=np.int64)
    out = np.zeros(N, dtype=np.result_type(v.dtype, *[type(t[0]) for t in terms]))
    for (c, xm, zm, f) in terms:
        w = v * psign(idx & zm) if zm else v
        if xm:
            w = w[idx ^ xm]
        if f:
            w = w * diag_vals(L, f)
        out += c * w
    return out


def sparse_terms(L, terms):
    """Full-space sparse matrix of a term list (tests, small L)."""
    N = 1 << L; s = np.arange(N, dtype=np.int64); M = None
    for (c, xm, zm, f) in terms:
        sg = psign(s & zm)
        if f:
            sg = sg * diag_vals(L, f)[s ^ xm]
        A = sp.csr_matrix((c * sg, (s ^ xm, s)), shape=(N, N))
        M = A if M is None else M + A
    return M.tocsr()


# ---- permutation symmetries
class Sym:
    def __init__(self, L):
        self.L = L; self.N = 1 << L; self.full = self.N - 1
        self.mo = mask(range(1, L + 1, 2)); self.me = mask(range(2, L + 1, 2))
        f = [0]
        for _ in range(1, L):
            f.append(int(self._rot_int(f[-1], 2) ^ 2))
        self.f = f
        # bit-reversal-about-site-1 LUT: bit i -> (-i) mod L, in chunks of 11 bits
        self.cb = 11; nch = (L + self.cb - 1) // self.cb
        self.Rtab = []
        for ch in range(nch):
            lo = ch * self.cb; hi = min(L, lo + self.cb)
            v = np.arange(1 << (hi - lo), dtype=np.int64); out = np.zeros_like(v)
            for b in range(hi - lo):
                i = lo + b
                out |= ((v >> b) & 1) << ((-i) % L)
            self.Rtab.append(out)

    def _rot_int(self, x, s):
        s %= self.L
        return x if s == 0 else ((x << s) | (x >> (self.L - s))) & self.full

    def rot(self, x, s):
        """site j -> j+s (bit rotation left by s)."""
        s %= self.L
        if s == 0:
            return x
        return ((x << s) | (x >> (self.L - s))) & self.full

    def T(self, x): return self.rot(x, 1)
    def Tt1(self, x): return self.rot(x, 2) ^ 2                    # X_2 T^2 (T^2 first, then flip site 2)
    def Tm(self, x, m): return self.rot(x, 2 * m) ^ self.f[m % self.L]

    def R(self, x):
        out = self.Rtab[0][x & ((1 << self.cb) - 1)]
        for ch in range(1, len(self.Rtab)):
            out = out | self.Rtab[ch][(x >> (ch * self.cb)) & ((1 << self.cb) - 1)]
        return out


def perm_apply(v, fx):
    """(P v)[fx(x)] = v[x] for the permutation x -> fx."""
    out = np.empty_like(v); out[fx] = v
    return out


# ----------------------------------------------------------------------------- orbit basis
_ORB = {}


def orbits(L, with_R):
    """Minimal representative best[x] of the G-orbit of x (G = <Tt, eta_o> or <Tt, eta_o, R>), the group-element code
    bg[x] with g x = best[x], where code = (c*2 + a)*L + m  <->  g = Tt^m eta_o^a R^c, the representatives, and the
    stabilizer table stab[code, rep]."""
    key = (L, with_R)
    if key in _ORB:
        return _ORB[key]
    S = Sym(L); N = 1 << L; x = np.arange(N, dtype=np.int64)
    nG = 2 * L * (2 if with_R else 1)
    best = x.copy(); bg = np.zeros(N, dtype=np.int16)
    for c in range(2 if with_R else 1):
        y0 = S.R(x) if c else x
        for a in (0, 1):
            y1 = (y0 ^ S.mo) if a else y0
            for m in range(L):
                code = (c * 2 + a) * L + m
                if code == 0:
                    continue
                z = S.Tm(y1, m)
                better = z < best
                np.copyto(best, z, where=better); bg[better] = code
    reps = np.flatnonzero(best == x)
    stab = np.zeros((nG, len(reps)), dtype=bool)
    for c in range(2 if with_R else 1):
        y0 = S.R(reps) if c else reps
        for a in (0, 1):
            y1 = (y0 ^ S.mo) if a else y0
            for m in range(L):
                stab[(c * 2 + a) * L + m] = (S.Tm(y1, m) == reps)
    O = dict(L=L, with_R=with_R, nG=nG, best=best, bg=bg, reps=reps, stab=stab)
    if len(_ORB) >= 4:
        _ORB.clear()
    _ORB[key] = O
    return O


def k_of(L, eps, m):
    return 2 * np.pi * (m + (1 - eps) / 4.0) / (L // 2)


def selfconj_k(L, eps, m):
    k = k_of(L, eps, m)
    return bool(np.isclose(np.sin(k), 0.0, atol=1e-12))


class Basis:
    """Isometry Q for the block (eps, q, k=k_of(m), p).  Q|r> = sum_x amp[x] |x> over the orbit of the representative r;
    stored as col[x] (column of x, -1 if x is not in the block) and amp[x]."""

    def __init__(self, L, eps, q, m, p=None):
        self.L = L; self.eps = eps; self.q = q; self.m = m; self.p = p
        self.k = k_of(L, eps, m)
        with_R = p is not None
        if with_R:
            assert selfconj_k(L, eps, m), "parity only at self-conjugate k"
        O = orbits(L, with_R)
        nG = O["nG"]; codes = np.arange(nG)
        cc = codes // (2 * L); aa = (codes // L) % 2; mm = codes % L
        phase = np.exp(1j * self.k * mm) * (float(q) ** aa) * ((float(p) ** cc) if with_R else 1.0)
        self.real = bool(np.isclose(np.sin(self.k), 0.0, atol=1e-12))
        if self.real:
            phase = phase.real.astype(float)
        stab = O["stab"]
        w = (phase[:, None] * stab).sum(0); cnt = stab.sum(0)
        ok = np.abs(w - cnt) < 1e-8
        self.D = int(ok.sum())
        N = 1 << L
        colmap = np.full(N, -1, dtype=np.int32); colmap[O["reps"][ok]] = np.arange(self.D, dtype=np.int32)
        self.col = colmap[O["best"]]
        self.osz = nG / cnt[ok].astype(float)
        self.reps = O["reps"][ok]
        sel = self.col >= 0
        amp = np.zeros(N, dtype=phase.dtype)
        amp[sel] = phase[O["bg"][sel]] / np.sqrt(self.osz[self.col[sel]])
        self.amp = amp
        self._xs = None

    @property
    def xs(self):
        if self._xs is None:
            self._xs = np.flatnonzero(self.col >= 0)
        return self._xs

    def cr(self):
        """eta_c^(e) eigenvalue on the representatives (the signed diagonal of the q -> -q map)."""
        return diag_vals(self.L, "ec")[self.reps]

    def dense_Q(self):
        """Dense Q (2^L x D), small L only."""
        Q = np.zeros((1 << self.L, self.D), dtype=self.amp.dtype)
        xs = self.xs
        Q[xs, self.col[xs]] = self.amp[xs]
        return Q

    def embed(self, V):
        """Full-space vectors Q V from block vectors V (D x n)."""
        out = np.zeros((1 << self.L, V.shape[1]), dtype=np.result_type(V.dtype, self.amp.dtype))
        xs = self.xs
        for j in range(V.shape[1]):
            out[xs, j] = self.amp[xs] * V[self.col[xs], j]
        return out


# ----------------------------------------------------------------------------- block matrices
class Blk:
    """Block matrix: either diagonal (vec) or sparse csr."""

    def __init__(self, shape, vec=None, csr=None):
        self.shape = shape; self.vec = vec; self.csr = csr

    @property
    def is_diag(self):
        return self.vec is not None

    def todense(self):
        return np.diag(self.vec) if self.is_diag else self.csr.toarray()

    @property
    def is_complex(self):
        a = self.vec if self.is_diag else self.csr.data
        return np.iscomplexobj(a)


def _term_entries(L, term, bra, ket):
    c, xm, zm, f = term
    xs = ket.xs
    xp = xs ^ xm
    cb = bra.col[xp]
    keep = cb >= 0
    xs = xs[keep]; xp = xp[keep]; cb = cb[keep]
    val = (c * psign(xs & zm)) * np.conj(bra.amp[xp]) * ket.amp[xs]
    if f:
        val = val * diag_vals(L, f)[xp]
    return cb, ket.col[xs], val


def block_matrix(terms, bra, ket, allow_diag=True):
    """Q_bra^dag A Q_ket for A = sum of terms.  Diagonal in the orbit basis iff all terms are diagonal and bra/ket have
    the same orbit set (then returns Blk with vec, built by bincount)."""
    L = bra.L
    same = bra.D == ket.D and np.array_equal(bra.col, ket.col)
    if allow_diag and same and all(t[1] == 0 for t in terms):
        D = ket.D; vec = None
        for t in terms:
            r, cl, v = _term_entries(L, t, bra, ket)
            assert np.array_equal(r, cl)
            if np.iscomplexobj(v):
                b = np.bincount(r, weights=v.real, minlength=D) + 1j * np.bincount(r, weights=v.imag, minlength=D)
            else:
                b = np.bincount(r, weights=v, minlength=D)
            vec = b if vec is None else vec + b
        return Blk((D, D), vec=vec)
    rows = []; cols = []; vals = []
    for t in terms:
        r, cl, v = _term_entries(L, t, bra, ket)
        rows.append(r); cols.append(cl); vals.append(v)
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    M = sp.coo_matrix((vals, (rows, cols)), shape=(bra.D, ket.D)).tocsr()
    M.sum_duplicates()
    return Blk((bra.D, ket.D), csr=M)


def H_block_dense(L, basis, hJK=HJK_DEFAULT, full_sum=False):
    """Dense (Fortran-ordered) block Hamiltonian Q^dag H_e Q.  Default: (L/2) x unit-cell seed (translation average)."""
    if full_sum:
        terms = H_terms_full(L, hJK)
    else:
        terms = oscale(H_terms_seed(L, hJK), L / 2.0)
    rows = []; cols = []; vals = []
    for t in terms:
        r, cl, v = _term_entries(L, t, basis, basis)
        rows.append(r); cols.append(cl); vals.append(v)
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    M = sp.coo_matrix((vals, (rows, cols)), shape=(basis.D, basis.D))
    return M.toarray(order="F")


# ----------------------------------------------------------------------------- eigensolvers
def eigh_dense(M, vectors, driver=None):
    """M: Fortran-ordered symmetric/Hermitian dense, destroyed.  evd up to D < 30000 (its lwork ~ 2 D^2 overflows a
    32-bit LAPACK integer beyond D ~ 32700), evr (lwork ~ 26 D) above."""
    D = M.shape[0]
    if driver is None:
        driver = "evd" if D < 30000 else "evr"
    if vectors:
        return sl.eigh(M, driver=driver, overwrite_a=True, check_finite=False)
    return sl.eigh(M, eigvals_only=True, driver=driver, overwrite_a=True, check_finite=False), None


# ----------------------------------------------------------------------------- statistics helpers
def central(E, frac=0.5):
    n = len(E); return slice(int(n * (1 - frac) / 2), int(n * (1 + frac) / 2))


def rmean(E, frac=0.5):
    E = np.sort(E); sl_ = central(E, frac); s = np.diff(E[sl_])
    a = np.minimum(s[1:], s[:-1]); b = np.maximum(s[1:], s[:-1])
    ok = b > 0
    return float((a[ok] / b[ok]).mean())


def gap_stats(E):
    g = np.diff(E)
    return {"D": int(len(E)), "r50": rmean(E, 0.5), "r80": rmean(E, 0.8), "min_gap": float(g.min()),
            "n_gaps_lt_1e-8": int((g < 1e-8).sum()), "E_min": float(E[0]), "E_max": float(E[-1])}


def running_mean(E, y, width, chunk=1024):
    """Gaussian-kernel smoother of y(E) (exact, chunked over rows)."""
    n = len(E); out = np.empty(n, dtype=float)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        w = np.exp(-0.5 * ((E[i0:i1, None] - E[None, :]) / width) ** 2)
        out[i0:i1] = (w @ y) / w.sum(1)
    return out


def column_weighted_sum(U, d, chunk=4096):
    """sum_r U[r,n]^2 d[r] for all columns n (U real, chunked)."""
    n = U.shape[1]; out = np.empty(n, dtype=d.dtype if np.iscomplexobj(d) else float)
    for j0 in range(0, n, chunk):
        j1 = min(n, j0 + chunk)
        out[j0:j1] = (U[:, j0:j1] ** 2).T @ d
    return out


def apply_blk(blk, X, nthreads=1):
    """Blk @ X for dense X (D x n).  Real X; complex Blk handled by the caller via (re, im) split if needed."""
    if blk.is_diag:
        return blk.vec[:, None] * X
    A = blk.csr
    n = X.shape[1]
    out = np.empty((A.shape[0], n), dtype=np.result_type(A.dtype, X.dtype), order="F")
    if nthreads <= 1 or n < 512:
        for j0 in range(0, n, 256):
            out[:, j0:j0 + 256] = A @ np.ascontiguousarray(X[:, j0:j0 + 256])
        return out
    from concurrent.futures import ThreadPoolExecutor
    cs = max(64, (n + 4 * nthreads - 1) // (4 * nthreads))
    def work(j0):
        j1 = min(n, j0 + cs)
        for a in range(j0, j1, 128):
            b = min(j1, a + 128)
            out[:, a:b] = A @ np.ascontiguousarray(X[:, a:b])
    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(work, range(0, n, cs)))
    return out


def window_stats(Ec, Uc, blk, thresholds, nthreads=1, chunk=2048):
    """Matrix M = Uc^T A Uc over the window (A real or complex Hermitian-ish block).  Returns the diagonal and, for each
    threshold w, (npairs, mean |M_nm|^2, mean |M_nm|^4) over pairs 0 < |E_n - E_m| < w (both orderings, as typeIII_run)."""
    Nc = len(Ec)
    if blk.is_complex:
        parts = [apply_blk(Blk(blk.shape, vec=blk.vec.real) if blk.is_diag else Blk(blk.shape, csr=blk.csr.real), Uc, nthreads),
                 apply_blk(Blk(blk.shape, vec=blk.vec.imag) if blk.is_diag else Blk(blk.shape, csr=blk.csr.imag), Uc, nthreads)]
    else:
        parts = [apply_blk(blk, Uc, nthreads)]
    diag = np.zeros(Nc, dtype=complex if blk.is_complex else float)
    cnt = np.zeros(len(thresholds), dtype=np.int64); s2 = np.zeros(len(thresholds)); s4 = np.zeros(len(thresholds))
    for i0 in range(0, Nc, chunk):
        i1 = min(Nc, i0 + chunk); n = i1 - i0
        Ui = np.ascontiguousarray(Uc[:, i0:i1].T)
        Mre = Ui @ parts[0]
        a2 = Mre ** 2
        if blk.is_complex:
            Mim = Ui @ parts[1]
            a2 = a2 + Mim ** 2
            diag[i0:i1] = Mre[np.arange(n), np.arange(i0, i1)] + 1j * Mim[np.arange(n), np.arange(i0, i1)]
        else:
            diag[i0:i1] = Mre[np.arange(n), np.arange(i0, i1)]
        om = np.abs(Ec[i0:i1, None] - Ec[None, :])
        om[np.arange(n), np.arange(i0, i1)] = np.inf
        om[om == 0] = np.inf
        for ti, w in enumerate(thresholds):
            sel = om < w
            v = a2[sel]
            cnt[ti] += v.size; s2[ti] += v.sum(); s4[ti] += (v ** 2).sum()
    return diag, cnt, s2 / np.maximum(cnt, 1), s4 / np.maximum(cnt, 1)


# ----------------------------------------------------------------------------- matrix-free identities (C1)
def _nrm(v): return float(np.linalg.norm(v))


def identities(L, hJK=HJK_DEFAULT, nvec=2, seed=0, log=print):
    """C1 identities on the full 2^L space, matrix-free on random vectors.  Reported as max over vectors of
    ||X v|| / ||v||.  (For the exact statements Tt^{L/2} = eta_e etc. this is a faithful test with random vectors.)"""
    N = 1 << L; S = Sym(L); idx = np.arange(N, dtype=np.int64)
    Het = H_terms_full(L, hJK, "e"); Hut = H_terms_full(L, hJK, False)
    Eo = ETA_O(L); Ee = ETA_E(L); Ect = ECT(L); Ec_ = ETAC(L)
    Tt1 = S.Tt1(idx); Rx = S.R(idx); T1 = S.T(idx)
    Tt = lambda v: perm_apply(v, Tt1)
    Rr = lambda v: perm_apply(v, Rx)
    T = lambda v: perm_apply(v, T1)
    Hf = lambda v: apply_terms(L, Het, v)
    Huf = lambda v: apply_terms(L, Hut, v)
    ap = lambda ops, v: apply_terms(L, ops, v)
    rng = np.random.default_rng(seed)
    res = {}
    def upd(name, val):
        res[name] = max(res.get(name, 0.0), val)
    for _ in range(nvec):
        v = rng.standard_normal(N); nv = _nrm(v)
        Hv = Hf(v); Huv = Huf(v)
        ECTv = ap(Ect, v); EOv = ap(Eo, v)
        upd("C1_comm_He_eta_o", _nrm(Hf(EOv) - ap(Eo, Hv)) / nv)
        upd("C1_comm_He_eta_e", _nrm(Hf(ap(Ee, v)) - ap(Ee, Hv)) / nv)
        upd("C1_comm_He_eta_c_dressed", _nrm(Hf(ECTv) - ap(Ect, Hv)) / nv)
        upd("C1_comm_He_eta_c_undressed", _nrm(Hf(ap(Ec_, v)) - ap(Ec_, Hv)) / nv)          # must be O(1)
        upd("C1_anticomm_eta_c_dressed_eta_o", _nrm(ap(Ect, EOv) + ap(Eo, ECTv)) / nv)
        upd("C1_comm_eta_c_dressed_eta_e", _nrm(ap(Ect, ap(Ee, v)) - ap(Ee, ECTv)) / nv)
        upd("C1_comm_He_Tt", _nrm(Hf(Tt(v)) - Tt(Hv)) / nv)
        w = v.copy()
        for _k in range(L // 2):
            w = Tt(w)
        upd("C1_Tt^(L/2)_minus_eta_e", _nrm(w - ap(Ee, v)) / nv)
        upd("C1_comm_He_R", _nrm(Hf(Rr(v)) - Rr(Hv)) / nv)
        upd("C1_RTtR_minus_Ttinv", _nrm(Rr(Tt(Rr(Tt(v)))) - v) / nv)                       # R Tt R Tt = 1
        upd("C1_comm_Tt_eta_c_dressed", _nrm(Tt(ECTv) - ap(Ect, Tt(v))) / nv)
        upd("C1_comm_R_eta_c_dressed", _nrm(Rr(ECTv) - ap(Ect, Rr(v))) / nv)
        upd("C1_comm_Tt_eta_o", _nrm(Tt(EOv) - ap(Eo, Tt(v))) / nv)
        upd("C1_comm_R_eta_o", _nrm(Rr(EOv) - ap(Eo, Rr(v))) / nv)
        # untwisted ring
        upd("C1u_comm_Hu_T", _nrm(Huf(T(v)) - T(Huv)) / nv)
        upd("C1u_comm_Hu_eta_c", _nrm(Huf(ap(Ec_, v)) - ap(Ec_, Huv)) / nv)
        upd("C1u_comm_Hu_R", _nrm(Huf(Rr(v)) - Rr(Huv)) / nv)
    # T eta_o T^{-1} = eta_e as masks (exact)
    res["C1u_T_eta_o_Tinv_eq_eta_e"] = bool(S.rot(mask(range(1, L + 1, 2)), 1) == mask(range(2, L + 1, 2)))
    res["C1_Tt^(L/2)_eq_eta_e_all_states"] = bool(np.array_equal(S.Tm(idx, L // 2), idx ^ S.me))
    res["C1_nvec"] = nvec
    return res


def charges_check(L, hJK=HJK_DEFAULT, seed=1):
    """Numerical charges of the local seeds: (q_o, q_c) with 0 = commutes, 1 = anticommutes with eta_o / eta_c^(e);
    commutation with eta_e checked as well."""
    N = 1 << L; rng = np.random.default_rng(seed); v = rng.standard_normal(N); nv = _nrm(v)
    Eo = ETA_O(L); Ee = ETA_E(L); Ect = ECT(L)
    out = {}
    for name, (W, q) in seeds(L).items():
        Wv = apply_terms(L, W, v)
        def sg(G):
            c = _nrm(apply_terms(L, W, apply_terms(L, G, v)) - apply_terms(L, G, Wv)) / nv
            a = _nrm(apply_terms(L, W, apply_terms(L, G, v)) + apply_terms(L, G, Wv)) / nv
            return 0 if c < 1e-10 else (1 if a < 1e-10 else None)
        ce = _nrm(apply_terms(L, W, apply_terms(L, Ee, v)) - apply_terms(L, Ee, Wv)) / nv
        qo, qc = sg(Eo), sg(Ect)
        out[name] = {"q_o": qo, "q_c": qc, "expected": list(q), "comm_eta_e": ce, "pass": bool(qo == q[0] and qc == q[1] and ce < 1e-10)}
    return out
