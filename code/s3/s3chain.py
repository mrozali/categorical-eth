"""S3-symmetric qutrit chain with seam twists (model of the S3 section of categorical_eth).

Model of the S3 section of the paper (see the note, section on the S3 chain):

  H_x = sum_{i<L-1} J1_i d(s_i,s_{i+1}) + J1_{L-1} d(s_{L-1}, x(s_0))
        + sum_{i<L-2} [J2_i d(s_i,s_{i+2}) + J3_i d(s_i,s_{i+1}) d(s_{i+1},s_{i+2})]
        + sum_i J4_i sum_{a!=b} |a><b|_i ,

x in S3 the twist. U(g)|s_0..s_{L-1}> = |g(s_0)..g(s_{L-1})>, U(g) H_x U(g)^dag = H_{g x g^-1}.
With clean=True the couplings are uniform and the longer-range terms cross the seam with the
twist (s_L = x(s_0), s_{L+1} = x(s_1)), so the twisted translation commutes with H_x.

Permutations of the colors are int arrays p with p[a] = image of a. Composition (p*q)[a] = p[q[a]],
so U(p) U(q) = U(p*q).
"""
import numpy as np
import scipy.sparse as sp

E3 = np.array([0, 1, 2])
T3 = np.array([0, 2, 1])          # transposition fixing color 0
C3 = np.array([1, 2, 0])          # three-cycle 0->1->2->0


def mul(p, q):
    return p[q]


C3b = mul(C3, C3)
ELEMS = {'e': E3, 'C': C3, 'C2': C3b, 'T': T3, 'TC': mul(T3, C3), 'TC2': mul(T3, C3b)}
VARPI = np.exp(2j * np.pi / 3)
MEANS = dict(J1=1.00, J2=0.32, J3=0.20, J4=0.82)
STDS = dict(J1=0.15, J2=0.08, J3=0.06, J4=0.12)


def couplings(L, rng=None, clean=False):
    """One disorder realization (or the uniform couplings if clean)."""
    n = dict(J1=L, J2=L, J3=L, J4=L) if clean else dict(J1=L, J2=L - 2, J3=L - 2, J4=L)
    if clean:
        return {k: np.full(n[k], MEANS[k]) for k in n}
    return {k: rng.normal(MEANS[k], STDS[k], n[k]) for k in n}


class Space:
    """Color basis of L qutrits, configuration index n = sum_i s_i 3^(L-1-i)."""

    def __init__(self, L):
        self.L, self.N = L, 3 ** L
        self.pw = 3 ** np.arange(L - 1, -1, -1)
        self.idx = np.arange(self.N)
        self.confs = ((self.idx[:, None] // self.pw[None, :]) % 3).astype(np.int8)
        self._perm = {}

    def index(self, c):
        return np.asarray(c, dtype=np.int64) @ self.pw

    def perm(self, g):
        """Index map of U(g): U(g)|n> = |perm[n]>."""
        key = tuple(g)
        if key not in self._perm:
            self._perm[key] = self.index(np.asarray(g)[self.confs])
        return self._perm[key]

    def U(self, g):
        p = self.perm(g)
        return sp.csr_matrix((np.ones(self.N), (p, self.idx)), shape=(self.N, self.N))

    def apply(self, g, v):
        """U(g) v for a vector or matrix v (rows = configurations)."""
        w = np.empty_like(v)
        w[self.perm(g)] = v
        return w

    def twisted_translation(self, x):
        """T_x: |s_0..s_{L-1}> -> |s_1..s_{L-1} x(s_0)>, commutes with the clean H_x, T_x^L = U(x)."""
        c = self.confs
        new = np.concatenate([c[:, 1:], np.asarray(x)[c[:, :1]]], axis=1)
        return self.index(new)


def hamiltonian(S, J, x, clean=False):
    """Sparse H_x on the full 3^L space (real symmetric)."""
    c, L, N = S.confs, S.L, S.N
    x = np.asarray(x)
    ext = np.concatenate([c, x[c[:, :2]]], axis=1)          # s_L = x(s_0), s_{L+1} = x(s_1)
    diag = np.zeros(N)
    for i in range(L):
        diag += J['J1'][i] * (ext[:, i] == ext[:, i + 1])
    nr = L if clean else L - 2
    for i in range(nr):
        diag += J['J2'][i] * (ext[:, i] == ext[:, i + 2])
        diag += J['J3'][i] * ((ext[:, i] == ext[:, i + 1]) & (ext[:, i + 1] == ext[:, i + 2]))
    rows, cols, vals = [S.idx], [S.idx], [diag]
    for i in range(L):
        si = c[:, i].astype(np.int64)
        for d in (1, 2):
            rows.append(S.idx + (((si + d) % 3) - si) * S.pw[i])
            cols.append(S.idx)
            vals.append(np.full(N, J['J4'][i]))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


# ----------------------------------------------------------------------------------------------
# Sector bases.  Each basis is a sparse isometry B (N x d) with orthonormal columns.

def character_basis(S, group, chars):
    """Orbit vectors sum_{g in K} conj(chi(g)) U(g)|s>, one per orbit with chi trivial on the
    stabilizer.  group: list of permutations (a subgroup K), chars: its 1d character."""
    imgs = np.stack([S.perm(g) for g in group])            # |K| x N
    rep = imgs.min(axis=0)
    reps = np.unique(rep)
    k = len(group)
    rows = imgs[:, reps].T.ravel()
    cols = np.repeat(np.arange(len(reps)), k)
    vals = np.tile(np.conj(np.asarray(chars, dtype=complex)), len(reps))
    real = np.allclose(np.imag(vals), 0)
    B = sp.csr_matrix(((vals.real if real else vals), (rows, cols)), shape=(S.N, len(reps)))
    B.sum_duplicates()
    nrm = np.sqrt(np.asarray(abs(B.multiply(B.conj())).sum(axis=0))).ravel()
    keep = np.flatnonzero(nrm > 1e-9)
    return (B[:, keep] @ sp.diags(1.0 / nrm[keep])).tocsc()


def _group_algebra_matrix(coeffs, order):
    """Matrix of sum_h a_h U(h) acting by left multiplication on the free orbit {|g r>}."""
    names = list(order)
    M = np.zeros((6, 6))
    for h, a in coeffs.items():
        for j, g in enumerate(names):
            hg = mul(ELEMS[h], ELEMS[g])
            i = next(n for n, nm in enumerate(names) if np.array_equal(ELEMS[nm], hg))
            M[i, j] += a
    return M


def doublet_plus_basis(S):
    """Real basis of one copy of (e,2): range of Q = P_2 (1+U(T))/2, P_2 = (2 - U(C) - U(C^2))/3.
    Q is a real orthogonal projector commuting with H_e (P_2 is central)."""
    q = {'e': 2 / 6, 'T': 2 / 6, 'C': -1 / 6, 'C2': -1 / 6, 'TC': -1 / 6, 'TC2': -1 / 6}
    # q = P_2 (e+T)/2 expanded: (2e - C - C2)(e + T)/6, with C T = T C2 and C2 T = T C
    order = list(ELEMS)
    M = _group_algebra_matrix(q, order)
    w, v = np.linalg.eigh((M + M.T) / 2)
    assert np.allclose(M, M.T) and np.allclose(M @ M, M)
    u = v[:, w > 0.5]                                       # 6 x 2, range on a free orbit
    imgs = np.stack([S.perm(ELEMS[g]) for g in order])      # 6 x N
    rep = imgs.min(axis=0)
    reps = np.unique(rep)
    free = np.array([len(set(imgs[:, r])) == 6 for r in reps])
    fr = reps[free]
    rows = np.concatenate([imgs[:, fr].T.ravel()] * u.shape[1])
    cols = np.concatenate([np.repeat(np.arange(len(fr)) * u.shape[1] + j, 6) for j in range(u.shape[1])])
    vals = np.concatenate([np.tile(u[:, j], len(fr)) for j in range(u.shape[1])])
    blocks = [sp.csr_matrix((vals, (rows, cols)), shape=(S.N, len(fr) * u.shape[1]))]
    for r in reps[~free]:                                   # monochromatic orbit
        orb = np.unique(imgs[:, r])
        Pm = np.zeros((len(orb), len(orb)))
        for h, a in q.items():
            img = S.perm(ELEMS[h])[orb]
            for j, o in enumerate(img):
                Pm[np.searchsorted(orb, o), j] += a
        w2, v2 = np.linalg.eigh((Pm + Pm.T) / 2)
        for vec in v2[:, w2 > 0.5].T:
            blocks.append(sp.csr_matrix((vec, (orb, np.zeros(len(orb), int))), shape=(S.N, 1)))
    return sp.hstack(blocks).tocsc()


def sector_basis(S, name):
    """Sectors of the note.  Untwisted: 'e1', 'esgn', 'e2' (real T=+ copy).  Twist T: 't+', 't-'.
    Twist C: 'c1', 'cw', 'cw2'."""
    if name == 'e1':
        return character_basis(S, list(ELEMS.values()), [1] * 6)
    if name == 'esgn':
        return character_basis(S, list(ELEMS.values()), [1, 1, 1, -1, -1, -1])
    if name == 'e2':
        return doublet_plus_basis(S)
    if name in ('t+', 't-'):
        s = 1 if name == 't+' else -1
        return character_basis(S, [E3, T3], [1, s])
    if name in ('c1', 'cw', 'cw2'):
        z = {'c1': 1, 'cw': VARPI, 'cw2': VARPI ** 2}[name]
        return character_basis(S, [E3, C3, C3b], [1, z, z ** 2])
    raise ValueError(name)


TWIST = {'e1': 'e', 'esgn': 'e', 'e2': 'e', 't+': 'T', 't-': 'T', 'c1': 'C', 'cw': 'C', 'cw2': 'C'}
INDEPENDENT = ['e1', 'esgn', 'e2', 't+', 't-', 'c1', 'cw']   # cw2 = complex conjugate of cw


def doublet_partner(S, V):
    """|n,-> = (U(C) - U(C^2)) |n,+> / sqrt(3) for columns of V in the (e,2) T=+ copy."""
    return (S.apply(C3, V) - S.apply(C3b, V)) / np.sqrt(3)


# ----------------------------------------------------------------------------------------------
# Observables on the full space (sparse).

def op_bond(S, i=0):
    c = S.confs
    return sp.diags((c[:, i] == c[:, (i + 1) % S.L]).astype(float))


def _site_flip(S, i, d):
    """|s_i + d mod 3><s_i| on site i."""
    si = S.confs[:, i].astype(np.int64)
    tgt = S.idx + (((si + d) % 3) - si) * S.pw[i]
    return sp.csr_matrix((np.ones(S.N), (tgt, S.idx)), shape=(S.N, S.N))


def op_field(S, i=0):
    return _site_flip(S, i, 1) + _site_flip(S, i, 2)


def op_doublet(S, i=0):
    """Real doublet (O_+, O_-) = (|0><0| - 1/3, (|1><1| - |2><2|)/sqrt3) on site i.  It transforms
    like (|n,+>, |n,->): O_- = (U(C) O_+ U(C)^dag - U(C^2) O_+ U(C^2)^dag)/sqrt3."""
    si = S.confs[:, i]
    return (sp.diags((si == 0) - 1 / 3), sp.diags(((si == 1).astype(float) - (si == 2)) / np.sqrt(3)))


def op_sign(S, i=0):
    """Real antisymmetric A = X - X^T on site i (X|a> = |a+1>).  J = iA is Hermitian and spans the
    sign representation: U(C) A U(C)^dag = A, U(T) A U(T)^dag = -A."""
    X = _site_flip(S, i, 1)
    return (X - X.T).tocsr()


# ----------------------------------------------------------------------------------------------
# Diagonalization of one block.

def block_hamiltonian(H, B):
    Hb = (B.conj().T @ H @ B)
    return Hb


def central_window(evals, n, center=None):
    """Indices of the n eigenvalues closest to center (default: the mean of evals, which is the
    infinite-temperature energy when evals is the whole spectrum)."""
    e0 = evals.mean() if center is None else center
    return np.sort(np.argsort(np.abs(evals - e0))[:n])


def entropy_from_window(ev_window):
    """S = -log(mean level spacing) of a window of ordered eigenvalues (note's estimator)."""
    ev = np.sort(ev_window)
    return -np.log((ev[-1] - ev[0]) / (len(ev) - 1))
