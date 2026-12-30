"""Small-size check of the two gaugings of the Z2^3 type-III chain (dense ED, L = 8, 10).

Three chains with the same couplings.  h, J, K are pairs (odd, even), indexed by the parity of the site j
that labels the term.  Staggering them removes the one-site translation, which exchanges the two flips
and would add coincidences between sectors.
  III : qubits j = 1..L,
        H = sum_j h_j (X_j + Z_{j-1} X_j Z_{j+1}) + J_j Z_j Z_{j+2} + K_j (X_j X_{j+2} + Z_{j-1} X_j X_{j+2} Z_{j+3})
  D4  : eta_odd gauged (Kramers-Wannier on the odd sublattice).  Sites s = 1..L/2 are the even sites, each
        with a plain qubit (X, Z) and a hatted qubit (Xh, Zh).  Map: X_odd -> Zh Zh, Z_{e-1} Z_{e+1} -> Xh_e.
        On-site D4: a = X, z = Xh, c = (1+Xh)/2 + (1-Xh)/2 Z, with c a c^-1 = a z.
  Rep : both flips gauged with the twist (Kennedy-Tasaki): X_j -> X_j, Z_{j-1} Z_{j+1} -> Z_{j-1} X_j Z_{j+1}.

Checks (all printed):
  1. the on-site D4 operators commute with the D4 chain and obey the group relations,
  2. every twisted Hilbert space of the type-III chain (eight twists, the defect built by conjugating the
     terms with the half-line symmetry operator) has the spectrum of the D4 chain with twists {k, kz},
     k = a^{t_even} c^{t_CZ}, at z = (-1)^{t_odd},
  3. resolved dictionary for the on-site twists: twist a^{t_even} z^{(1-eta_odd)/2}, z = (-1)^{t_odd}, a = eta_even,
  4. Kennedy-Tasaki dictionary: charges unchanged, t_odd -> t_odd + (1-eta_even)/2, t_even -> t_even + (1-eta_odd)/2,
  5. the 22 sectors (conjugacy class of the twist, irrep of the centralizer) of the D4 chain.

Run:  python code/checks/check_dual_chains.py 8      (seconds; L = 10 takes a few minutes)
"""
import sys
import itertools
import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], float)
Z = np.diag([1.0, -1.0])


def kron_all(mats):
    out = np.array([[1.0]])
    for m in mats:
        out = np.kron(out, m)
    return out


def cp(c, j):
    """Coupling of the term labelled by site j: c = (odd, even)."""
    return c[0] if j % 2 == 1 else c[1]


# ---------------------------------------------------------------- qubit chains (type-III and Rep(D4))
class Qubits:
    """Qubit chain, sites 1..L.  Z of a site wrapped across the seam picks up the sign of an on-site twist
    eta_odd^t_odd eta_even^t_even."""

    def __init__(self, L, t_odd=0, t_even=0):
        self.L, self.t = L, {1: t_odd, 0: t_even}      # key = site parity (1 odd, 0 even)
        self._X = [kron_all([X if i == j else I2 for i in range(L)]) for j in range(L)]
        self._Z = [kron_all([Z if i == j else I2 for i in range(L)]) for j in range(L)]

    def X(self, j):
        return self._X[(j - 1) % self.L]

    def Z(self, j):
        wraps = (j - 1) // self.L                      # 0 inside, +-1 across the seam
        site = (j - 1) % self.L + 1
        return (-1) ** (abs(wraps) * self.t[site % 2]) * self._Z[site - 1]

    def eta(self, parity):                             # product of X over one sublattice
        out = np.eye(2 ** self.L)
        for j in range(1, self.L + 1):
            if j % 2 == parity:
                out = out @ self.X(j)
        return out


def H_typeIII_bc(q, h, J, K):
    """Type-III chain with an on-site twist, written with the twisted boundary condition of q."""
    L, Xo, Zo = q.L, q.X, q.Z
    H = np.zeros((2 ** L, 2 ** L))
    for j in range(1, L + 1):
        H += cp(h, j) * (Xo(j) + Zo(j - 1) @ Xo(j) @ Zo(j + 1))
        H += cp(J, j) * Zo(j) @ Zo(j + 2)
        H += cp(K, j) * (Xo(j) @ Xo(j + 2) + Zo(j - 1) @ Xo(j) @ Xo(j + 2) @ Zo(j + 3))
    return H


def conj_halfline(xs, zs, to, te, tc):
    """Conjugate the Pauli string prod Z_zs prod X_xs (unwrapped integer sites, X and Z never on the same
    site) by U_{>=1} = (prod_{odd j>=1} X_j)^to (prod_{even j>=1} X_j)^te (prod_{j>=1} CZ_{j,j+1})^tc,
    the CZ part applied first.  Returns (sign, xs, zs)."""
    zs = dict(zs)
    sign = 1
    if tc:
        for j in xs:
            if j >= 1:
                for nb in (j - 1, j + 1):
                    if nb >= 1:
                        zs[nb] = zs.get(nb, 0) ^ 1
    for j, p in zs.items():
        if p and j >= 1 and ((j % 2 == 1 and to) or (j % 2 == 0 and te)):
            sign = -sign
    assert not (set(xs) & {j for j, p in zs.items() if p})
    return sign, xs, zs


def H_typeIII(L, h, J, K, to=0, te=0, tc=0):
    """Type-III chain with a defect of eta_odd^to eta_even^te eta_CZ^tc on the link (L,1): every term, placed
    on the unwrapped line at j in (-L/2, L/2], is conjugated by the half-line symmetry operator.  Far from
    the link the conjugation permutes the terms, so only the terms near the link change."""
    q = Qubits(L)
    H = np.zeros((2 ** L, 2 ** L))
    for jr in range(1, L + 1):
        j = jr if jr <= L // 2 else jr - L
        for coef, xs, zlist in [(cp(h, jr), [j], []), (cp(h, jr), [j], [j - 1, j + 1]),
                                (cp(J, jr), [], [j, j + 2]), (cp(K, jr), [j, j + 2], []),
                                (cp(K, jr), [j, j + 2], [j - 1, j + 3])]:
            sign, xs2, zs2 = conj_halfline(xs, {z: 1 for z in zlist}, to, te, tc)
            M = np.eye(2 ** L)
            for s in xs2:
                M = M @ q.X(s)
            for s, p in zs2.items():
                if p:
                    M = M @ q._Z[(s - 1) % L]
            H += coef * sign * M
    assert np.abs(H - H.T).max() < 1e-12
    return H


def H_rep(q, h, J, K):
    """Kennedy-Tasaki dual: X_j -> X_j, Z_{j-1} Z_{j+1} -> Z_{j-1} X_j Z_{j+1}."""
    L, Xo, Zo = q.L, q.X, q.Z
    H = np.zeros((2 ** L, 2 ** L))
    for j in range(1, L + 1):
        H += cp(h, j) * (Xo(j) + Zo(j - 1) @ Zo(j + 1))
        H += cp(J, j) * Zo(j) @ Xo(j + 1) @ Zo(j + 2)              # image of Z_j Z_{j+2}
        H += cp(K, j) * (Xo(j) @ Xo(j + 2) + Zo(j - 1) @ Zo(j + 3))
    return H


# ---------------------------------------------------------------- D4 chain, 4-state sites
x1, z1 = np.kron(X, I2), np.kron(Z, I2)             # plain qubit of a site
xh, zh = np.kron(I2, X), np.kron(I2, Z)             # hatted qubit
D4 = {'1': np.eye(4), 'a': x1, 'z': xh, 'c': (np.eye(4) + xh) / 2 + (np.eye(4) - xh) / 2 @ z1}
D4['az'] = D4['a'] @ D4['z']
D4['cz'] = D4['c'] @ D4['z']
D4['ac'] = D4['a'] @ D4['c']
D4['acz'] = D4['ac'] @ D4['z']
ELEMS = ['1', 'z', 'a', 'az', 'c', 'cz', 'ac', 'acz']
CLASSES = {'1': ['1'], 'z': ['z'], 'a': ['a', 'az'], 'c': ['c', 'cz'], 'ac': ['ac', 'acz']}
CLASS_OF = {e: k for k, v in CLASSES.items() for e in v}
CLS_ORDER = ['1', 'z', 'a', 'c', 'ac']
CHARS = {'A1': [1, 1, 1, 1, 1], 'A2': [1, 1, -1, -1, 1], 'B1': [1, 1, 1, -1, -1], 'B2': [1, 1, -1, 1, -1],
         'E': [2, -2, 0, 0, 0]}                      # characters of D4 on the classes 1, z, a, c, ac


def glob(k, n):
    return kron_all([D4[k]] * n)


def H_D4(n, g, h, J, K):
    """D4 chain twisted by g.  Site s is the even site e = 2s, the odd-site couplings sit on the hatted
    qubits.  An operator on a site wrapped across the seam is conjugated by the 4x4 matrix of g."""
    G = D4[g]

    def S(o, s):
        for _ in range((s - 1) // n):
            o = G @ o @ G.conj().T
        return kron_all([o if i == (s - 1) % n else np.eye(4) for i in range(n)])

    (ho, he), (Jo, Je), (Ko, Ke) = h, J, K
    H = np.zeros((4 ** n, 4 ** n))
    for s in range(1, n + 1):
        H += he * (S(x1, s) + S(xh @ x1, s))                                      # X_e, Z X_e Z
        H += ho * (S(zh, s) @ S(zh, s + 1) + S(z1 @ zh, s) @ S(z1 @ zh, s + 1))    # X_{e+1}, Z X_{e+1} Z
        H += Je * S(z1, s) @ S(z1, s + 1) + Jo * S(xh, s)                          # Z_e Z_{e+2}, Z_{e-1} Z_{e+1}
        H += Ke * (S(x1, s) @ S(x1, s + 1) + S(xh @ x1, s) @ S(xh @ x1, s + 1))
        H += Ko * (S(zh, s) @ S(zh, s + 2) + S(z1 @ zh, s) @ S(z1 @ zh, s + 2))
    return H


# ---------------------------------------------------------------- spectra
def block_spectrum(H, P):
    w, v = np.linalg.eigh((P + P.conj().T) / 2)
    B = v[:, w > 0.5]
    return np.linalg.eigvalsh(B.conj().T @ H @ B) if B.shape[1] else np.array([])


def resolved(H, charges):
    """Spectra of H in the joint eigenspaces of commuting involutions: {(c1, c2, ..): eigenvalues}."""
    N = H.shape[0]
    out = {}
    for c in charges:
        assert np.abs(H @ c - c @ H).max() < 1e-10, 'charge does not commute with H'
    for signs in itertools.product([1, -1], repeat=len(charges)):
        P = np.eye(N)
        for s, c in zip(signs, charges):
            P = P @ (np.eye(N) + s * c) / 2
        out[signs] = block_spectrum(H, P)
    return out


def same(a, b, tol=1e-9):
    return len(a) == len(b) and len(a) > 0 and np.abs(np.sort(a) - np.sort(b)).max() < tol


def degeneracies(ev, tol=1e-9):
    ev = np.sort(ev)
    return sorted(set(len(g) for g in np.split(ev, np.where(np.diff(ev) > tol)[0] + 1)))


def d4_sectors(n, h, J, K):
    """Spectra of the D4 chain by (twist g, irrep of the centralizer of g)."""
    N = 4 ** n
    U = {k: glob(k, n) for k in ELEMS}
    out = {}
    for g in ELEMS:
        H = H_D4(n, g, h, J, K)
        cent = [k for k in ELEMS if np.abs(D4[k] @ D4[g] - D4[g] @ D4[k]).max() < 1e-12]
        for k in cent:
            assert np.abs(H @ U[k] - U[k] @ H).max() < 1e-9, (g, k)
        if len(cent) == 8:                           # central twist: irreps of D4
            for name, chi in CHARS.items():
                P = sum(chi[CLS_ORDER.index(CLASS_OF[k])] * U[k] for k in ELEMS) * chi[0] / 8
                out[(g, name)] = block_spectrum(H, P)
        elif g in ('ac', 'acz'):                     # centralizer Z4 generated by ac
            for m, lab in enumerate(['1', 'i', '-1', '-i']):
                P = sum(np.conj(1j ** m) ** p * np.linalg.matrix_power(U['ac'], p) for p in range(4)) / 4
                out[(g, 'ac=' + lab)] = block_spectrum(H, P)
        else:                                        # centralizer Z2 x Z2 generated by z and a (or c)
            k2 = 'a' if g in ('a', 'az') else 'c'
            for sz, sk in itertools.product([1, -1], repeat=2):
                P = (np.eye(N) + sz * U['z']) @ (np.eye(N) + sk * U[k2]) / 4
                out[(g, 'z=%+d,%s=%+d' % (sz, k2, sk))] = block_spectrum(H, P)
    return out


def main(L):
    n = L // 2
    h, J, K = (1.0, 0.9), (1.0, 1.15), (0.5, 0.4)
    print('L = %d, staggered couplings (odd, even): h %s J %s K %s' % (L, h, J, K))

    # 1. on-site D4
    H0 = H_D4(n, '1', h, J, K)
    A, Zc, C = glob('a', n), glob('z', n), glob('c', n)
    one = np.eye(4 ** n)
    print('1. D4 chain: max |[H,a]|, |[H,z]|, |[H,c]| =', *(np.abs(H0 @ U - U @ H0).max() for U in (A, Zc, C)))
    print('   a^2, c^2, z^2 = 1:', *(np.abs(U @ U - one).max() for U in (A, C, Zc)),
          '| c a c^-1 = a z:', np.abs(C @ A @ C.T - A @ Zc).max(), '| (ac)^2 = z:', np.abs(A @ C @ A @ C - Zc).max())

    # type-III: the eight twisted Hilbert spaces
    III_full, III_res = {}, {}
    for to, te, tc in itertools.product([0, 1], repeat=3):
        H = H_typeIII(L, h, J, K, to, te, tc)
        III_full[(to, te, tc)] = np.linalg.eigvalsh(H)
        if tc == 0:
            q = Qubits(L, to, te)
            assert np.abs(H - H_typeIII_bc(q, h, J, K)).max() < 1e-12     # same as the boundary-condition form
            for (uo, ue), e in resolved(H, [q.eta(1), q.eta(0)]).items():
                III_res[(to, te, uo, ue)] = e
    print('   type-III level degeneracies by twist (t_odd,t_even,t_CZ):',
          {k: degeneracies(v) for k, v in III_full.items()})

    # 2. whole twisted spaces against the D4 chain
    D4z, D4za = {}, {}
    for g in ELEMS:
        H = H_D4(n, g, h, J, K)
        for (sz,), e in resolved(H, [Zc]).items():
            D4z[(g, sz)] = e
        if g in ('1', 'z', 'a', 'az'):
            for (sz, sa), e in resolved(H, [Zc, A]).items():
                D4za[(g, sz, sa)] = e
    print('2. type-III twist (t_odd,t_even,t_CZ)  <->  D4 twists {k, kz}, k = a^t_even c^t_CZ, at z = (-1)^t_odd')
    for (to, te, tc), ev in III_full.items():
        k = {(0, 0): '1', (1, 0): 'a', (0, 1): 'c', (1, 1): 'ac'}[(te, tc)]
        kz = {'1': 'z', 'a': 'az', 'c': 'cz', 'ac': 'acz'}[k]
        union = np.concatenate([D4z[(k, (-1) ** to)], D4z[(kz, (-1) ** to)]])
        print('   %s <-> {%s, %s}, z = %+d : %s' % ((to, te, tc), k, kz, (-1) ** to, same(ev, union)))

    # 3. resolved D4 dictionary
    tw = {(0, 0): '1', (0, 1): 'z', (1, 0): 'a', (1, 1): 'az'}
    ok = all(same(ev, D4za[(tw[(te, (1 - uo) // 2)], (-1) ** to, ue)]) for (to, te, uo, ue), ev in III_res.items())
    print('3. D4 dictionary (on-site twists): twist a^t_even z^{(1-eta_odd)/2}, z = (-1)^t_odd, a = eta_even :', ok)
    order = sorted(III_res, key=lambda k: (k[0], k[1], -k[2], -k[3]))
    for key in order:
        print('     III (t_odd,t_even | eta_odd,eta_even) = (%d,%d | %+d,%+d) -> D4 (twist, z, a) %s'
              % (key + ([k for k, e in D4za.items() if same(III_res[key], e)],)))

    # 4. Kennedy-Tasaki dictionary
    REP = {}
    for to, te in itertools.product([0, 1], repeat=2):
        q = Qubits(L, to, te)
        for (uo, ue), e in resolved(H_rep(q, h, J, K), [q.eta(1), q.eta(0)]).items():
            REP[(to, te, uo, ue)] = e
    ok = all(same(ev, REP[((to + (1 - ue) // 2) % 2, (te + (1 - uo) // 2) % 2, uo, ue)])
             for (to, te, uo, ue), ev in III_res.items())
    print('4. KT dictionary: charges unchanged, t_odd -> t_odd + (1-eta_even)/2, t_even -> t_even + (1-eta_odd)/2 :', ok)
    for key in order:
        print('     III (%d,%d | %+d,%+d) -> Rep (t_odd,t_even,eta_odd,eta_even) %s'
              % (key + ([k for k, e in REP.items() if same(III_res[key], e)],)))

    # 5. the 22 sectors of the D4 chain
    tab = d4_sectors(n, h, J, K)
    print('5. D4 chain: sectors (class of the twist, irrep of the centralizer)')
    count = 0
    for cls, members in CLASSES.items():
        g0 = members[0]
        for lab in sorted(l for (g, l) in tab if g == g0):
            spec = tab[(g0, lab)]
            count += 1
            line = '   [%s] x %-12s dim %5d, degeneracies %s' % (cls, lab, len(spec), degeneracies(spec))
            if len(members) > 1:                     # the same anyon in the conjugate twisted chain
                partner = [l for (g, l) in tab if g == members[1] and same(spec, tab[(g, l)])]
                line += ', isospectral in the %s-twisted chain with %s' % (members[1], partner)
            print(line)
    print('   %d sectors, total dimension %d = 8 x 4^(L/2) = %d' % (count, sum(len(v) for v in tab.values()), 8 * 4 ** n))

    # 6. the image of eta_CZ maps the a-twisted D4 chain onto the az-twisted one
    print('6. max |U(c) H_a U(c)^-1 - H_az| =', np.abs(C @ H_D4(n, 'a', h, J, K) @ C.T - H_D4(n, 'az', h, J, K)).max())

    # 7. untwisted gauging of both flips (X_j -> Z_{j-1} Z_{j+1}, Z_{j-1} Z_{j+1} -> X_j) against the KT dual
    q = Qubits(L)
    HS = np.zeros((2 ** L, 2 ** L))
    for j in range(1, L + 1):
        HS += cp(h, j) * (q.Z(j - 1) @ q.Z(j + 1) + q.Z(j - 1) @ q.X(j) @ q.Z(j + 1))
        HS += cp(J, j) * q.X(j + 1)
        HS += cp(K, j) * (q.Z(j - 1) @ q.Z(j + 3) + q.Z(j - 1) @ q.X(j) @ q.X(j + 2) @ q.Z(j + 3))
    V = np.eye(2 ** L)
    for j in range(1, L + 1):
        V = V @ (np.eye(2 ** L) + q.Z(j) + q.Z(j + 1) - q.Z(j) @ q.Z(j + 1)) / 2
    HR = H_rep(q, h, J, K)
    print('7. max |V H_S V - H_Rep| (V the cluster entangler) =', np.abs(V @ HS @ V - HR).max())

    # 8. the non-invertible operator D = T D_e D_o of Seifnashri and Shao on the KT dual
    one = np.eye(2 ** L)
    rot = lambda P: (one - 1j * P) / np.sqrt(2)

    def kw(par):                                      # sequential Kramers-Wannier operator on one sublattice
        sites = [j for j in range(1, L + 1) if j % 2 == par]
        D = one.astype(complex)
        for i, j in enumerate(sites):                 # rightmost factor first
            if i > 0:
                D = rot(q.Z(j) @ q.Z(sites[i - 1])) @ D
            D = rot(q.X(j)) @ D
        return np.exp(2j * np.pi * L / 16) * (one + q.eta(par)) / np.sqrt(2) @ D

    T = np.zeros((2 ** L, 2 ** L))                    # translation by one site, T X_j T^-1 = X_{j+1}
    for s in range(2 ** L):
        bits = [(s >> (L - 1 - i)) & 1 for i in range(L)]
        t = bits[-1:] + bits[:-1]
        T[sum(b << (L - 1 - i) for i, b in enumerate(t)), s] = 1
    assert np.abs(T @ q.X(1) @ T.T - q.X(2)).max() < 1e-12
    Dop = T @ kw(0) @ kw(1)
    ee, eo = q.eta(0), q.eta(1)
    print('8. D = T D_e D_o on the KT dual: max |[D, H_Rep]| =', np.abs(Dop @ HR - HR @ Dop).max(),
          '| |D^2 - (1 + eta_e + eta_o + eta_e eta_o)| =', np.abs(Dop @ Dop - (one + ee + eo + ee @ eo)).max())
    print('   |D X_j - Z_{j-1} Z_{j+1} D| (j = 1, 2) =', np.abs(Dop @ q.X(1) - q.Z(0) @ q.Z(2) @ Dop).max(),
          np.abs(Dop @ q.X(2) - q.Z(1) @ q.Z(3) @ Dop).max(), '| |eta_e D - D| =', np.abs(ee @ Dop - Dop).max())


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
