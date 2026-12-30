"""Fusion multiplicities of the quantum double D(G) for G = S_3 and G = D_4 (dihedral group of order 8), computed from the characters
of the centralizers (the anyons of D(G) are pairs of a conjugacy class and an irreducible representation of the centralizer) and
the product of characters over the group. The script checks that the anyon characters are orthonormal, that every
multiplicity is a nonnegative integer, and prints the number of anyons, the largest fusion multiplicity N^c_{ab} and the histogram of
all N^c_{ab}. Letter, section "The categorical Wigner--Eckart theorem" (the statement that in all our examples the junction and channel indices are trivial,
which needs fusion multiplicities of at most one): D(S_3) has 8 anyons and D(D_4) has 22, both with all multiplicities 0 or 1.
No data are read. Usage (repository root): python code/checks/check_dg_fusion_multiplicities.py     (about 1 s)"""
# Fusion multiplicities of the quantum double D(G) for G = S3, D4, from D(G) characters.
import itertools, numpy as np
def comp(p, q): return tuple(p[q[i]] for i in range(len(q)))
def inv(p):
    r = [0]*len(p)
    for i, x in enumerate(p): r[x] = i
    return tuple(r)
def closure(gens):
    G = {tuple(range(len(gens[0])))}
    frontier = list(G)
    while frontier:
        new = []
        for g in frontier:
            for s in gens:
                h = comp(s, g)
                if h not in G: G.add(h); new.append(h)
        frontier = new
    return sorted(G)
def classes(H):
    seen, out = set(), []
    for h in H:
        if h in seen: continue
        c = {comp(comp(k, h), inv(k)) for k in H}
        seen |= c; out.append(sorted(c))
    return out
def chars(H):
    n = len(H); idx = {h: i for i, h in enumerate(H)}
    L = {}
    for h in H:
        M = np.zeros((n, n))
        for g in H: M[idx[comp(h, g)], idx[g]] = 1
        L[h] = M
    rng = np.random.default_rng(0)
    M = sum(rng.standard_normal() * sum(L[h] for h in c) for c in classes(H))
    ev = np.linalg.eigvals(M)
    lam = []
    for e in ev:
        if all(abs(e - l) > 1e-6 for l in lam): lam.append(e)
    out = []
    for l in lam:
        P = np.eye(n, dtype=complex)
        for m in lam:
            if m is not l: P = P @ (M - m*np.eye(n)) / (l - m)
        d = int(round(np.sqrt(np.trace(P).real)))
        out.append({h: np.trace(L[h] @ P) / d for h in H})
    return out
def double(G):
    anyons = []
    for c in classes(G):
        a = c[0]
        C = [h for h in G if comp(h, a) == comp(a, h)]
        for chi in chars(C):
            def ch(x, h, a=a, C=C, chi=chi):
                s = 0
                for k in G:
                    if comp(comp(k, a), inv(k)) == x:
                        s += chi[comp(comp(inv(k), h), k)]
                return s / len(C)
            anyons.append(ch)
    pairs = [(x, h) for x in G for h in G if comp(x, h) == comp(h, x)]
    tab = np.array([[A(x, h) for (x, h) in pairs] for A in anyons])
    ip = lambda u, v: np.vdot(u, v) / len(G)
    gram = np.array([[ip(u, v) for v in tab] for u in tab])
    assert np.allclose(gram, np.eye(len(anyons)), atol=1e-9)
    pidx = {p: i for i, p in enumerate(pairs)}
    Nmax, hist = 0, {}
    for i, j in itertools.product(range(len(anyons)), repeat=2):
        prod = np.zeros(len(pairs), dtype=complex)
        for (x, h), k in pidx.items():
            s = 0
            for y in G:
                z = comp(inv(y), x)
                if comp(y, h) == comp(h, y) and comp(z, h) == comp(h, z):
                    s += tab[i, pidx[(y, h)]] * tab[j, pidx[(z, h)]]
            prod[k] = s
        for c in range(len(anyons)):
            m = ip(tab[c], prod)
            assert abs(m - round(m.real)) < 1e-9
            m = int(round(m.real)); hist[m] = hist.get(m, 0) + 1; Nmax = max(Nmax, m)
    return len(anyons), Nmax, hist
S3 = closure([(1, 0, 2), (1, 2, 0)])
D4 = closure([(1, 2, 3, 0), (0, 3, 2, 1)])
for name, G in (("S3", S3), ("D4", D4)):
    n, Nmax, hist = double(G)
    print(f"D({name}): |G|={len(G)}, {n} anyons, max fusion multiplicity {Nmax}, histogram {dict(sorted(hist.items()))}")
