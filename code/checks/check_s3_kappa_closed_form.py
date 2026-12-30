"""Closed forms of the infinite-temperature weights kappa of the charged S_3 channels, from exact traces over the group elements.
Letter, section "Group symmetry: an S_3 chain", subsection "Charged operators", paragraph "Normalization": kappa_{a->b} = ||P_b O P_a||_F^2 / (dim W_a dim W_b)
(eq. s3kappa). "With m = 3^(L-1), the channels (e,2)->(e,1) and (e,2)->(e,sgn) of Zbar and the channel between the two components stand in the ratios
(m+L)/(m+1), (m-L)/(m-1) and 1, which agree to 2.4e-3 at L=9 and to 1.2e-4 at L=12, and the two channels of iAbar stand in the ratio 2m^2/(m^2-1)." Letter, main
text, paragraph "Checks of the ansatz: Clebsch-Gordan weights": kappa "follows the S_3 CG coefficients up to exponentially small corrections", which the closed forms show to be of order L 3^(1-L). Note, S3 section, paragraph
"Normalization": "In the normalization of the Letter the deviations are smaller, from 6.4e-3 at L=8 to 1.2e-4 at L=12 for Zbar and below 1e-6 for iAbar, and follow in
closed form from character projection". The spread is (max-min)/mean of the three Zbar channel values kappa.
Method: Zbar = (1/L) sum_j Z_j, iAbar = (1/L) sum_j i(X_j - X_j^T) with Z = diag(1,xi,xi^2), X the shift. The projectors are P_a = sum_g W_a(g) U(g) over the six
elements g of S_3 (U(g) permutes the local states, W_a the character weights of the sectors 1, sgn, 2 = lambda xi, 2' = lambda xi^2 of the component (e,.)), and
F_ab = Tr[P_a O^dag P_b O] is expanded in traces over g, h, which factorize over the sites, so that every L up to 12 costs nothing. The method is checked against sparse
brute force (explicit 3^L matrices) at L = 4, 5, 6.  No data are read.
Usage (repository root): python code/checks/check_s3_kappa_closed_form.py     (about 2 s)"""
import sys
import numpy as np
import scipy.sparse as sp
xi = np.exp(2j * np.pi / 3)
FAIL = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)

def perm(a, k):  # x -> a x + k (mod 3)
    M = np.zeros((3, 3))
    for x in range(3): M[(a * x + k) % 3, x] = 1
    return M
els = {'e': perm(1, 0), 'C': perm(1, 1), 'C2': perm(1, 2), 'T': perm(-1, 0), 'TC': perm(-1, 0) @ perm(1, 1), 'TC2': perm(-1, 0) @ perm(1, 2)}
names = list(els); sgn = {n: (-1 if n.startswith('T') else 1) for n in names}
W = {'1': {n: 1 / 6 for n in names}, 'sgn': {n: sgn[n] / 6 for n in names}}
for lab, lam in (('2', xi), ('2p', xi ** 2)):
    W[lab] = {n: 0 for n in names}; W[lab]['e'] = 1 / 3; W[lab]['C'] = np.conj(lam) / 3; W[lab]['C2'] = lam / 3
secs = ['1', 'sgn', '2', '2p']
Z = np.diag([1, xi, xi ** 2]); X = perm(1, 1)
def single_op(kind):
    o = Z if kind == 'Z' else 1j * (X - X.T)
    return o, o.conj().T

def trace_gh(g, h, o, od, L):
    ug, uh = els[g], els[h]
    plain = np.trace(ug @ uh); a0 = np.trace(ug @ od @ uh @ o); a_j = np.trace(ug @ od @ uh); a_k = np.trace(ug @ uh @ o)
    return (a0 * plain ** (L - 1) + (L - 1) * a_j * a_k * plain ** (L - 2)) / L      # O = (1/L) sum_j o_j, Tr[U(g) O^dag U(h) O]
def Fmat(kind, L):
    o, od = single_op(kind); T = {(g, h): trace_gh(g, h, o, od, L) for g in names for h in names}
    return {(a, b): sum(W[a][g] * W[b][h] * T[g, h] for g in names for h in names).real for a in secs for b in secs}
def dims(L): return {a: sum(W[a][g] * np.trace(els[g]) ** L for g in names).real for a in secs}
def kappa(kind, L):
    d = dims(L); return {k: v / (d[k[0]] * d[k[1]]) for k, v in Fmat(kind, L).items()}

def brute_F(kind, L):
    N = 3 ** L; idx = np.arange(N); digs = [(idx // 3 ** i) % 3 for i in range(L)]
    def pm(f): return sp.csr_matrix((np.ones(N), (sum(f(digs[i]) * 3 ** i for i in range(L)), idx)), shape=(N, N))
    U = {'e': pm(lambda d: d), 'C': pm(lambda d: (d + 1) % 3), 'C2': pm(lambda d: (d + 2) % 3), 'T': pm(lambda d: (-d) % 3)}
    U['TC'] = U['T'] @ U['C']; U['TC2'] = U['T'] @ U['C2']
    P = {a: sum(W[a][g] * U[g] for g in names if W[a][g] != 0) for a in secs}
    o, _ = single_op(kind); O = sp.csr_matrix((N, N), dtype=complex)
    for j in range(L):
        K = sp.identity(1, format='csr')
        for i in range(L - 1, -1, -1): K = sp.kron(K, sp.csr_matrix(o if i == j else np.eye(3)), format='csr')
        O = O + K / L
    F = {}
    for a in secs:
        OPa = (O @ P[a]).tocsr()
        for b in secs: F[a, b] = float((abs((P[b] @ OPa).tocsr().data) ** 2).sum())
    return F

print("Product-trace method against explicit 3^L matrices (F_ab = ||P_b O P_a||_F^2, maximal relative difference over the nonzero entries)")
for L in (4, 5, 6):
    for kind in 'ZA':
        Fb = brute_F(kind, L); Fp = Fmat(kind, L)
        d = max(abs(Fb[k] - Fp[k]) / abs(Fb[k]) for k in Fb if Fb[k] > 1e-12)
        print(f"L={L} {kind}bar: {d:.1e}"); check(f"brute force L={L} {kind}", d < 1e-10)

print("\nL | closed forms: relative difference of (2->1, 2->sgn, 2'->2) from k0 (m+L)/(m+1), k0 (m-L)/(m-1), k0 with k0 = 1/(L m); iAbar ratio against 2m^2/(m^2-1)")
SPREAD, IADEV = {}, {}
for L in range(4, 13):
    m = 3 ** (L - 1); k0 = 1 / (L * m); kz = kappa('Z', L); kA = kappa('A', L)
    c1 = k0 * (m + L) / (m + 1); c2 = k0 * (m - L) / (m - 1)
    d = [abs(kz['2', '1'] - c1) / c1, abs(kz['2', 'sgn'] - c2) / c2, abs(kz['2p', '2'] - k0) / k0]
    r = kA['1', 'sgn'] / kA['2', '2']; dr = abs(r / (2 * m * m / (m * m - 1)) - 1)
    v = [kz['2', '1'], kz['2', 'sgn'], kz['2p', '2']]
    SPREAD[L] = (max(v) - min(v)) / np.mean(v); IADEV[L] = abs(r - 2)
    # the other channels of the same operators vanish or repeat
    nz = {k for k, x in kz.items() if x > 1e-12 * k0}
    print(f"{L:2d}  {d[0]:.1e} {d[1]:.1e} {d[2]:.1e}  iA {dr:.1e}   Zbar spread (max-min)/mean {SPREAD[L]:.3e}  iA |r-2| {IADEV[L]:.2e}  spread/(L 3^(1-L)) {SPREAD[L]/(L*3.0**(1-L)):.3f}")
    check(f"closed forms at L={L} (to 1e-12)", max(d + [dr]) < 1e-12 and nz == {('2', '1'), ('2', 'sgn'), ('2p', '2'), ('1', '2p'), ('sgn', '2p')})
print("\nPaper text against the recomputed spreads (the quoted two-digit numbers are the values rounded to two significant digits):")
for L, q in ((8, 6.4e-3), (9, 2.4e-3), (12, 1.2e-4)):
    print(f"  Zbar spread at L={L}: {SPREAD[L]:.3e} (stated {q:.1e})"); check(f"Zbar spread L={L} quoted", float('%.1e' % SPREAD[L]) == q)
check("iAbar deviation of the ratio from 2 below 1e-6 for L=8..12 (note)", all(IADEV[L] < 1e-6 for L in range(8, 13)))
check("spread of order L 3^(1-L): spread/(L 3^(1-L)) between 0.5 and 4 for L=8..12", all(0.5 < SPREAD[L] / (L * 3.0 ** (1 - L)) < 4 for L in range(8, 13)))
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
