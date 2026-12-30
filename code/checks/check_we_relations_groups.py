"""Exact finite-size checks of the Wigner--Eckart structure in two group-symmetric chains, by dense exact diagonalization.
Part A, S_3 chain (L = 6, 7, Potts couplings at distance 1 and 2 and the field X + X^T): the commutation of H with U(T)
and U(C), the transformation of the charged operators Zbar and iAbar under the symmetry, the four blocks 1, sgn, xi and its
partner xi^2 of the energy eigenbasis, the selection rules (all matrix elements between blocks that the fusion rules forbid, and
the norms of the allowed ones), and the Wigner--Eckart relations between the components of a multiplet (five relative residuals).
Part B, type-III Z_2^3 chain twisted by eta_even (L = 8, 10): the symmetry algebra of the twisted Hamiltonian, the block basis at
epsilon = +1 and -1, and the decomposition of the operators Z1Z3, eta_odd Z1Z3, etatilde_CZ Z1Z3, Z1 and Z2 into a Pauli matrix on
the two-dimensional charge space times a reduced operator (residual against the predicted Pauli matrix), including the reduced
operator of Z1 against the matrix elements of eta_CZ.
Everything is built from the Hamiltonians and no data are read. Usage (repository root): python code/checks/check_we_relations_groups.py
(about 40 s)"""
import numpy as np, itertools
from functools import reduce
nrm = lambda A: np.abs(A).max() if A.size else 0.0
def rel(A, B=None, ref=None):
    D = A if B is None else A - B
    r = ref if ref is not None else max(nrm(A), 1e-300)
    return nrm(D) / r
opn = lambda A: np.linalg.norm(A, 2)

# ---------------- Part A: S3 chain ----------------
def partA(L):
    print(f"\n===== Part A: S3 chain, L={L} =====")
    d = 3; xi = np.exp(2j*np.pi/3)
    X1 = np.roll(np.eye(3), 1, axis=0).astype(complex)   # X|s>=|s+1>
    Z1 = np.diag([1, xi, xi**2])
    I3 = np.eye(3)
    def site(op, i):
        return reduce(np.kron, [op if k == i else I3 for k in range(L)])
    Xs = [site(X1, i) for i in range(L)]; Zs = [site(Z1, i) for i in range(L)]
    N = d**L
    diag_s = np.array(list(itertools.product(range(3), repeat=L)))  # site 0 most significant
    H = np.zeros((N, N), complex)
    for i in range(L):
        for dist in (1, 2):
            j = (i+dist) % L
            H += np.diag((diag_s[:, i] == diag_s[:, j]).astype(float))
        H += Xs[i] + Xs[i].T
    Tm = np.zeros((3, 3)); Tm[0, 0] = 1; Tm[2, 1] = 1; Tm[1, 2] = 1   # 1->2, 2->1
    UT = reduce(np.kron, [Tm]*L).astype(complex)
    UC = reduce(np.kron, [X1]*L)
    Zb = sum(Zs)/L; Zbd = Zb.conj().T
    A = sum(Xs[j] - Xs[j].T for j in range(L))
    iAb = 1j*A/L
    print("||[H,U(T)]|| =", opn(H@UT-UT@H), " ||[H,U(C)]|| =", opn(H@UC-UC@H))
    print("U(C) Zbar U(C)^dag = xi^2 Zbar residual:", rel(UC@Zb@UC.conj().T, xi**2*Zb),
          "  (vs xi Zbar:", rel(UC@Zb@UC.conj().T, xi*Zb), ")")
    print("U(T) Zbar U(T) = Zbar^dag residual:", rel(UT@Zb@UT, Zbd))
    print("U(C) A U(C)^dag = A residual:", rel(UC@A@UC.conj().T, A, nrm(A)))
    print("U(T) A U(T) = -A residual:", rel(UT@A@UT, -A, nrm(A)))
    I = np.eye(N)
    UC2 = UC@UC
    P1 = (I+UC+UC2+UT+UT@UC+UT@UC2)/6
    Psg = (I+UC+UC2-UT-UT@UC-UT@UC2)/6
    Pxi = (I + xi**-1*UC + xi**-2*UC2)/3
    def basis(P):
        w, v = np.linalg.eigh((P+P.conj().T)/2)
        V = v[:, w > 0.5]
        e, u = np.linalg.eigh(V.conj().T@H@V)
        return V@u, e
    V1, e1 = basis(P1); Vs, es = basis(Psg); Vx, ex = basis(Pxi)
    Vx2 = UT@Vx
    print("dims: 1 %d, sgn %d, xi %d (total %d)" % (V1.shape[1], Vs.shape[1], Vx.shape[1], N))
    print("check U(C)=xi on xi basis:", nrm(UC@Vx - xi*Vx), " U(C)=xi^2 on partner:", nrm(UC@Vx2 - xi**2*Vx2),
          " partner energy resid:", nrm(H@Vx2 - Vx2*ex[None, :]))
    Vb = {'1': V1, 'sgn': Vs, 'xi': Vx, 'xi2': Vx2}
    print("A1 selection rules: ||P_b O P_a||/||O||  (rows b, cols a)")
    allowed = {'Zbar': {('1','xi2'), ('sgn','xi2'), ('xi','1'), ('xi','sgn'), ('xi2','xi')},
               'iAbar': {('1','sgn'), ('sgn','1'), ('xi','xi'), ('xi2','xi2')}}
    names = ['1', 'sgn', 'xi', 'xi2']
    for oname, O in (('Zbar', Zb), ('iAbar', iAb)):
        nO = np.linalg.norm(O)
        print(f" O={oname}   (a->b; columns a)   " + "  ".join(f"{a:>9}" for a in names))
        worst = 0
        for b in names:
            row = []
            for a in names:
                v = np.linalg.norm(Vb[b].conj().T@O@Vb[a])/nO   # P_b O P_a restricted to bases
                row.append(v)
                if (a, b) not in allowed[oname]: worst = max(worst, v)
            print(f"   b={b:>5}            " + "  ".join(f"{v:9.2e}" for v in row))
        print(f"  max over forbidden entries ({oname}): {worst:.2e}")
        # rank-independent check: allowed entries should be nonzero
        print("  allowed entries norms:", {f"{a}->{b}": float(f"{np.linalg.norm(Vb[b].conj().T@O@Vb[a])/nO:.3e}") for (a, b) in sorted(allowed[oname])})
    m = lambda b, O, a: Vb[b].conj().T@O@Vb[a]
    print("A2 WE relations (relative residuals):")
    pairs = [("<1,n|Zb|xi,m> = <1,n|Zb^dag|xi2,m>", m('1', Zb, 'xi'), m('1', Zbd, 'xi2')),
             ("<sgn,n|Zb|xi,m> = -<sgn,n|Zb^dag|xi2,m>", m('sgn', Zb, 'xi'), -m('sgn', Zbd, 'xi2')),
             ("<xi2,n|Zb|1,m> = <xi,n|Zb^dag|1,m>", m('xi2', Zb, '1'), m('xi', Zbd, '1')),
             ("<xi,n|Zb|xi2,m> = <xi2,n|Zb^dag|xi,m>", m('xi', Zb, 'xi2'), m('xi2', Zbd, 'xi')),
             ("<xi,n|iAb|xi,m> = -<xi2,n|iAb|xi2,m>", m('xi', iAb, 'xi'), -m('xi2', iAb, 'xi2'))]
    res = {}
    for lab, a, b in pairs:
        r = rel(a, b, max(nrm(a), nrm(b))); res[lab] = r
        print(f"  {lab:48s} {r:.2e}   (max|elem|={nrm(a):.3e})")
    print("Frobenius norms: Zb xi->1: %.4f, Zb xi->sgn: %.4f, iAb 1->sgn: %.4f, iAb xi->xi: %.4f" % (
        np.linalg.norm(m('1', Zb, 'xi')), np.linalg.norm(m('sgn', Zb, 'xi')),
        np.linalg.norm(m('sgn', iAb, '1')), np.linalg.norm(m('xi', iAb, 'xi'))))

# ---------------- Part B: type-III chain ----------------
def partB(L):
    print(f"\n===== Part B: type-III Z2^3 chain, eta_even-twisted, L={L} =====")
    N = 2**L
    sx = np.array([[0, 1], [1, 0]], complex); sz = np.diag([1., -1]).astype(complex)
    # sites 1..L ; bit for site j is the (j-1)th most significant
    zdiag = [np.array([1-2*((s >> (L-j)) & 1) for s in range(N)], float) for j in range(1, L+1)]  # index j-1
    flips = lambda j: np.array([s ^ (1 << (L-j)) for s in range(N)])
    def Xop(j):
        M = np.zeros((N, N)); M[flips(j), np.arange(N)] = 1; return M
    Xs = {j: Xop(j) for j in range(1, L+1)}
    def Zd(k, tw):   # returns (sign, diag vector) for Z_k, k may be outside 1..L by one wrap
        if 1 <= k <= L: return 1.0, zdiag[k-1]
        r = k-L if k > L else k+L
        sign = (-1)**(r+1) if tw else 1.0
        return sign, zdiag[r-1]
    def Xw(k):
        return Xs[(k-1) % L + 1]
    def build(tw, h=1., J=1., K=.5):
        Hm = np.zeros((N, N))
        for j in range(1, L+1):
            def zs(ks):
                sg = 1.0; d = np.ones(N)
                for k in ks:
                    s_, d_ = Zd(k, tw); sg *= s_; d = d*d_
                return sg*d
            Hm += h*Xw(j) + h*(zs([j-1, j+1])[:, None]*Xw(j))
            Hm += np.diag(J*zs([j, j+2]))
            XX = Xw(j)@Xw(j+2)
            Hm += K*XX + K*(zs([j-1, j+3])[:, None]*XX)
        return Hm
    Htw = build(True)
    eo = reduce(lambda a, b: a@b, [Xs[j] for j in range(1, L+1, 2)])
    ee = reduce(lambda a, b: a@b, [Xs[j] for j in range(2, L+1, 2)])
    cz = np.ones(N)
    for j in range(1, L+1):
        k = j % L + 1
        cz = cz*(1+zdiag[j-1]+zdiag[k-1]-zdiag[j-1]*zdiag[k-1])/2
    ecz = np.diag(cz); etc = ecz@np.diag(zdiag[0])
    c = lambda A, B: opn(A@B-B@A); ac = lambda A, B: opn(A@B+B@A)
    print("||[Htw,eta_odd]|| %.1e  ||[Htw,eta_even]|| %.1e  ||[Htw,etat_CZ]|| %.1e" % (c(Htw, eo), c(Htw, ee), c(Htw, etc)))
    print("||{etat_CZ,eta_odd}|| %.1e  ||[etat_CZ,eta_even]|| %.1e  ||[eta_odd,eta_even]|| %.1e" % (ac(etc, eo), c(etc, ee), c(eo, ee)))
    print("etat_CZ^2 = 1 residual: %.1e" % opn(etc@etc-np.eye(N)))
    Z = lambda j: np.diag(zdiag[j-1])
    ops = {"B1 Z1Z3": Z(1)@Z(3), "B2 eta_odd Z1Z3": eo@Z(1)@Z(3), "B3 etat_CZ Z1Z3": etc@Z(1)@Z(3), "B4 Z1": Z(1)}
    paulis = {'1': np.eye(2), 'sx': np.array([[0, 1], [1, 0]]), 'sy': np.array([[0, -1j], [1j, 0]]), 'sz': np.diag([1, -1])}
    def fit(Bm):
        # Bm: dict (s,t)->block, s,t in 0(+),1(-). Return best pauli, residual, O_M
        best = None
        ref = max(nrm(Bm[(s, t)]) for s in (0, 1) for t in (0, 1))
        for nm, sg in paulis.items():
            OM = sum(np.conj(sg[s, t])*Bm[(s, t)] for s in (0, 1) for t in (0, 1))/2
            r = max(nrm(Bm[(s, t)] - sg[s, t]*OM) for s in (0, 1) for t in (0, 1))/ref
            if best is None or r < best[1]: best = (nm, r, OM)
        return best
    bases = {}
    for eps in (+1, -1):
        P = (np.eye(N)+eps*ee)@(np.eye(N)+eo)/4
        w, v = np.linalg.eigh(P); V = v[:, w > .5]
        e, u = np.linalg.eigh(V.T@Htw@V); Vp = V@u
        Vm = etc@Vp
        print(f"eps={eps:+d}: block dim {Vp.shape[1]}; |-> eta_odd=-1 resid %.1e, eta_even=eps resid %.1e, energy resid %.1e, orthonormal resid %.1e" % (
            nrm(eo@Vm+Vm), nrm(ee@Vm-eps*Vm), nrm(Htw@Vm-Vm*e[None, :]), nrm(Vm.conj().T@Vm-np.eye(len(e)))))
        bases[eps] = (Vp, Vm, e)
    Vp, Vm, e = bases[+1]
    def blocks(O, src, tgt):
        S = [src[0], src[1]]; T = [tgt[0], tgt[1]]
        return {(s, t): T[s].T@O@S[t] for s in (0, 1) for t in (0, 1)}
    n = len(e); mid = slice(n//4, 3*n//4)
    expect = {"B1 Z1Z3": '1', "B2 eta_odd Z1Z3": 'sz', "B3 etat_CZ Z1Z3": 'sx', "B4 Z1": 'sx'}
    for nm, O in ops.items():
        Bm = blocks(O, bases[+1], bases[+1])
        pn, r, OM = fit(Bm)
        # also report residual for the predicted Pauli
        sg = paulis[expect[nm]]; OMp = sum(np.conj(sg[s, t])*Bm[(s, t)] for s in (0, 1) for t in (0, 1))/2
        ref = max(nrm(Bm[k]) for k in Bm)
        rp = max(nrm(Bm[(s, t)]-sg[s, t]*OMp) for s in (0, 1) for t in (0, 1))/ref
        extra = ""
        if nm.startswith("B1") or nm.startswith("B2") or nm.startswith("B3"):
            extra = "  mean diag(O_M) mid-half = %.5f" % np.real(np.mean(np.diag(OMp)[mid]))
        print(f"{nm:18s} best Pauli {pn:3s} (resid {r:.1e}); predicted {expect[nm]:3s} resid {rp:.1e}; max|O|={ref:.3f}{extra}")
        if nm == "B4 Z1":
            R = Vp.T@ecz@Vp; Bpm = Bm[(0, 1)]
            rr = min(rel(Bpm, R, nrm(Bpm)), rel(Bpm, -R, nrm(Bpm)))
            print("   B4 reduced operator: <+,n|Z1|-,m> vs <+,n|eta_CZ|+,m> (up to sign) resid %.1e (+: %.1e, -: %.1e), max|eta_CZ elem|=%.3f" % (rr, rel(Bpm, R, nrm(Bpm)), rel(Bpm, -R, nrm(Bpm)), nrm(R)))
    Bm = blocks(Z(2), bases[+1], bases[-1])
    pn, r, OM = fit(Bm)
    print(f"B5 Z2 (eps=+1 -> eps=-1): best Pauli {pn} resid {r:.1e}; identity-pattern resid {max(nrm(Bm[(0,0)]-Bm[(1,1)]), nrm(Bm[(0,1)]), nrm(Bm[(1,0)]))/max(nrm(Bm[k]) for k in Bm):.1e}; max|elem|={max(nrm(Bm[k]) for k in Bm):.3f}")

for L in (6, 7): partA(L)
for L in (8, 10): partB(L)
