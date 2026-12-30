"""Derivation checks for the closed forms of the Letter. Exact where possible (sympy), else mpmath/scipy."""
import sympy as sp, numpy as np
from scipy.special import ellipe
phi = (1 + sp.sqrt(5)) / 2
R1 = sp.exp(4*sp.pi*sp.I/5); Rt = sp.exp(-3*sp.pi*sp.I/5)
# 1. chirality ratio: caps, junction classes, c2, c3, closed form
v21 = sp.Matrix([phi**sp.Rational(-1,2), phi**sp.Rational(-1,2), -phi**sp.Rational(-1,2), 1])
cls = {2: [0], 1: [1, 2], 0: [3]}                      # power of R1 in v_(1,tau)/v_(tau,1) = (R1^2, R1, R1, 1)
zeta = sp.Matrix([1, 1, 1, 1])
I = {k: sp.nsimplify(sum(sp.conjugate(v21[a])*zeta[a] for a in idx)) for k, idx in cls.items()}
c2 = I[0] + I[1] + I[2]; c3 = I[0] + sp.conjugate(R1)*I[1] + sp.conjugate(R1)**2*I[2]
X = sp.simplify(sp.Abs(c2)**2 / sp.Abs(c3)**2)
Xcf = (phi**sp.Rational(5,2) + 2*phi) / (phi**sp.Rational(5,2) + 1)
print("1. I_k =", {k: sp.simplify(v) for k, v in I.items()})
print("   conj(R1)^2 == exp(2 pi i/5):", sp.simplify(sp.conjugate(R1)**2 - sp.exp(2*sp.pi*sp.I/5)) == 0,
      "  -R_tau == conj(R1)^2:", sp.simplify(-Rt - sp.conjugate(R1)**2) == 0)
print("   X =", sp.N(X, 15), " closed form =", sp.N(Xcf, 15), " equal:", abs(sp.N(X - Xcf, 30)) < 1e-25)
# 2. Hoyt magnitude ratio
def gamma_formula(q): return np.pi/2*(1+q*q)/ellipe(1-q*q)**2
rng = np.random.default_rng(1)
for q in (0.0, 0.25, 0.5, 1.0):
    z = rng.normal(size=4_000_000) + 1j*q*rng.normal(size=4_000_000); r = np.abs(z)
    print(f"2. q={q}: Gamma formula {gamma_formula(q):.5f}  Monte Carlo {np.mean(r*r)/np.mean(r)**2:.5f}")
print(f"   limits pi/2={np.pi/2:.5f} 4/pi={4/np.pi:.5f}")
# 3. intertwiner normalization
c2n = 4/sp.sqrt(5)*(1 - 2*phi**sp.Rational(-3,2))
print("3. c^2 closed form =", sp.N(c2n, 16))
# 4. S3 identity-map strength ratios from block dimensions, and the isotopy factor
L = sp.symbols('L', positive=True)
d_e1 = (3**L + 3)/6; d_esgn = (3**L - 3)/6; d_e2 = 3**(L-1)
print("4. exp((S_e2-S_e1)/2) ->", sp.limit(sp.sqrt(d_e2/d_e1), L, sp.oo), "  exp((S_sgn-S_e1)/2) ->", sp.limit(sp.sqrt(d_esgn/d_e1), L, sp.oo))
print("   isotopy (d_a/d_b)^(1/2) ratios, target (t,+) d=3: (e,2)/(e,1) =", sp.sqrt(sp.Rational(2,3))/sp.sqrt(sp.Rational(1,3)), " (e,sgn)/(e,1) = 1")
# 5. Limiting magnitude of the periodic-sector difference after (S53)
print("5. (phi^-1/2)^2 = phi^-1:", sp.simplify(phi**sp.Rational(-1,2)**2) if False else sp.simplify((phi**sp.Rational(-1,2))**2 - 1/phi) == 0)
# 6. Fibonacci block dimensions: periodic chain dim = Lucas number = F_{L-1}+F_{L+1}; Wt eigenvalue multiplicities
def count_periodic(L):
    import itertools
    return sum(1 for s in itertools.product((0,1), repeat=L) if all(not (s[i]==0 and s[(i+1)%L]==0) for i in range(L)))
F = lambda n: sp.fibonacci(n)
print("6. periodic dims == F_{L-1}+F_{L+1}:", all(count_periodic(L_) == F(L_-1)+F(L_+1) for L_ in range(4, 15)))
