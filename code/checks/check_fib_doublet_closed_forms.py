"""Closed forms for the operators dressed with the caps (note, subsection "Defect-creating operators", paragraph "Numerics"). The caps are left eigenvectors of Q,
so these are not operators of definite charge (check_fib_charge_phases.py), but each cap is mapped to itself by the antiunitary symmetry up to the phase kappa.
From b6_common.py (cap frame FR = columns w_a, w_b, v_2, v_3 normalized, lock spectrum lam, lock phases s):
 - the weights (c_1, c_2) of the equal-weight string zeta=(1,1,1,1):  c = solve(FR, ones(4)),  note: (|c_1|,|c_2|) ~ (0.53, 1.42)
 - the kappa list (R1bar, -1, R_tau, -1), the phases -arg(kappa)/2 (the line of the matrix elements: D_mn in e^{-i arg(kappa)/2} R)
   reduced mod pi (a ray is a line), expected (2pi/5, pi/2, 3pi/10, pi/2)
 - the difference of the phases of the two (tau,tau) caps, note: pi/10;  kappa_(tau,1)/kappa_(1,tau) = -R_tau = R1bar^2
Usage: python check_fib_doublet_closed_forms.py
"""
import os
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
DATA = FIB.rstrip("/")
workdir()                                       # scratch files (Wtau caches) go to WORK_DIR
import numpy as np
import b6_common as B
from fractions import Fraction

pi = np.pi
def frac_pi(x, mod=None):
    """x in radians -> string 'a/b pi' (reduced mod `mod` radians if given), and the float in units of pi."""
    u = x / pi
    if mod: u = u % (mod / pi)
    f = Fraction(u).limit_denominator(40)
    return f"{f} pi", u

print("phi =", B.phi, "   R_1 = exp(4 pi i/5) =", B.R1, "   R_tau = exp(-3 pi i/5) =", B.Rt)
print("\n--- weights of the equal-weight string zeta = (1,1,1,1):  c = solve(FR, ones(4)) ---")
c = B.c_bare_full = np.linalg.solve(B.FR, np.ones(4))
for i, ci in enumerate(c):
    print(f"  c_{i+1} = {ci.real:+.6f} {ci.imag:+.6f}i   |c_{i+1}| = {abs(ci):.6f}   arg = {np.angle(ci)/pi:+.4f} pi")
print(f"  doublet weights (|c_1|,|c_2|) = ({abs(c[0]):.4f}, {abs(c[1]):.4f})     note: (0.53, 1.42)")
print(f"  b6_common's own c_bare[:2] = ({abs(B.C1):.4f}, {abs(B.C2COEF):.4f})  (same construction)")
print(f"  frame: FR^dagger FR off-diagonal max (non-orthogonality of the frame) = {np.max(np.abs(B.FR.conj().T @ B.FR - np.eye(4))):.3f}")

print("\n--- kappa list (eigenvalues of the antilinear involution on the four caps) ---")
names = ["(tau,tau) cap 1", "(tau,tau) cap 2", "(tau,1)", "(1,tau)"]
kappa = B.lam
print("  expected: kappa = R1bar, -1 ; R_tau ; -1")
for nme, k, nk in zip(names, kappa, ["R1bar", "-1", "R_tau", "-1"]):
    print(f"  {nme:>16}: kappa = {k.real:+.6f} {k.imag:+.6f}i  (= {nk}),  arg(kappa) = {frac_pi(np.angle(k))[0]}")
print(f"  check kappa_1 == conj(R_1): {abs(kappa[0]-np.conj(B.R1)):.1e};  kappa_3 == R_tau: {abs(kappa[2]-B.Rt):.1e}")

print("\n--- fixed phases: matrix elements lie on the ray e^{-i arg(kappa)/2} R  ---")
note = [Fraction(2, 5), Fraction(1, 2), Fraction(3, 10), Fraction(1, 2)]
rays = []
for nme, k, nt in zip(names, kappa, note):
    ph = -np.angle(k) / 2               # phase of the ray direction, radians
    f, u = frac_pi(ph, mod=pi)          # as a line: mod pi
    f_raw, _ = frac_pi(ph)
    rays.append(ph)
    print(f"  {nme:>16}: -arg(kappa)/2 = {f_raw} ; as a ray (mod pi) = {f}   (expected: {nt} pi)  match mod pi: {abs(u - float(nt)) < 1e-12 or abs(abs(u - float(nt)) - 1) < 1e-12}")
print("  b6_common lock phases s = exp(i arg(lambda)/2) have the opposite sign (s = conj of the ray phase):")
for nme, sv in zip(names, B.s):
    print(f"      {nme:>16}: arg s = {frac_pi(np.angle(sv))[0]}")
d = (rays[0] - rays[1]) % pi
print(f"\n--- doublet rays: ray(cap1) - ray(cap2) = {frac_pi(rays[0]-rays[1], mod=pi)[0]} (mod pi);  note: pi/10.  minimal angle between the two lines = {min(d, pi-d)/pi:.6f} pi = pi/{pi/min(d, pi-d):.4f}")
d2 = (rays[2] - rays[3]) % pi
print(f"    chiral caps: ray(tau,1) - ray(1,tau) = {frac_pi(rays[2]-rays[3], mod=pi)[0]} (mod pi) = pi/{pi/min(d2, pi-d2):.4f}  (= half of arg(kappa ratio) = {frac_pi(np.angle(kappa[2]/kappa[3]))[0]}/2)")
print(f"\n--- kappa_(tau,1)/kappa_(1,tau) = R_tau/(-1) = -R_tau:  {kappa[2]/kappa[3]:.6f};  R1bar^2 = {np.conj(B.R1)**2:.6f};  exp(2 pi i/5)?? = {np.exp(2j*pi/5):.6f}")
print(f"    -R_tau = R1bar^2 : {abs(-B.Rt - np.conj(B.R1)**2):.1e};  and 'e^{{2 pi i/5}} = R1bar^2': {abs(np.exp(2j*pi/5) - np.conj(B.R1)**2):.1e}")
print(f"    R_1 = R_tau^2 : {abs(B.R1 - B.Rt**2):.1e}")
