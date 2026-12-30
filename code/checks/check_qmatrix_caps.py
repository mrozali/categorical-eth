"""Q matrix of the Letter (eq. Cmatrix): charpoly, Q^5 = 1, and the four caps as eigenvectors. Double precision."""
import numpy as np
phi = (1 + 5**.5)/2; F11, F1t = 1/phi, phi**-.5
R1, Rt = np.exp(4j*np.pi/5), np.exp(-3j*np.pi/5)
Q = np.array([[0, 0, 0, phi**.5*R1],
              [F11/Rt, 0, 1, 0],
              [F11**2*R1**2, F11, F11**2, 0],
              [F11*F1t/R1, F11*F1t/Rt, F11*F1t*R1**2, 0]])
cp = np.poly(Q); target = np.polymul(np.polymul([1, -1], [1, -1]), [1, phi, 1])
print("charpoly coefficients:", np.round(cp, 12)); print("target (z-1)^2(z^2+phi z+1):", np.round(target, 12))
print("max |charpoly - target| =", f"{np.abs(cp - target).max():.1e}")
print("max |Q^5 - 1| =", f"{np.abs(np.linalg.matrix_power(Q, 5) - np.eye(4)).max():.1e}")
caps = {"(tau,1)":     [F1t, F1t, -F1t, 1],
        "(1,tau)":     [F1t*R1**2, F1t*R1, -F1t*R1, 1],
        "(tau,tau)_1": [F1t*R1, F1t*Rt, phi**-1.5*Rt, 1],
        "(tau,tau)_2": [phi**-2*np.conj(R1**2), phi**-2, 1, phi**-1.5*R1**2]}
for name, v in caps.items():
    v = np.array(v); w = Q @ v; lam = (np.vdot(v, w)/np.vdot(v, v))
    print(f"cap {name:12s}: eigenvalue {lam.real:+.12f}{lam.imag:+.12f}i  |Qv - lam v| = {np.abs(w - lam*v).max():.1e}")
print("topological spins: 1,", np.round(np.exp(4j*np.pi/5), 12), np.round(np.exp(-4j*np.pi/5), 12))

print("\n-- conventions: which operator has the printed caps as eigenvectors?")
ops = {"Q": Q, "Q^T": Q.T, "Q^dag": Q.conj().T, "conj(Q)": Q.conj(), "Q^-1": np.linalg.inv(Q), "Q^-T": np.linalg.inv(Q).T}
for name, v in caps.items():
    v = np.array(v); out = []
    for on, M in ops.items():
        w = M @ v; lam = np.vdot(v, w)/np.vdot(v, v); out.append(f"{on}:{np.abs(w - lam*v).max():.0e}")
    print(f"{name:12s} " + "  ".join(out))
ev, V = np.linalg.eig(Q)
print("\nright eigenvectors of Q (normalized so last component = 1 where possible):")
for i in np.argsort(np.angle(ev)):
    vec = V[:, i]/V[3, i] if abs(V[3, i]) > 1e-9 else V[:, i]
    print(f"  lam={ev[i]:.6f}  v={np.round(vec, 6)}")
