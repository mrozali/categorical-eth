"""Closed form of the sector-Gram ratios from the C-eigenvector caps.

G^(s)_seam(L) = sum_nu |c^(s)_nu|^2 Gamma[nu],  c^(s) = P_s^C @ ones,
Gamma[nu] closed form (Fibonacci counting transfer, eth_cmatrix_verify.G_transfer):

  TYPES = [(0,1,1),(1,1,0),(1,1,1),(1,0,1)] ; (xl,y,x0)=TYPES[nu]
  ADJ^(L-1) = [[F_{L-2},F_{L-1}],[F_{L-1},F_L]]
  Gamma[0]=Gamma[1] = F_{L-1}/phi / sqrt5
  Gamma[2]=Gamma[3] = ((-1/phi)^L + F_L/phi) / sqrt5

R_kin := G^(2)/G^(3) is measured L-independent = 1.5164 (the paper's R_kin,
sector2/sector3 chirality ratio).  This script:
  * verifies L-independence of R_kin exactly (mpmath, many L, 40 digits),
  * gives its closed form + PSLQ recognition in Q(phi),
  * tabulates all sector-Gram ratios and their L->inf limits,
  * quantifies the momentum-average dressing G^(s)_seam vs stage0 F2_s.

Run: python tw_route2_Rkin.py
"""
import sys, os
import numpy as np
import mpmath as mp


mp.mp.dps = 50
PHI = (1 + mp.sqrt(5)) / 2
OM = mp.expjpi(mp.mpf(1) / 5)                       # e^{i pi/5}
R1, RT = OM ** 4, OM ** -3
F11, F1T, FTT = 1 / PHI, PHI ** mp.mpf('-0.5'), -1 / PHI
SQ5 = PHI + 1 / PHI


def C_AN_mp():
    C = mp.zeros(4, 4)
    C[0, 3] = PHI ** mp.mpf('0.5') * R1
    C[1, 0] = F11 / RT
    C[1, 2] = 1
    C[2, 0] = F11 ** 2 * R1 ** 2
    C[2, 1] = F11
    C[2, 2] = F11 ** 2
    C[3, 0] = F11 * F1T / R1
    C[3, 1] = F11 * F1T / RT
    C[3, 2] = F11 * F1T * R1 ** 2
    return C


def eig_projectors():
    """Right/left eigvectors of C by eigenvalue-phase s; c^(s)=P_s@ones."""
    C = C_AN_mp()
    E, R = mp.eig(C)
    Rinv = R ** -1
    sof = lambda z: int(mp.nint(mp.arg(z) / (2 * mp.pi / 5))) % 5
    cs = {}
    Rvec = {}
    for s in (0, 2, 3):
        P = mp.zeros(4, 4)
        for j in range(4):
            if sof(E[j]) == s:
                P += mp.matrix([R[i, j] for i in range(4)]) * \
                     mp.matrix([[Rinv[j, i] for i in range(4)]])
        cs[s] = P * mp.ones(4, 1)
        Rvec[s] = P
    return cs


def fib_mp(n):
    return (PHI ** n - (-1 / PHI) ** n) / SQ5


def Gamma(L):
    g01 = fib_mp(L - 1) / PHI / SQ5
    g23 = ((-1 / PHI) ** L + fib_mp(L) / PHI) / SQ5
    return [g01, g01, g23, g23]


def Gsec(L, cs):
    G = Gamma(L)
    return {s: sum(abs(cs[s][nu]) ** 2 * G[nu] for nu in range(4))
            for s in (0, 2, 3)}


def main():
    cs = eig_projectors()
    print("=== c^(s) coefficients (P_s^C @ ones), high precision ===")
    for s in (0, 2, 3):
        a = sum(abs(cs[s][nu]) ** 2 for nu in (0, 1))   # |c0|^2+|c1|^2
        b = sum(abs(cs[s][nu]) ** 2 for nu in (2, 3))
        print(f"  s={s}: a=|c0|^2+|c1|^2={mp.nstr(a,12)}, "
              f"b=|c2|^2+|c3|^2={mp.nstr(b,12)},  b/a={mp.nstr(b/a,12)}")

    print("\n=== sector Grams and R_kin over L (40-digit) ===")
    print(f"{'L':>3} {'G0':>16} {'G2':>16} {'G3':>16} "
          f"{'Rkin=G2/G3':>18} {'G0/G2':>12}")
    Rk = {}
    for L in (8, 10, 12, 16, 20, 30, 50, 100, 200):
        G = Gsec(L, cs)
        Rk[L] = G[2] / G[3]
        print(f"{L:>3} {mp.nstr(G[0],10):>16} {mp.nstr(G[2],10):>16} "
              f"{mp.nstr(G[3],10):>16} {mp.nstr(Rk[L],16):>18} "
              f"{mp.nstr(G[0]/G[2],10):>12}")

    print("\n=== L-independence of R_kin ===")
    dev = max(abs(Rk[L] - Rk[8]) for L in Rk)
    print(f"  max|R_kin(L) - R_kin(8)| over L in {list(Rk)} = {mp.nstr(dev,6)}")
    Rkin = Rk[200]
    print(f"  R_kin = {mp.nstr(Rkin, 40)}")

    print("\n=== closed-form / PSLQ recognition of R_kin in Q(phi) ===")
    # basis {1, phi} ; then {1, phi, sqrt(phi), ...}
    for basis, lab in (([mp.mpf(1), PHI], "{1,phi}"),
                       ([mp.mpf(1), PHI, mp.sqrt(PHI), PHI * mp.sqrt(PHI)],
                        "{1,phi,sqrtphi,phi^3/2}"),
                       ([mp.mpf(1), PHI, PHI ** 2, PHI ** 3], "{1,phi,phi2,phi3}")):
        v = [Rkin] + basis
        rel = mp.pslq(v, maxcoeff=10 ** 6, maxsteps=10 ** 5)
        print(f"  PSLQ [Rkin]+{lab}: {rel}")
    # direct guesses
    for lab, val in (("(1+phi)/phi^(1/2)... no", None),
                     ("sqrt5/phi^(1/2)", mp.sqrt(5) / mp.sqrt(PHI)),
                     ("phi/ (something)", None),
                     ("(phi^2+1)/(phi+... )", None),
                     ("2/phi^(1/2)*...", None)):
        if val is not None:
            print(f"  guess {lab} = {mp.nstr(val,12)} "
                  f"(diff {mp.nstr(Rkin-val,6)})")

    print("\n=== analytic R_kin: b/a ratios and limit ===")
    a2 = sum(abs(cs[2][nu]) ** 2 for nu in (0, 1))
    b2 = sum(abs(cs[2][nu]) ** 2 for nu in (2, 3))
    a3 = sum(abs(cs[3][nu]) ** 2 for nu in (0, 1))
    b3 = sum(abs(cs[3][nu]) ** 2 for nu in (2, 3))
    print(f"  a2={mp.nstr(a2,12)} b2={mp.nstr(b2,12)}")
    print(f"  a3={mp.nstr(a3,12)} b3={mp.nstr(b3,12)}")
    print(f"  a2/a3 = {mp.nstr(a2/a3,16)}")
    print(f"  b2/b3 = {mp.nstr(b2/b3,16)}")
    print(f"  => L-independent iff a2/a3==b2/b3: diff="
          f"{mp.nstr(a2/a3 - b2/b3,6)}")
    print(f"  R_kin(exact, any L) = a2/a3 = {mp.nstr(a2/a3, 40)}")
    # recognize a2/a3
    for basis, lab in (([mp.mpf(1), PHI], "{1,phi}"),
                       ([mp.mpf(1), PHI, PHI ** 2, PHI ** 3], "{1..phi3}")):
        rel = mp.pslq([a2 / a3] + basis, maxcoeff=10 ** 5, maxsteps=10 ** 5)
        print(f"  PSLQ [a2/a3]+{lab}: {rel}")


if __name__ == "__main__":
    main()
