"""Clebsch--Gordan coefficients of the Fibonacci chain from the F and R symbols of Fib.

Technical note, section "Further checks of the categorical ETH ansatz", paragraph "The diagrams": the closed diagram of
the Letter's section "The categorical Wigner--Eckart theorem" reduces, for a multiplicity-free category, to a sum over
two intermediate labels w, u of products of F-symbols and one R-symbol (the half-braiding), times the isotopy factor
(d_nu d_mu / d_lambda)^(1/4). The script evaluates this sum for four channels of the charge nu = (tau,tau), with the
junction and the components as unitary vertices, and compares with the values of the note:
  W_+ -> W_-   C = 1
  W_2 -> W_3   C = e^(4 pi i/5)/sqrt(phi), from the sum phi^(-2) e^(-4 pi i/5) + phi^(-1) e^(3 pi i/5) = e^(4 pi i/5)/phi
  W_- -> W_-   |C| = 1
  W_- -> W_+   |C| = 1
Conventions: [F^{abc}_d]_{ef} changes basis from the splitting tree ((ab)_e c)_d to (a (bc)_f)_d, R^{tau tau}_1 =
e^(-4 pi i/5), R^{tau tau}_tau = e^(3 pi i/5). The opposite orientation of the crossing conjugates the phase.
No data are read. Usage (repository root): python code/checks/check_cg_from_FR_fib.py     (about 1 s)"""
import itertools
import numpy as np

PHI = (1 + 5**0.5) / 2
LINES = ("1", "t")                      # the trivial line and tau
DIM = {"1": 1.0, "t": PHI}
F_TTT_T = np.array([[1 / PHI, PHI**-0.5], [PHI**-0.5, -1 / PHI]])   # [F^{tau tau tau}_tau], rows e, columns f
R_TT = {"1": np.exp(-4j * np.pi / 5), "t": np.exp(3j * np.pi / 5)}


def fuses(a, b, c):
    """c occurs in a x b."""
    if a == "1":
        return b == c
    if b == "1":
        return a == c
    return True                          # tau x tau = 1 + tau


def F(a, b, c, d, e, f):
    if not (fuses(a, b, e) and fuses(e, c, d) and fuses(b, c, f) and fuses(a, f, d)):
        return 0.0
    if (a, b, c, d) == ("t", "t", "t", "t"):
        return F_TTT_T[LINES.index(e), LINES.index(f)]
    return 1.0


def R(a, b, c):
    return R_TT[c] if (a, b) == ("t", "t") else 1.0


def cg(a1, b1, a2, b2, a3, b3, x, y, z):
    """Isotopy-normalized CG coefficient of (a1,b1) x (a2,b2) -> (a3,b3), charge line x, state line y, total twist z."""
    s = 0
    for w, u in itertools.product(LINES, LINES):
        s += (F(a1, b1, y, z, x, w) * np.conj(F(b1, a2, b2, w, u, y)) * R(b1, a2, u)
              * F(a2, b1, b2, w, u, b3) * np.conj(F(a1, a2, b3, z, a3, w)))
    pref = (DIM[a1] * DIM[b1] * DIM[a2] * DIM[b2] / (DIM[a3] * DIM[b3])) ** 0.25
    return pref * s, s


# channel: (a1, b1, a2, b2, a3, b3, x, y, z), target value or None, target modulus
CHANNELS = [
    ("W_+ -> W_-", ("t", "t", "1", "1", "t", "t", "1", "1", "1"), 1.0, 1.0),
    ("W_2 -> W_3", ("t", "t", "t", "1", "1", "t", "1", "t", "t"), np.exp(4j * np.pi / 5) / PHI**0.5, PHI**-0.5),
    ("W_- -> W_-", ("t", "t", "t", "t", "t", "t", "1", "1", "1"), None, 1.0),
    ("W_- -> W_+", ("t", "t", "t", "t", "1", "1", "1", "1", "1"), None, 1.0),
]

worst = 0.0
for name, labels, value, modulus in CHANNELS:
    c, s = cg(*labels)
    dev = abs(abs(c) - modulus) if value is None else abs(c - value)
    worst = max(worst, dev)
    target = "|C| = %.12f" % modulus if value is None else "C = %.12f%+.12fi" % (value.real, value.imag)
    print("%s  C = %.12f%+.12fi  |C| = %.12f  arg/pi = %+.6f   paper: %s   deviation %.1e"
          % (name, c.real, c.imag, abs(c), np.angle(c) / np.pi, target, dev))
    if name == "W_2 -> W_3":
        closed = PHI**-2 * np.exp(-4j * np.pi / 5) + PHI**-1 * np.exp(3j * np.pi / 5)
        print("   sum before the isotopy factor %.12f%+.12fi, phi^-2 e^(-4 pi i/5) + phi^-1 e^(3 pi i/5) = %.12f%+.12fi,"
              " e^(4 pi i/5)/phi = %.12f%+.12fi" % (s.real, s.imag, closed.real, closed.imag,
                                                   (np.exp(4j * np.pi / 5) / PHI).real, (np.exp(4j * np.pi / 5) / PHI).imag))
print("largest deviation from the values of the note: %.1e" % worst)
print("RESULT:", "PASS" if worst < 1e-12 else "FAIL")

# Letter (S47) uses the conjugate crossing and a normalized junction.
# The four examples above have a trivial charge line x, so the additional
# junction factor is one. Also test the five rows of Table S3 including x=t.
from pathlib import Path
import re
sectors = {"+": ("1","1","1"), "-": ("t","t","1"), "1": ("t","t","t"),
           "2": ("t","1","t"), "3": ("1","t","t")}

def letter_coefficient(charge, source, target):
    a,b,x = sectors[charge]
    c,d,y = sectors[source]
    e,f,z = sectors[target]
    coeff,_ = cg(a,b,c,d,e,f,x,y,z)
    return np.conj(coeff) * (DIM[z]/(DIM[x]*DIM[y]))**0.25

letter = (Path(__file__).resolve().parents[2]/"paper"/"categorical_eth_prl.tex").read_text()
tab = letter.split(r"\label{tab:CGFib}")[0].rsplit(r"\begin{tabular}",1)[1]
rows = [l for l in tab.splitlines() if l.startswith("$(")]
assert len(rows)==5
expected = {}
values = [1., PHI**-0.5, PHI**-1, PHI**-2, np.sqrt(5)*PHI**-2.5]
for charge,row in zip(sectors,rows):
    for cell,value in zip(row.split("&")[2:],values):
        for u,v in re.findall(r"W_(.)W_(.)",cell):
            if u==v=="a":
                for w in sectors: expected[charge,w,w]=value
            else:
                expected[charge,u,v]=expected[charge,v,u]=value
assert len(expected)==50
err = max(abs(abs(letter_coefficient(*idx))**2 - expected.get(idx,0.))
          for idx in itertools.product(sectors,repeat=3))
forward = letter_coefficient("-","+","-")
reverse = letter_coefficient("-","-","+")
print("Letter (S47), W+ to W-: C = %.12f; W- to W+: arg(C)/pi = %+.6f" %
      (forward.real,np.angle(reverse)/np.pi))
print("Table S3: 125 entries including 75 zeros, maximum absolute error %.2g" % err)
assert max(worst,err,abs(forward-1),abs(reverse-np.exp(-4j*np.pi/5))) < 1e-12
