"""Periodic-sector difference after (S53), W_- minus W_+.
This includes the neutral contribution. For the charged diagonal in (S52)
use code/checks/check_fib_charged_diagonal.py.

All quantities are sparse traces of the bare open string O(l) = string_arc and
the wrapping operator W = build_Wtau. Sector projectors are linear in W
(spec(W) = {phi, -1/phi}):

  P_+ = (W + 1/phi)/sqrt5,   P_- = (phi - W)/sqrt5
  Tr_+ O = (u + t/phi)/sqrt5, Tr_- O = (phi t - u)/sqrt5,  t = Tr O, u = Tr(OW)

so the periodic offset Delta = Tr_-O/D_- - Tr_+O/D_+ is exactly the connected
infinite-T correlator of O with W (the linking origin of the wrapping law).

Results established here (L = 10..20, l = 2..14):
  (1) c(L,l) = Delta * phi^{2(L-l)} is L-independent (4 digits over L=10-20,
      6 digits over L=16-20): reproduces the paper claim.
  (2) Total one-point closed form, exact up to O(phi^{-2(L-l)}):
          <O(l)>_0 = Tr O / D = (-1)^{l-1} phi^{-(2l-3)} / sqrt5
      -- the neutral channel decays with the SAME tension 2 ln phi per link of
      the string body that the periodic offset pays per link of the complement.
  (3) Periodic offset: (-1)^l times the scaled difference tends to 1/phi.
Run from code/:  python eth_diag_clcg.py [Lmax=20]
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")

from fib_syk_lib import Chain, phi
from fib_chain_L22 import build_Wtau
from eth_charged_string import string_arc

SQRT5 = np.sqrt(5.0)
LMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 20
LS = [L for L in range(10, LMAX + 1, 2)]
ELLS = list(range(2, 15))

rows = {}
for L in LS:
    t0 = time.time()
    ch = Chain(L)
    W = build_Wtau(L, ch.states, verbose=False).tocsc()
    TrW = W.diagonal().sum().real
    D = ch.D
    Dp = (TrW + D / phi) / SQRT5
    Dm = D - Dp
    assert abs(Dp - round(Dp)) < 1e-6, ("non-integer sector dim", L, Dp)
    for l in [l for l in ELLS if l < L - 1]:
        O = string_arc(L, ch.states, ch.index, 0, l).tocsr()
        t = O.diagonal().sum().real
        u = (O @ W).diagonal().sum().real
        Trp = (u + t / phi) / SQRT5
        Trm = (phi * t - u) / SQRT5
        Delta = Trm / Dm - Trp / Dp
        rows[(L, l)] = (Delta * phi ** (2 * (L - l)), t / D)
    print(f"L={L} done ({time.time()-t0:.0f}s)", flush=True)

print("\n(1) c(L,l) = Delta * phi^(2(L-l)):  L-independence")
print("  l | " + " ".join(f"L={L:>10d}" for L in LS))
for l in ELLS:
    print(f"{l:>3} | " + " ".join(
        f"{rows[(L,l)][0]:12.7f}" if (L, l) in rows else " " * 12 for L in LS))

Lb = LS[-1]
print(f"\n(2) neutral closed form at L={Lb}:  N * sqrt5 * (-1)^(l-1) * phi^(2l-3)  (should be 1)")
for l in [l for l in ELLS if (Lb, l) in rows]:
    N = rows[(Lb, l)][1]
    print(f"  l={l:2d}:  {N*SQRT5*(-1)**(l-1)*phi**(2*l-3):16.10f}")

print(f"\n(3) periodic asymptote at L={Lb}:  s_l = (-1)^l c_l -> 1/phi = {1/phi:.8f}")
sc = {l: (-1) ** l * rows[(Lb, l)][0] for l in ELLS if (Lb, l) in rows}
for l, v in sc.items():
    print(f"  l={l:2d}:  s_l = {v:12.8f}   (s_l - 1/phi)*phi^(2l) = {(v-1/phi)*phi**(2*l):10.4f}")
l1, l2 = max(sc) - 1, max(sc)
b = (sc[l1] - sc[l2]) / (1 + phi ** -2)
cinf = sc[l1] - b
print(f"\n  two-term fit from l={l1},{l2}:  c_inf = {cinf:.8f}   1/phi = {1/phi:.8f}"
      f"   diff = {cinf-1/phi:.2e}")
print(f"  subleading coefficient a (dev = a*(-1)^l*phi^(-2l)): {abs(b)*phi**(2*l1):.4f}")
