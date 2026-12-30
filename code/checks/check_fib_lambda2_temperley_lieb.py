"""The Fibonacci chain at lambda = 2 as a Temperley-Lieb Hamiltonian.
Letter, section "Non-invertible symmetry: the Fibonacci chain", subsection "The untwisted sector": "The chain is integrable also at lambda = 2, where, with the
Temperley--Lieb generators e_i = phi Pi^(1)_i, phi^2 H(2) = sum_i ({e_i, e_(i+1)} - phi e_i) is the integrable Hamiltonian of eq. (2.18) of Ref. [Ikhlef, Jacobsen, Saleur]."
(That the formula is eq. (2.18) of the reference is argued in the text and not checked here.)
Checked on the periodic chain with L = 8..12 sites: e_i = phi Pi^(1)_i (Chain.e of fib_syk_lib, with Pi^(1)_i the projector on the identity channel of the neighbours (i, i+1)) satisfy
e_i^2 = phi e_i and e_i e_(i+1) e_i = e_i for every i (indices mod L), and the staged Hamiltonian H(lambda) = -sum_i Pi_i + (lambda/2) sum_i {Pi_i, Pi_(i+1)}
(fib_chain_L22.build_H_sparse, built independently of Chain.e) obeys phi^2 H(2) = sum_i ({e_i, e_(i+1)} - phi e_i). Residuals are maximal absolute entries.
Everything is built from the Hamiltonians, no data are read.  Usage (repository root): python code/checks/check_fib_lambda2_temperley_lieb.py     (about 10 s)"""
import sys
import numpy as np
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from fib_syk_lib import Chain  # noqa: E402
from fib_chain_L22 import build_H_sparse, fib_states_int  # noqa: E402
phi = (1 + 5 ** 0.5) / 2
FAIL = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok: FAIL.append(name)
mx = lambda A: abs(A).max()
for L in range(8, 13):
    ch = Chain(L); e = [ch.e(i).tocsr() for i in range(L)]
    assert np.array_equal(ch.states, fib_states_int(L))      # same basis as the Hamiltonian builder
    r1 = max(mx(e[i] @ e[i] - phi * e[i]) for i in range(L))
    r2 = max(mx(e[i] @ e[(i + 1) % L] @ e[i] - e[i]) for i in range(L))
    S = sum(e[i] @ e[(i + 1) % L] + e[(i + 1) % L] @ e[i] - phi * e[i] for i in range(L))
    H2 = build_H_sparse(L, 2.0, ch.states)
    r3 = mx(phi ** 2 * H2 - S)
    print(f"L={L}: dim {ch.D}, e_i^2 = phi e_i: {r1:.1e}, e_i e_(i+1) e_i = e_i: {r2:.1e}, phi^2 H(2) = sum({{e_i,e_(i+1)}} - phi e_i): {r3:.1e} (max |entry| of H {mx(H2):.2f})")
    check(f"L={L}: Temperley-Lieb relations and the identity at machine precision (< 1e-12)", max(r1, r2, r3) < 1e-12)
print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
sys.exit(1 if FAIL else 0)
