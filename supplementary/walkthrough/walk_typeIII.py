"""Walkthrough, part 3: the type-III anomalous Z2^3 chain and its exact doublets.

Follows the End Matter of the Letter (the type-III chain) and the note's section on it. The chain is the
clean one (uniform couplings, translation invariant, code/typeIII/typeIII_clean.py). Every step prints the
quantity it checks. At L = 8 the script runs in about a second; any even L up to 12 works:

    python supplementary/walkthrough/walk_typeIII.py [L]

The saved output for L = 8 is walk_typeIII_output.txt.
"""
import sys
from pathlib import Path

_code = Path(__file__).resolve().parents[2] / "code"
sys.path[:0] = [str(_code), str(_code / "typeIII")]

from collections import Counter                       # noqa: E402

import numpy as np                                    # noqa: E402
from typeIII_clean import (H_terms_full, sparse_terms, ETA_O, ETA_E, ETAC, Z1D)  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def step(title):
    print(f"\n--- {title}")


def comm(A, B):
    return abs(A @ B - B @ A).max()


def acomm(A, B):
    return abs(A @ B + B @ A).max()


# 1. The symmetry: eta_odd and eta_even flip the odd and the even sites, eta_CZ = prod_j CZ_{j,j+1} is the
#    product of controlled-Z gates. The three generators commute on the periodic chain, but the symmetry has
#    a type-III anomaly, which shows up in the twisted sectors.
step(f"periodic chain, L = {L}")
eo, ee, ec, z1 = (sparse_terms(L, f(L)) for f in (ETA_O, ETA_E, ETAC, Z1D))
H0 = sparse_terms(L, H_terms_full(L, twist=False))
print(f"max |[H, eta_odd]| = {comm(H0, eo):.1e},  |[H, eta_even]| = {comm(H0, ee):.1e},  |[H, eta_CZ]| = {comm(H0, ec):.1e}")
print(f"generators commute: |[eta_odd, eta_CZ]| = {comm(eo, ec):.1e}")

# 2. The eta_even-twisted chain: an eta_even defect on the link (L, 1). Its symmetry operators are eta_odd,
#    eta_even and the dressed tilde-eta_CZ = eta_CZ Z_1. Because of the anomaly, eta_odd and tilde-eta_CZ
#    anticommute, so no basis diagonalizes both and every level is an exact doublet. The two states of a
#    doublet are the two components of one anyon. In the basis that diagonalizes eta_odd, the other charge
#    tilde-eta_CZ maps one eta_odd sector onto the other (End Matter of the Letter).
step("eta_even-twisted chain")
Ht = sparse_terms(L, H_terms_full(L, twist="e"))
ect = ec @ z1
print(f"max |[H_tw, eta_odd]| = {comm(Ht, eo):.1e},  |[H_tw, eta_even]| = {comm(Ht, ee):.1e},  |[H_tw, eta_CZ Z_1]| = {comm(Ht, ect):.1e}")
print(f"anticommutator |{{eta_odd, eta_CZ Z_1}}| = {acomm(eo, ect):.1e}")
#    The chain is also invariant under translations and a reflection, so the momenta k and -k are degenerate
#    as well, and we count the levels by their multiplicity. In the twisted chain every multiplicity is even.
#    In the periodic chain, where the three generators commute, levels of odd multiplicity occur.
def multiplicities(E, tol=1e-9):
    return Counter(int(m) for m in np.diff(np.flatnonzero(np.r_[True, np.diff(E) > tol, True])))


E = np.linalg.eigvalsh(Ht.toarray())
pairs = E.reshape(-1, 2)
print(f"{len(E)} levels: max splitting within the doublets {np.abs(pairs[:, 1] - pairs[:, 0]).max():.1e}")
mt = multiplicities(E)
print(f"twisted chain: {sum(mt.values())} distinct levels, {sum(n for m, n in mt.items() if m % 2)} of odd multiplicity "
      f"(multiplicities {dict(sorted(mt.items()))})")
E0 = np.linalg.eigvalsh(H0.toarray())
m0 = multiplicities(E0)
print(f"periodic chain: {sum(m0.values())} distinct levels, {sum(n for m, n in m0.items() if m % 2)} of odd multiplicity")
