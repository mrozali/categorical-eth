"""Walkthrough, part 2: the S3 qutrit chain, its twisted Hilbert spaces and the eight symmetry blocks.

Follows the Supplemental Material of the Letter (the S3 chain: the model and its symmetry sectors) and the
note's section on the S3 chain. The chain is the three-state Potts chain with a next-nearest-neighbour
coupling, all couplings equal to one, translation invariant (code/s3/s3clean.py). Every step prints the
quantity it checks. At L = 6 the script runs in about a second, and L = 4 to 7 work:

    python supplementary/walkthrough/walk_s3.py [L]

The saved output for L = 6 is walk_s3_output.txt.
"""
import sys
from pathlib import Path

_code = Path(__file__).resolve().parents[2] / "code"
sys.path[:0] = [str(_code), str(_code / "s3")]

import numpy as np                                                   # noqa: E402
from s3chain import Space, sector_basis, block_hamiltonian, ELEMS    # noqa: E402
from s3clean import Ctx                                              # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
XI = np.exp(2j * np.pi / 3)
NAMES = {'e1': '(e,1)', 'esgn': '(e,sgn)', 'e2': '(e,2)', 't+': '(t,+)', 't-': '(t,-)',
         'c1': '(c,1)', 'cw': '(c,xi)', 'cw2': '(c,xi^2)'}
TWIST = {'e1': 'e', 'esgn': 'e', 'e2': 'e', 't+': 'T', 't-': 'T', 'c1': 'C', 'cw': 'C', 'cw2': 'C'}


def step(title):
    print(f"\n--- {title}")


# 1. The chain: L qutrits with colors {0,1,2}; S3 permutes the colors, U(g)|s_1..s_L> = |g(s_1)..g(s_L)>.
#    A twist x in S3 is a defect on the seam bond, which compares s_L with x(s_1) instead of s_1. Twists in
#    one conjugacy class give unitarily equivalent chains, so three twisted Hilbert spaces suffice:
#    x = e (periodic), x = T (a transposition), x = C (a three-cycle). The couplings are uniform, so the
#    chain is translation invariant (the twisted translation T_x, see step 2) and has no disorder seed.
step(f"twisted Hamiltonians H_x, L = {L}")
S = Space(L)
ctx = {x: Ctx(L, x, S) for x in ('e', 'T', 'C')}
H = {x: ctx[x].H for x in ('e', 'T', 'C')}
for x in ('e', 'T', 'C'):
    print(f"H_{x}: dimension {S.N}, real symmetric: ||H - H^T|| = {abs(H[x] - H[x].T).max():.1e}")


# 2. Only the centralizer of the twist survives as a symmetry of H_x: U(g) H_x U(g)^dag = H_{g x g^-1}.
#    In addition the twisted translation T_x (one site, with the twist applied across the seam) commutes with
#    H_x because the couplings are uniform. Its eigenvalue e^{ik} labels the momentum blocks of the clean chain.
def comm(A, g):
    U = S.U(ELEMS[g])
    return abs(A @ U - U @ A).max()


step("symmetries of each twisted chain (centralizer of the twist)")
for x, gs in (('e', ('T', 'C')), ('T', ('T', 'C')), ('C', ('C', 'T'))):
    print(f"H_{x}: " + ",  ".join(f"max |[H_{x}, U({g})]| = {comm(H[x], g):.2e}" for g in gs))
#    Its L-th power is the twist itself, T_x^L = U(x). In a sector where U(x) acts as a phase, that phase
#    shifts the allowed momenta: the topological spin of the anyon is the fractional part of its momentum.
for x in ('e', 'T', 'C'):
    Tx = ctx[x].pmat(ctx[x].tm)
    TxL = Tx ** L
    print(f"H_{x}: max |[H_{x}, T_{x}]| = {abs(H[x] @ Tx - Tx @ H[x]).max():.2e},  "
          f"max |T_{x}^L - U({x})| = {abs(TxL - S.U(ELEMS[x])).max():.2e}  (twisted translation)")

# 3. A sector is fixed by a subgroup K of the centralizer, a one-dimensional character chi of K and the
#    twist. Its block is the image of P_{K,chi} = (1/|K|) sum_{g in K} conj(chi(g)) U(g), of dimension
#    Tr P = (1/|K|) sum conj(chi(g)) Tr U(g), and Tr U(g) counts the configurations g fixes: 3^L for e,
#    one (all sites of the fixed color) for a transposition, none for a three-cycle.
step("traces of U(g) and the block dimensions")
trU = {g: int(S.U(ELEMS[g]).diagonal().sum()) for g in ('e', 'T', 'C')}
print(f"Tr U(e) = {trU['e']} = 3^L,  Tr U(T) = {trU['T']},  Tr U(C) = {trU['C']}")
formula = {'e1': (3**L + 3) // 6, 'esgn': (3**L - 3) // 6, 'e2': 3**(L - 1), 't+': (3**L + 1) // 2,
           't-': (3**L - 1) // 2, 'c1': 3**(L - 1), 'cw': 3**(L - 1), 'cw2': 3**(L - 1)}
B = {s: sector_basis(S, s) for s in NAMES}
for s in NAMES:
    print(f"{NAMES[s]:9s} in H_{TWIST[s]}: dimension {B[s].shape[1]:4d}   formula {formula[s]:4d}")
print("(e,2) is the two-dimensional irrep of S3: the block above is one copy, the other is degenerate with it")

# 4. The blocks exhaust each twisted Hilbert space: the union of the block spectra, with (e,2) counted twice,
#    is the spectrum of H_x.
step("the blocks exhaust each twisted Hilbert space")
for x, ss in (('e', ['e1', 'esgn', 'e2', 'e2']), ('T', ['t+', 't-']), ('C', ['c1', 'cw', 'cw2'])):
    ev = np.sort(np.concatenate([np.linalg.eigvalsh(block_hamiltonian(H[x], B[s]).toarray()) for s in ss]))
    print(f"H_{x}: max |union of block spectra - spectrum| = {np.abs(ev - np.linalg.eigvalsh(H[x].toarray())).max():.1e}")

# 5. Random-matrix class. H is real, but the blocks (c,xi) and (c,xi^2) of the three-cycle-twisted chain are
#    complex and conjugate to each other: complex conjugation maps one onto the other, and their spectra
#    coincide exactly. In this translation-invariant chain the reflection of the sites, followed by U(T),
#    is a unitary symmetry of H_C that also maps (c,xi) onto (c,xi^2). Composed with complex conjugation it
#    is an antiunitary symmetry that acts within (c,xi) and squares to one, so (c,xi) is in the GOE class
#    like every other sector (note, the paragraph on antiunitary symmetries). Without the reflection, for
#    instance with disordered couplings, (c,xi) would be in the GUE class.
step("the complex blocks (c,xi) and (c,xi^2)")
Hw = block_hamiltonian(H['C'], B['cw']).toarray()
Hw2 = block_hamiltonian(H['C'], B['cw2']).toarray()
print(f"max |Im H(c,xi)| = {np.abs(Hw.imag).max():.3f}   max |Im H(c,1)| = {np.abs(block_hamiltonian(H['C'], B['c1']).toarray().imag).max():.1e}")
print(f"max |spectrum(c,xi) - spectrum(c,xi^2)| = {np.abs(np.linalg.eigvalsh(Hw) - np.linalg.eigvalsh(Hw2)).max():.1e}")
print(f"three-cycle acts on (c,xi) as xi: max |U(C) B - xi B| = "
      f"{np.abs(S.U(ELEMS['C']) @ B['cw'].toarray() - XI * B['cw'].toarray()).max():.1e}")
M = ctx['C'].parity_unitaries()['T']                      # U(T) composed with the reflection of the sites
Bw, Bw2 = B['cw'].toarray(), B['cw2'].toarray()
MB = M @ Bw
print(f"U(T)R: max |[H_C, U(T)R]| = {abs(H['C'] @ M - M @ H['C']).max():.1e},  max |(U(T)R)^2 - 1| = "
      f"{abs(M @ M - np.eye(S.N)).max():.1e}")
print(f"U(T)R maps (c,xi) into (c,xi^2): leakage {np.abs(MB - Bw2 @ (Bw2.conj().T @ MB)).max():.1e}")
A = np.conj(MB)                                           # the antiunitary Theta U(T) R applied to the basis of (c,xi)
print(f"Theta U(T)R acts within (c,xi): leakage {np.abs(A - Bw @ (Bw.conj().T @ A)).max():.1e}")
