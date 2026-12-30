# Walkthrough: the lattice structures of the paper at small size

Three short scripts build, at system sizes small enough for full diagonalization, the structures the paper rests on, and print the identities that hold between them. They are meant for a reader who wants to see the tube algebra, twisted Hilbert spaces and anyon sectors as concrete matrices before reading the analysis code. Each script runs in about a second and prints one block per step. The S₃ and type-III chains of the walkthrough are the chains of the paper, with uniform couplings and translation invariance, built with `code/s3/s3clean.py` and `code/typeIII/typeIII_clean.py`. The saved outputs next to the scripts are what they print at the default size.

Run them from the repository root with the interpreter of [`environment/README.md`](../../environment/README.md):

```
python supplementary/walkthrough/walk_fibonacci.py      # L = 8, any L from 6 to 10
python supplementary/walkthrough/walk_s3.py             # L = 6, any L from 4 to 7
python supplementary/walkthrough/walk_typeIII.py        # L = 8, any even L up to 12
```

The comments in each script explain every step and name the equation or paragraph of the paper it illustrates. The walkthrough makes no new claims. Every number it prints is an exact identity or a dimension count that the paper states.

## 1. The Fibonacci chain (`walk_fibonacci.py`)

The paper's example of a non-invertible symmetry. Sections "Non-invertible symmetry: the Fibonacci chain" of the Letter and of the note.

1. **The periodic chain.** States are labelings of the L links by {1, τ} allowed by the Fibonacci fusion rule, and the Hamiltonian is a sum of local projectors.
2. **The topological symmetry.** The τ line wrapped around the circle, W_τ, obeys W² = W + 1. Its two eigenvalues split the periodic chain into the sectors W₊ and W₋.
3. **The twisted chain.** A τ defect sits on one link. The twisted translation moves the anyons by one site and returns the defect to its slot with one braid. Its L-th power is a pure tube element with eigenvalues 1 and e^{±4πi/5}, whose eigenspaces are the three monodromy sectors W₁, W₂, W₃. The script builds their projectors as polynomials in T^L and checks the dimensions F_{L+1}, F_L, F_L.
4. **Isospectrality.** W₋ in the periodic chain and W₁ in the twisted chain are the two components of the anyon (τ,τ). Their spectra coincide for every coupling λ, although the two Hamiltonians act on spaces of different dimension.
5. **The intertwiner.** E₂₁ is built in closed form, with no fitted parameter. It is the orbit average of a seam insertion of the defect attached to the wrapped τ line, with a dressing in closed form. It is a partial isometry from W₋ onto W₁ that commutes with translations, intertwines the Hamiltonians and carries every neutral observable to its twisted counterpart. This lattice construction of the twisted sectors and of the intertwiner is a new result of the paper. The general construction and the check over L = 6 to 12 are [`code/fibonacci/eth_lasso_exact.py`](../../code/fibonacci/eth_lasso_exact.py) and [`code/checks/check_intertwiner_exact.py`](../../code/checks/check_intertwiner_exact.py).
6. **The monodromy matrix.** A charged operator ends in one of four junction types. Translating it around the circle, starting from the sector W_+, acts on the junction amplitudes by a 4 × 4 matrix Q of F- and R-symbols, with Q⁵ = 1. Its left eigenvectors are the endpoint caps that give an operator a definite anyon charge, and the eigenvalues are the topological spins.

## 2. The S₃ chain (`walk_s3.py`)

A group symmetry without anomaly, where the categorical ETH extends the non-abelian ETH to twisted sectors. Sections "Group symmetry: an S₃ chain" of the Supplemental Material and of the note. The saved output is for L = 6.

1. **Twisted Hilbert spaces.** A twist x is a defect on the seam, acting on every term of the Hamiltonian that crosses it. Twists in one conjugacy class give equivalent chains, so three twisted chains suffice: periodic, a transposition and a three-cycle.
2. **Surviving symmetry.** Only the centralizer of the twist commutes with the twisted Hamiltonian. The twisted translation T_x commutes with it as well, and its L-th power is the twist itself, T_x^L = U(x). The topological spin of an anyon therefore appears as the fractional part of its momentum. The eigenvalue of T_x labels the momentum blocks of the production runs.
3. **The eight blocks.** A sector is fixed by a subgroup K of the centralizer, a character χ of K and the twist. Its block is the image of the projector P_{K,χ}, and its dimension follows from traces of U(g), which count fixed configurations: 3^L, one, or none.
4. **Completeness.** The blocks exhaust each twisted Hilbert space.
5. **Random-matrix class.** The Hamiltonian is real, but the blocks (c,ξ) and (c,ξ²) are complex and are complex conjugates of each other, with identical spectra. The reflection of the sites followed by U(T) is a unitary symmetry of the three-cycle-twisted chain that also exchanges the two blocks. Composed with complex conjugation it is an antiunitary symmetry that acts within (c,ξ) and squares to one, so (c,ξ) is in the GOE class, like every other sector. Without the reflection the block would be in the GUE class.

## 3. The type-III chain (`walk_typeIII.py`)

An anomalous abelian symmetry, the End Matter of the Letter. Section "Anomalous symmetry: the Z₂³ type-III chain" of the note.

1. On the periodic chain the three generators commute.
2. In the chain twisted by η_even the charges η_odd and η̃_CZ = η_CZ Z₁ anticommute, a consequence of the anomaly. No basis diagonalizes both, and every level is an exact doublet. The two states of a doublet are the two components of one anyon. In the basis that diagonalizes η_odd, the charge η̃_CZ maps one sector onto the other. The chain is also invariant under translations and a reflection, so the momenta k and −k are degenerate as well, and the script counts the multiplicity of every distinct level. In the twisted chain every multiplicity is even (2 or 4), while the periodic chain has levels of odd multiplicity.

## Where to go next

- **The analysis code.** The model code is in [`code/fibonacci/`](../../code/fibonacci/), [`code/s3/`](../../code/s3/) and [`code/typeIII/`](../../code/typeIII/), and the spectral form factors are in [`code/sff/`](../../code/sff/).
- **The checks.** [`code/checks/README.md`](../../code/checks/README.md) maps every numerical claim that is not a figure to the script that checks it.
- **Figures and tables.** [`code/figure-reproduction/README.md`](../../code/figure-reproduction/README.md) maps every figure and table to the script that makes it.
- **The derivations.** They are in the note, [`supplementary/note/`](../note/).
