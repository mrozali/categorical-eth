# Magnitude ratios in the Fibonacci chain

In the channel W₋ → W₁ a single cap gives matrix elements with a common phase in each pair of momentum blocks. The two caps have different phases. To measure the effect of combining them, we compare the magnitude ratio Γ = ⟨|O|²⟩ / ⟨|O|⟩² of their linear combination with the two individual ratios. All three measurements use the same states and bins.

The [Letter](../../../paper/categorical_eth_prl.pdf) discusses this example in S5.3.1. Equation (42) of the [technical note](../../../supplementary/note/categorical_eth_note.pdf) gives the direct measurements.

| L | Entries | Two caps | Cap 1 | Cap 2 |
|---:|---:|---:|---:|---:|
| 16 | 26,466 | 1.5015 | 1.5958 | 1.5967 |
| 18 | 213,890 | 1.5027 | 1.6006 | 1.5990 |
| 20 | 1,339,886 | 1.4898 | 1.5961 | 1.5884 |

## Reproduce the calculation

From the repository root, after installing the [dependencies](../../../environment/README.md), run

```sh
python code/checks/check_fib_gamma_doublet.py 16
python code/checks/check_doublet_q.py 14 16 18 20
python code/fibonacci/eth_gamma_doublet.py 14 16 18 20 --out results
```

The first command measures the three ratios at one size. The second includes both momentum choices and the full set of sizes. The third writes the CSVs in this directory to a new output directory. Each command regenerates the Hamiltonian and uses temporary storage for the projected blocks. The calculation needs no downloaded data.

[The block construction](../../fibonacci/eth_doublet_blocks.py) uses λ = 1.25. We project onto W₁ with the twisted translation, check the rank and the spectrum against the independently constructed W₋ sector, and keep the middle half of each spectrum. The seed 20261230 + L chooses a basis for a complete projected subspace. The two translation routines use opposite orientations. In the files, k is the target momentum index and `p_over_2pi` is the transfer in units of 2π. The default sample pairs opposite momenta. Conjugating the periodic source gives the matched sample with p = 0.

[The estimator](../../fibonacci/eth_gamma_doublet.py) uses the cap vectors as columns of F in the junction order of (S43). We solve F c = (1,1,1,1)ᵀ and retain the first two coefficients. We omit k = 0, π and pairs with |ω| ≤ 10⁻⁸. In each pair of blocks we use five intervals in the rank of the final energy and seven quantile intervals in |ω|. In each bin with more than 60 entries we divide each operator by its own root mean square. We combine the magnitudes with equal weight per entry. Doubling the numbers of bins gives 1.4903 and 1.4844 at L = 18 and 20. Too few matrix elements survive the 5 × 7 rule at L = 14.

## Read the files

- `opposite` and `matched` distinguish the momentum choices. Each `blocks` file contains one row per momentum and protocol. The `summary` files combine the retained entries. The `omega<…` rows give separate small-frequency windows with one normalization per pair of blocks.
- `Gamma`, `cap1` and `cap2` are direct measurements. `gap` is the mean of the two controls minus the ratio for their combination. The `_jk` columns describe sensitivity to removing k and −k together in this fixed Hamiltonian.
- `q_full` and `Gamma_q_full` use the covariance of each pair of blocks before subdivision. In the real frame the aligned amplitudes are sᵢSᵢ, so the physical coefficients are cᵢ times the complex conjugate of sᵢ. We check the covariance against the Gram matrix and the magnitudes against the original matrix elements. The direct estimator has no phase convention.
- `mean_Gamma_q_full` is the unweighted average of (S46) over whole blocks. At L = 20 the opposite-momentum sample gives 1.4736 with q between 0.0662 and 0.5664. For matched momenta this average is 1.3184. `q` and `Gamma_q` use the selected sample in each block. `Gamma_pred` combines the predicted mean magnitudes of the normalized bins. For fractions wᵢ of the entries it equals [∑ᵢ wᵢ / √Γ(qᵢ)]⁻².
