# Categorical eigenstate thermalization

Kristan Jensen, Sridip Pal, Moshe Rozali

We formulate the eigenstate thermalization hypothesis (ETH) for 1+1-dimensional systems with a categorical symmetry. Matrix elements must be resolved by representations of the tube algebra, since resolving them by conserved charges alone can lead to apparent violations of the ETH. A categorical Wigner-Eckart theorem splits matrix elements into Clebsch-Gordan coefficients and reduced matrix elements, which we propose obey the ETH. We test this by exact diagonalization in chains with non-abelian, anomalous and non-invertible symmetries, and give evidence that the smooth part of the reduced matrix elements of local operators is nearly the same in every symmetry sector.

[arXiv:2612.49182](https://arxiv.org/abs/2612.49182)

The [Letter and Supplemental Material](paper/categorical_eth_prl.pdf) describe the ansatz and its tests. The [technical note](supplementary/note/categorical_eth_note.pdf) gives the derivations and numerical procedures. The [data deposit](https://doi.org/10.5281/zenodo.25774284) accompanies [version 1.0.0](https://github.com/mrozali/categorical-eth/releases/tag/v1.0.0).

## A first calculation

After [setting up Python](environment/README.md), run `python code/checks/check_fib_trace_ratio.py` from the repository root. This reads the stored traces for the periodic and twisted Fibonacci chains. Their ratio decreases from 1.6222 at L = 12 to 1.6193 at L = 20, approaching the golden ratio predicted by the squared Clebsch-Gordan coefficients. The [defect-operator example](code/checks/doublet/README.md) shows how to repeat a diagonalization and compare two operators with their linear combination.

## Talk to this paper

This paper is published with an AI agent ([Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol)). Clone this repository and open it in an AI coding agent to ask questions, reproduce figures and check numbers.

**Claude Code:** clone and open, it reads `AGENTS.md` automatically. Or use `/load-paper https://github.com/mrozali/categorical-eth`.

**Codex or other agents:** clone and open, any agent that reads `AGENTS.md` picks up the paper context.

The Letter's acknowledgments describe how Anthropic's Claude was used in this work.

## Figures

Authoritative figure and table map, with quick claim checks: `code/figure-reproduction/README.md`.

## Reproducing results

### Setup

Use `environment/README.md` for the tested platform, package versions, setup commands and the interpreter to run the scripts with.

### Run figures and checks

Use the commands in `code/figure-reproduction/README.md` for figures and tables, and `code/checks/README.md` for the checks behind individual numbers of the paper. `./verify.sh quick` reruns the checks that need no large data (minutes), `./verify.sh full` reruns every check and figure script against the full data tree (under an hour on a laptop) and compares with the saved outputs.

### Full experiment

The exact diagonalization at the largest sizes (Fibonacci chain up to L = 30, twisted chain up to L = 28) ran on a cluster, with the code in `code/cluster/`. Some reruns at the largest sizes need more than 10 GB of memory, as noted in the check and figure READMEs. The walkthrough in `supplementary/walkthrough/README.md` runs the three chains at small sizes in seconds.

### Rebuilding the PDFs

With LaTeX, REVTeX, BibTeX and `latexmk` installed, run these commands from the repository root. The middle step transfers the Letter's equation, section, figure and table numbers to the technical note.

```sh
(cd paper && latexmk -pdf -halt-on-error categorical_eth_prl.tex)
python code/make_letter_refs.py paper/categorical_eth_prl.aux supplementary/note/letter_refs.tex
(cd supplementary/note && latexmk -pdf -halt-on-error categorical_eth_note.tex)
```

The [validation report](supplementary/validation-report.md) records which calculations were repeated for this version.

## Data

Use `data/README.md` for the data tree: the small files stored in git, the Zenodo archives with the rest, `data/fetch_data.py` to download them, and which results need which files.

## Citation

```bibtex
@misc{CategoricalETHLetter,
  author = {Kristan Jensen and Sridip Pal and Moshe Rozali},
  title  = {Categorical eigenstate thermalization},
  eprint = {2612.49182},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2612.49182},
  year   = {2026}
}
```

## License

See `LICENSE` (CC BY 4.0) for reuse terms.
