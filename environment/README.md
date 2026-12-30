# Environment

The saved outputs in `code/checks/` and the figures of `paper/figures/` were produced in the environment described here.

## Tested platform

macOS 26.5 on Apple silicon (arm64), Python 3.14.3. The cluster runs of the large sizes (L = 26 to 30, code in `code/cluster/`) used Python 3.12 from the module `StdEnv/2023` of the Alliance clusters, with the packages of `requirements.txt` installed in a virtual environment (`${VENV}` in the job scripts).

## Python packages

The scripts import six third-party packages, with these versions in the tested environment.

| package | version | used for |
|---|---|---|
| numpy | 2.4.6 | all scripts |
| scipy | 1.17.1 | sparse algebra, eigensolvers (`scipy.linalg.eigh`, `scipy.sparse`) |
| matplotlib | 3.10.9 | figures (the `Agg` backend, no display is needed) |
| numba | 0.65.1 | compiled kernels of `code/fibonacci/fib_chain_L22.py`, `fib_syk_lib.py` and `fib_chain_twisted.py` |
| sympy | 1.14.0 | `code/checks/check_derivations.py`, `code/fibonacci/eth_cmatrix_verify.py` |
| mpmath | 1.3.0 | two scripts of the overnight runs (`tw_ratio_extrap.py`, `tw_route2_Rkin.py`) and `check_fib_wrapped_line_cost.py` |

llvmlite 0.47.0 (the compiler back end of numba) and the dependencies of matplotlib are pinned in `environment/requirements.txt` as well. The scripts import nothing else besides the standard library and the modules of `code/`. `fib_eth_lowmem.py` tries to import an optional module `scinum_lowmem` for a low-workspace eigensolver and falls back to `scipy.linalg.eigh(driver="evr")` if it is absent, which is the case here. A LaTeX installation is only needed to compile `paper/` and `supplementary/note/` (pdfLaTeX, BibTeX and revtex 4.2).

Setup in one line, from the repository root:

```
python3 -m venv .venv && .venv/bin/pip install -r environment/requirements.txt
```

The scripts run from the repository root with `.venv/bin/python <script>`, for example `.venv/bin/python code/figure-reproduction/fig_main_ratio.py`, and `verify.sh` takes the interpreter from the variable `PYTHON`, as in `PYTHON=.venv/bin/python ./verify.sh`. The local `.venv/`, the generated outputs (`code/figure-reproduction/generated/`) and the downloaded data (`data/`, apart from the small tracked files) are gitignored. The data tree can be placed elsewhere with the environment variable `CATETH_DATA` (see `data/README.md`).

## Heavy and special requirements

- The figure and table scripts and the checks read stored data and run in seconds to minutes on a laptop. The checks that diagonalize at L = 16 to 20 take up to a few minutes each (`code/checks/README.md` lists the run times).
- The data-producing code for L = 26 to 30 needs a cluster: one momentum block per job, up to 1.2 TB of memory at L = 28 for the twisted sector 1 (`code/cluster/README.md` gives the resources of every job script). The doublet calculation `python code/fibonacci/eth_gamma_doublet.py 14 16 18 20` took 53 seconds with one BLAS thread and about 2 GB peak memory in the release test.
- Blocks with more than 46341 states (the untwisted bank at L = 30) need a 64-bit-integer (ILP64) LAPACK. `code/fibonacci/ilp64_eigh.py` loads `libflexiblas64` through `ctypes`, as provided on the Alliance clusters. All smaller sizes use the LP64 LAPACK that comes with numpy and scipy.
- No licensed software is needed. No script calls Mathematica/Wolfram or MATLAB.
