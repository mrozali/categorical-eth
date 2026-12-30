#!/usr/bin/env python
"""Fig. 2 of the Letter, fig:ratio (eth_fig_ratio.pdf): ratios of the spectral functions of the channels
of one charge, flat in omega. Three curves, W_+ -> W_- over W_2 -> W_3 (L = 24), W_3 -> W_1 over W_2 -> W_1 and W_2 -> W_2 over
W_3 -> W_3 (L = 18), each averaged over omega in [5e-3, 0.2], with the golden ratio and 1 as reference lines.
Drawn by code/fibonacci/eth_fig_main_ratio.py from DATA_DIR/fibonacci/eth_we_demo_L18.npz, eth_string_figdata_L24_r6.npz
and eth_twstr_figdata_L24.npz (stored data, no diagonalization). Prints the mean and the spread of each ratio. Takes under 1 s.
Run from the repository root:  python code/figure-reproduction/fig_main_ratio.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_main_ratio.py", ["eth_fig_ratio.pdf"])
