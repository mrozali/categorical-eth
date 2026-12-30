#!/usr/bin/env python
"""Spectral form factor of the Fibonacci chain at L = 26 in the Supplemental Material of the Letter (eth_fig_sff_fib_sm.pdf):
K(t) of the sectors W_+, W_-, W_1, W_2, W_3 and K_ab(t) of four sector pairs, against the GOE curve. Not the figure of
fig_sff.py, which shows the three chains in one figure (eth_fig_sff3_sm.pdf, in the note).
Drawn by code/sff/eth_sff_split.py from DATA_DIR/sff/eth_sff3_curves.npz (stored curves, no diagonalization). Takes about 1 s.
Run from the repository root:  python code/figure-reproduction/fig_sff_fib.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("sff/eth_sff_split.py", ["eth_fig_sff_fib_sm.pdf"], argv=["--plot"])
