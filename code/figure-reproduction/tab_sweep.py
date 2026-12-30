#!/usr/bin/env python
"""Table tab:sweep of the note (coupling sweep of W_- at L = 18 and L = 16: eigenvector statistics, link sweep, fidelity susceptibility).
Dense diagonalization, no stored data, about 10 minutes.
Run from the repository root:  python code/figure-reproduction/tab_sweep.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

names = ("eth_eigvec_stats.py", "eth_eigvec_link_sweep.py", "eth_fs_sweep.py")
for s in names:
    run_text("fibonacci/" + s, "tab_sweep_" + s[:-3] + ".txt")
(OUT_DIR / "tab_sweep.txt").write_text("".join((OUT_DIR / ("tab_sweep_" + s[:-3] + ".txt")).read_text() for s in names))
