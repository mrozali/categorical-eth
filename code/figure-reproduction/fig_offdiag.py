#!/usr/bin/env python
"""Figure fig:offdiag of the note (eth_fig_offdiag_sm.pdf): off-diagonal elements.
Drawn by code/fibonacci/eth_fig_sm.py from the stored data.
Run from the repository root:  python code/figure-reproduction/fig_offdiag.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_sm.py", ["eth_fig_offdiag_sm.pdf"], argv=["offdiag"])
