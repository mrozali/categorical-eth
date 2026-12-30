#!/usr/bin/env python
"""Figure fig:twstr of the note (and of the Letter, eth_fig_twstr_sm.pdf): twisted string.
Drawn by code/fibonacci/eth_fig_sm.py from the stored data.
Run from the repository root:  python code/figure-reproduction/fig_twstr.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_sm.py", ["eth_fig_twstr_sm.pdf"], argv=["twstr"])
