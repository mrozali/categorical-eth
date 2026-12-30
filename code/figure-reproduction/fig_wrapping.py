#!/usr/bin/env python
"""Figure fig:wrapping of the note (eth_fig_wrapping_sm.pdf): splitting of the ETH curves under wrapping.
Drawn by code/fibonacci/eth_fig_sm.py from the stored data.
Run from the repository root:  python code/figure-reproduction/fig_wrapping.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_sm.py", ["eth_fig_wrapping_sm.pdf"], argv=["wrapping"])
