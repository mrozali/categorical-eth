#!/usr/bin/env python
"""Figure fig:sectorstats of the note (eth_fig_sectorstats_sm.pdf): level-spacing ratio of the four sector classes.
Drawn by code/fibonacci/eth_fig_sm.py from the stored data.
Run from the repository root:  python code/figure-reproduction/fig_sectorstats.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_sm.py", ["eth_fig_sectorstats_sm.pdf"], argv=["sectorstats"])
