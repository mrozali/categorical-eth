#!/usr/bin/env python
"""Table tab:summary of the note (Table II of the Supplemental Material of the Letter): summary statistics, written to eth_analysis.md.
Run from the repository root:  python code/figure-reproduction/tab_summary.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_plots.py", ["eth_analysis.md"], env={"ETH_PLOTS_ONLY": "eth_fig_f2"})
