#!/usr/bin/env python
"""Figure fig:f2 of the note and of the Letter (eth_fig_f2_sm.pdf), and the table of the summary statistics (eth_analysis.md).
The figure is drawn by code/fibonacci/eth_fig_sm.py. The run of code/fibonacci/eth_plots.py that follows writes eth_analysis.md
(Table tab:summary of the note, Table II of the Supplemental Material of the Letter) and the earlier-style eth_fig_f2.pdf.
Run from the repository root:  python code/figure-reproduction/fig_f2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("fibonacci/eth_fig_sm.py", ["eth_fig_f2_sm.pdf"], argv=["f2"])
run_code("fibonacci/eth_plots.py", ["eth_fig_f2.pdf", "eth_analysis.md"], env={"ETH_PLOTS_ONLY": "eth_fig_f2"})
