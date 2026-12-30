#!/usr/bin/env python
"""Figure fig:frameswap of the note (tIIIc_frameswap.pdf) and of the Letter (tIIIc_frameswap_col.pdf, single column):
frame dependence of the dressed observables in the clean type-III chain, sample A at the largest size (L=22).
Optional arguments: the sizes L whose block data are used (the last one is plotted).
Run from the repository root:  python code/figure-reproduction/fig_typeIII_frameswap.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

m = typeIII_clean_module()
Ls = [int(a) for a in sys.argv[1:]] or m.available()
m.frameswap(Ls[-1])
m.frameswap_col(Ls[-1])
