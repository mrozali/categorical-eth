#!/usr/bin/env python
"""Figure fig:naive of the note (tIIIc_naive_frame.pdf): naive charge frame for O_x with Q10 (= Z_1) as control,
clean type-III chain, sample A at the largest size (L=22).
Run from the repository root:  python code/figure-reproduction/fig_typeIII_naive_frame.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

m = typeIII_clean_module()
Ls = [int(a) for a in sys.argv[1:]] or m.available()
m.naive_frame(Ls)
