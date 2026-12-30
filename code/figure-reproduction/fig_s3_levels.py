#!/usr/bin/env python
"""Level-statistics figure of the S3 chain at L = 12 in the Supplemental Material of the Letter (eth_fig_s3_levels_sm.pdf).
Panel (a): gap-ratio distribution of every sector (central 80% of each block, pooled over the blocks with their multiplicities,
the estimator of code/s3/s3clean_paper.py), compared with the GOE surmise. Panels (b) and (c): spectral form factor of the
sectors and of the sector pairs, from the stored curves.
Drawn by code/sff/eth_fig_s3_levels.py (panels b and c through code/sff/eth_sff_split.py) from DATA_DIR/s3/blocks/L12/{e1,esgn,e2,tp,tm,c1,cxi}.npz
and DATA_DIR/sff/eth_sff3_curves.npz. Prints the mean gap ratio of each sector. Takes a few seconds.
Run from the repository root:  python code/figure-reproduction/fig_s3_levels.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("sff/eth_fig_s3_levels.py", ["eth_fig_s3_levels_sm.pdf"])
