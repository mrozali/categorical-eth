#!/usr/bin/env python
"""Figure fig:s3compensated of the note (s3c_compensated.pdf) and of the Letter (s3c_compensated_row.pdf, one row):
compensated diagonal and off-diagonal fluctuations of the clean S3 chain.
One run of code/s3/s3clean_paper.py (3 s, no diagonalization) writes every S3 figure, table and paper_numbers.json.
Run from the repository root:  python code/figure-reproduction/fig_s3_compensated.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

s3_paper(["s3c_compensated.pdf", "s3c_compensated_row.pdf"])
