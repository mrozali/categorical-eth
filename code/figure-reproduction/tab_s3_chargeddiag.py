#!/usr/bin/env python
"""Table tab:s3chargeddiag of the note (s3c_tables/tab_chargeddiag.tex, the rows of the table): diagonal statistics of the charged and dressed operators.
One run of code/s3/s3clean_paper.py (3 s, no diagonalization) writes every S3 figure, table and paper_numbers.json.
Run from the repository root:  python code/figure-reproduction/tab_s3_chargeddiag.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

s3_paper(["s3c_tables/tab_chargeddiag.tex"])
