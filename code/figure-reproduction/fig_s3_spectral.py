#!/usr/bin/env python
"""Figure fig:s3spectral of the note (s3c_spectral.pdf): spectral function of the clean S3 chain.
One run of code/s3/s3clean_paper.py (3 s, no diagonalization) writes every S3 figure, table and paper_numbers.json.
Run from the repository root:  python code/figure-reproduction/fig_s3_spectral.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

s3_paper(["s3c_spectral.pdf"])
