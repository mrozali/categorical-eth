#!/usr/bin/env python
"""Table tab:s3rare of the note (s3c_tables/tab_rare.tex, the rows of the table): strong-ETH outlier scan of the clean S3 chain, L = 8 to 12.
The run of code/s3/s3clean_rare_scan.py also writes rare_eigenstates_scan.json and .txt (the stored copies are in data/s3/results/) and compares them with the stored files.
Run from the repository root:  python code/figure-reproduction/tab_s3_rare.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("s3/s3clean_rare_scan.py", ["s3c_tables/tab_rare.tex", "rare_eigenstates_scan.json", "rare_eigenstates_scan.txt"])
