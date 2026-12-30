#!/usr/bin/env python
"""Table tab:s3disorder of the note (s3c_tables/tab_disorder.tex, the rows of the table): disorder operators from the periodic to the twisted S3 chains, L = 8 to 11.
Written by code/s3/s3clean_disorder_table.py from the stored disorder_L*.json (no diagonalization, under 1 s).
Run from the repository root:  python code/figure-reproduction/tab_s3_disorder.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_code("s3/s3clean_disorder_table.py", ["s3c_tables/tab_disorder.tex"])
