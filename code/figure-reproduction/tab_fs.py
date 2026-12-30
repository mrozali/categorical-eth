#!/usr/bin/env python
"""Table tab:fs of the note (fidelity susceptibility, tail exponents under one block convention).
Run from the repository root:  python code/figure-reproduction/tab_fs.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

run_text("checks/check_fs_table.py", "tab_fs.txt")
