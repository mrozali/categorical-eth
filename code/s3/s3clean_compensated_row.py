"""Redraw s3c_compensated_row.pdf (in OUT_DIR) from the stored DATA_DIR/s3/results/s3_paper_numbers.json, without rerunning the analysis.

    python s3clean_compensated_row.py
"""
import json
import os

import s3clean_paper as sp

with open(os.path.join(sp.RESDIR, 's3_paper_numbers.json')) as f:
    out = json.load(f)
sp.fig_compensated_row(sp.setup_mpl(), out)
print(os.path.join(sp.FIGDIR, 's3c_compensated_row.pdf'))
