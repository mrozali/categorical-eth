#!/usr/bin/env python
"""Figure fig:sff of the note and of the Letter (eth_fig_sff3_sm.pdf): spectral form factor of the S3 chain (L=12), the type-III chain (L=22)
and the Fibonacci chain (L=26), in-sector and cross-sector.
Default: redraws the figure from the stored curves DATA_DIR/sff/eth_sff3_curves.npz (a few seconds).
--recompute: reruns code/sff/eth_sff3_three.py on the block data (S3 L=12 blocks, type-III L=22 spectra, Fibonacci L=26 banks),
which also writes eth_sff3_curves.npz and eth_sff3_numbers.json to generated/.
Run from the repository root:  python code/figure-reproduction/fig_sff.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import *  # noqa: E402,F401

recompute = "--recompute" in sys.argv[1:]
run_code("sff/eth_sff3_three.py",
         ["eth_fig_sff3_sm.pdf"] + (["eth_sff3_curves.npz", "eth_sff3_numbers.json"] if recompute else []),
         argv=[] if recompute else ["--plot-only"])
