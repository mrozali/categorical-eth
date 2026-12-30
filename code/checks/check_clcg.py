"""Periodic W_- minus W_+ trace difference after (S53), with limit (-1)^l / phi
(code/fibonacci/eth_diag_clcg.py). Usage: python check_clcg.py [Lmax]   (default 20, about 5 minutes)"""
from _runlib import run_fibonacci

run_fibonacci("eth_diag_clcg.py", ["20"])
