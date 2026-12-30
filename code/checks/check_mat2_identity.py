"""|O_tw| = |O_untw| for eps, c2, j, between the twisted sector 1 and the untwisted W_- blocks
(code/fibonacci/eth_mat2_identity.py). Usage: python check_mat2_identity.py [L ...]   (default 8 10 12 14)"""
from _runlib import run_fibonacci

run_fibonacci("eth_mat2_identity.py", ["8", "10", "12", "14"])
