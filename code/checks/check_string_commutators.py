import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import numpy as np
from fib_syk_lib import Chain, phi
from eth_charged_string import string_arc
for L in (10,12,14):
    ch=Chain(L)
    for l in (3,5,7):
        O=string_arc(L,ch.states,ch.index,0,l).tocsr()   # body links 0..l-1
        vals=[]
        for k in range(L):
            P=(ch.e(k)/phi).tocsr()
            vals.append(abs(O@P-P@O).max())
        print(f"L={L} l={l} body links 0..{l-1}; max-abs commutator per site k=0..{L-1}:", ' '.join(f'{v:.0e}' for v in vals), flush=True)
