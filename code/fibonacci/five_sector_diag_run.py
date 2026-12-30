"""Driver: five-sector diagonal of the bare r=6 string at one L.

  python five_sector_diag_run.py L untw            # W+- for k = 0..L/2 (per-k cache)
  python five_sector_diag_run.py L tw full         # all 3L twisted blocks
  python five_sector_diag_run.py L tw reduced      # sector 1 m = 0..5L/2, sector 2 all m,
                                    #   + mirror spot checks (sector 3 and 1)
  python five_sector_diag_run.py L tw m1 m2 ...    # explicit blocks
Per-block results are cached in DATA_DIR/fibonacci/five_sector/blocks (resume-safe).
five_sector_diag_assemble.py pools them into the stored perstate_*.npz and results_*.json.
"""
import os, sys, time, pickle
import numpy as np
from five_sector_diag_lib import (untwisted_run, twisted_ctx, twisted_block, SCR, rss_gb,
                       SEC_OF, ensure_scratch)


def cache_fn(L, kind, x):
    return os.path.join(SCR, f"tdiag_L{L}_{kind}_{x}.pkl")


def run_untw(L):
    ensure_scratch()
    ks = [k for k in range(L // 2 + 1) if not os.path.exists(cache_fn(L, "untw", k))]
    if ks:
        out = untwisted_run(L, kset=ks)
        for k, rec in out.items():
            with open(cache_fn(L, "untw", k), "wb") as f:
                pickle.dump(rec, f)


def tw_blocks(L, mode):
    fiveL = 5 * L
    if mode == "full":
        return [m for m in range(fiveL) if m % 5 in SEC_OF]
    if mode == "reduced":
        s1 = [m for m in range(0, fiveL // 2 + 1, 5)]
        s2 = [m for m in range(2, fiveL, 5)]
        spot = [fiveL - 2, fiveL - 7, fiveL - 5]       # mirrors of m=2, 7 (s3) and m=5 (s1)
        return s1 + s2 + spot
    return [int(x) for x in mode]


def run_tw(L, blocks):
    ensure_scratch()
    todo = [m for m in blocks if not os.path.exists(cache_fn(L, "tw", m))]
    print(f"[tw L={L}] {len(blocks)} blocks requested, {len(todo)} to do", flush=True)
    if not todo:
        return
    ctx = twisted_ctx(L)
    t0 = time.time()
    for j, m in enumerate(todo):
        rec = twisted_block(ctx, m)
        with open(cache_fn(L, "tw", m), "wb") as f:
            pickle.dump(rec, f)
        el = time.time() - t0
        print(f"    [{j+1}/{len(todo)}] elapsed {el/60:.1f} min", flush=True)


if __name__ == "__main__":
    L = int(sys.argv[1]); what = sys.argv[2]
    t0 = time.time()
    if what == "untw":
        run_untw(L)
    else:
        mode = sys.argv[3] if len(sys.argv) == 4 and not sys.argv[3].isdigit() else sys.argv[3:]
        run_tw(L, tw_blocks(L, mode))
    print(f"done L={L} {what} ({(time.time()-t0)/60:.1f} min, peak rss {rss_gb():.1f} GB)", flush=True)
