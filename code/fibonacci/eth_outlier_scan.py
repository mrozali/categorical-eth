"""
Strong-ETH outlier scan (Kim-Ikeda-Huse style) on the banked per-block
diagonal matrix elements, all sectors, lambda = 1.25 -- the sup-norm
complement to the variance diagnostic Sigma_d of the battery (a
measure-zero scar tower would not move a pooled variance, but shows up
as non-decaying max-deviation outliers).

Per block and observable: residual of O_nn against a running mean
(window ~ 2.5% of the block), z-scored by the running std; central 80%
of the block. Verdict at lambda = 1.25 (2026-07-20 run, banked npz):
  max |z| = 2.7 -> 4.3 growing with pooled sample size exactly as the
  Gaussian extreme-value envelope sqrt(2 ln N); absolute max residuals
  DECAY with L (untw 0.110 -> 0.065 from L=16 to 22).
No detached eigenstates, no towers, in any sector: strong ETH, no scars
at the chaotic point among the banked blocks (k != 0, pi; the
self-conjugate momenta, where PXP-type scars concentrate, are covered
separately by the stage-0b scan of the categorical-scars thread).

Run: python eth_outlier_scan.py
Output: eth_outlier_scan.json
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import json
import re

import numpy as np

# --- path shim (reorg): resolve data relative to this file ---
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE]
_D = lambda f: _os.path.join(DATA_DIR, "fibonacci", f)
# -------------------------------------------------------------

from eth_fir_load import fir_flat_untw, fir_flat_tw


def scan(d, pat):
    """d: np.load handle or a flat {key: array} dict (Fir merged runs)."""
    out = {}
    for k in d.keys():
        m = re.fullmatch(pat + r"\|E", k)
        if m and k.startswith("s"):
            mval = int(re.match(r"s\d+m(\d+)", k).group(1))
            if mval in SELFCONJ_M:
                continue
        if not m:
            continue
        lab = k[:-2]
        for obs in ("eps", "c2", "j"):
            key = f"{lab}|{obs}|diag"
            if key not in d:
                continue
            O = d[key]
            n = len(O)
            if n < 60:
                continue
            w = max(11, n // 40) | 1
            pad = w // 2
            mean = np.convolve(O, np.ones(w) / w, mode="same")
            var = np.convolve(O**2, np.ones(w) / w, mode="same") - mean**2
            sl = slice(pad + n // 10, n - n // 10 - pad)
            z = (O[sl] - mean[sl]) / np.sqrt(np.maximum(var[sl], 1e-300))
            r = np.abs(O[sl] - mean[sl])
            out.setdefault(obs, []).append(
                (float(np.max(np.abs(z))), float(np.max(r)), int(len(z))))
    return out


def _sources(L):
    """(fam, data, pattern) triples at L: banked Mac npz below the Fir range,
    merged Fir lowmem runs above it (same schema, so the same scan applies)."""
    out = []
    for fam, mac, fir, pat in (
            ("untw", _D(f"eth_untw_L{L}_lam1.25.npz"), fir_flat_untw,
             r"k\d+W[+-]"),
            ("tw", _D(f"eth_tw_L{L}_lam1.25.npz"), fir_flat_tw, r"s\dm\d+")):
        if _os.path.exists(mac):
            out.append((fam, np.load(mac), pat))
        else:
            d = fir(L)
            if d is not None:
                out.append((fam, d, pat))
    return out


results = {}
for L in (16, 18, 20, 22, 24, 26, 28, 30):
    SELFCONJ_M = {0, 5 * L // 2}   # unresolved-parity twisted blocks
    for fam, d, pat in _sources(L):
        res = scan(d, pat)
        for obs, rows in res.items():
            N = sum(x[2] for x in rows)
            zmax = max(x[0] for x in rows)
            rmax = max(x[1] for x in rows)
            env = float(np.sqrt(2 * np.log(N)))
            results[f"L{L}|{fam}|{obs}"] = {
                "N": N, "max_z": zmax, "max_resid": rmax, "gauss_env": env}
            print(f"L={L} {fam:4s} {obs:3s}: N={N:6d}  max|z|={zmax:4.1f} "
                  f"(envelope {env:.1f})  max|resid|={rmax:.4f}")
            if zmax > env + 2.5:
                print("  ^^ OUTLIER above Gaussian envelope -- investigate")

json.dump(results, open(_D("eth_outlier_scan.json"), "w"), indent=1)
print("-> eth_outlier_scan.json")

if "--selfconj" in __import__("sys").argv:
    # parity-resolved self-conjugate blocks at L = 18 (k = 0, L/2): the
    # momenta where the PXP scar tower lives on this Hilbert space.
    import sys as _s
    import scipy.linalg as la
    import scipy.sparse as sp
    _s.path.insert(0, ".")
    from fib_syk_lib import Chain
    from fib_chain_L22 import (build_H_sparse, momentum_orbits,
                               momentum_basis, wtau_split, parity_split)
    from eth_lib import untwisted_observables

    L, LAM = 18, 1.25
    ch = Chain(L)
    H = build_H_sparse(L, LAM, ch.states).astype(complex)
    W = sp.load_npz(f"Wtau_L{L}.npz").astype(complex)
    obs = untwisted_observables(ch)
    orbits, idx = momentum_orbits(ch.states, L)

    def zscan(O):
        n = len(O); w = max(11, n // 40) | 1; pad = w // 2
        mean = np.convolve(O, np.ones(w) / w, mode="same")
        var = np.convolve(O**2, np.ones(w) / w, mode="same") - mean**2
        sl = slice(pad + n // 10, n - n // 10 - pad)
        return float(np.max(np.abs(O[sl] - mean[sl])
                            / np.sqrt(np.maximum(var[sl], 1e-300))))

    worst = {}
    for k_idx in (0, L // 2):
        V = momentum_basis(orbits, k_idx, L, ch.D)
        for Vs, wlab in zip(wtau_split(V, W), ("W+", "W-")):
            for Vp, plab in zip(parity_split(Vs, ch.states, idx, L),
                                ("P+", "P-")):
                if Vp.shape[1] < 60:
                    continue
                Hb = Vp.conj().T @ (H @ Vp)
                E, U = la.eigh(0.5 * (Hb + Hb.conj().T))
                for name, O in obs.items():
                    Ob = Vp.conj().T @ (O @ Vp)
                    d = np.real(np.einsum("in,ij,jn->n", U.conj(), Ob, U))
                    worst[name] = max(worst.get(name, 0), zscan(d))
    print("self-conjugate parity-resolved blocks, L=18, max |z|:", worst)

