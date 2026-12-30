"""Loaders for the Fir lowmem-campaign npz banked in ETH/data/eth_fir_data/.

Layouts handled:
  untwisted  eth_lowmem_L26_lam1.25.npz            (single file, all k blocks)
             eth_lowmem_L{28,30}_lam1.25_k{k}.npz  (job-array, one k per file)
  twisted    eth_lowmem_tw_L{26,28}_lam1.25_b{b}.npz (job-array, one
             (sector, momentum) block per file; keys s{i}m{m}|...)

Key schema is identical to the Mac-scale eth_untw_L*/eth_tw_L* files, so the
merged dicts drop straight into the existing consumers (eth_plots.py,
eth_fig_sectorstats.py, ...).

Hygiene applied to the twisted runs:
  * a run whose every sector has fewer than L/2 blocks is dropped entirely
    (validation artifacts, e.g. the single-block L=18 de-risk file);
  * within a run, a sector with fewer than L/2 blocks is dropped (the L=28
    sector-3 mirror SPOT-CHECKS b=41,83 -- exact P_D K duplicates of banked
    sector-2 blocks, kept on disk only for the mirror test of
    eth_tw_campaign_analysis.py).

Hygiene applied to the untwisted runs:
  * the SELF-CONJUGATE momentum blocks k = 0 and k = L/2 are dropped, matching
    the Mac-era bank convention (eth_untw npz store k = 1..L/2-1 only).  The
    Fir job arrays banked k = 1..L/2 INCLUSIVE, and the unresolved-parity
    k = L/2 block superposes both parity sectors: even-observable off-diagonal
    pairs across the parity split vanish exactly, and the parity-odd current
    has an identically zero diagonal there (it fires the sup-norm outlier scan
    with z-scores of numerical zeros) -- the untwisted twin of the twisted
    m = 0, 5L/2 exclusion.
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import glob
import os
import re

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
FIR = os.path.join(DATA_DIR, "fibonacci", "eth_fir_data")


def _avail(regex):
    """{L: sorted file list} for files in FIR matching regex (group 1 = L)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(FIR, "*.npz"))):
        m = re.match(regex, os.path.basename(f))
        if m:
            out.setdefault(int(m.group(1)), []).append(f)
    return out


def _flat(files):
    """One {key: array} dict merged across files (labels are disjoint)."""
    out = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            out[k] = z[k]
    return out


def fir_flat_untw(L):
    """Flat merged untwisted run at L (k{k}W±| keys) with the self-conjugate
    momenta k = 0, L/2 dropped (see module docstring), or None."""
    files = _avail(r"eth_lowmem_L(\d+)_lam1\.25(?:_k\d+)?\.npz$").get(L)
    if not files:
        return None
    d = _flat(files)
    return {k: v for k, v in d.items()
            if int(re.match(r"k(\d+)W", k).group(1)) not in (0, L // 2)}


def fir_flat_tw(L):
    """Flat merged twisted run at L (s{i}m{m}| keys) with the sector-hygiene
    drops described in the module docstring, or None."""
    files = _avail(r"eth_lowmem_tw_L(\d+)_lam1\.25_b\d+\.npz$").get(L)
    if not files:
        return None
    d = _flat(files)
    labs = {k.split("|")[0] for k in d}
    counts = {s: sum(1 for l in labs if l.startswith(f"s{s}")) for s in "123"}
    keep = {s for s, c in counts.items() if c >= L // 2}
    if not keep:
        return None
    return {k: v for k, v in d.items() if k.split("|")[0][1] in keep}


def _nested(flat):
    """{label: {'E':..., obs: {'diag':..., ...}}} view (= eth_plots.load_run).
    The L=26/28 untwisted files predate the pipeline saving |win; it is the
    deterministic central wfrac=0.5 window (verified == the stored win at
    L=30), so reconstruct it where missing."""
    out = {}
    for key, val in flat.items():
        parts = key.split("|")
        blk = out.setdefault(parts[0], {})
        if len(parts) == 2 and parts[1] == "E":
            blk["E"] = val
        elif len(parts) == 3:
            blk.setdefault(parts[1], {})[parts[2]] = val
    for blk in out.values():
        n = len(blk["E"])
        win = np.array([int(0.25 * n), int(0.75 * n)])
        for obs in blk:
            if obs != "E" and "win" not in blk[obs]:
                blk[obs]["win"] = win
    return out


def fir_untw_runs():
    """{(L, 1.25): nested run} over every banked untwisted Fir size."""
    Ls = _avail(r"eth_lowmem_L(\d+)_lam1\.25(?:_k\d+)?\.npz$")
    return {(L, 1.25): _nested(fir_flat_untw(L)) for L in Ls}


def fir_tw_runs():
    """{(L, 1.25): nested run} over every complete twisted Fir size."""
    Ls = _avail(r"eth_lowmem_tw_L(\d+)_lam1\.25_b\d+\.npz$")
    out = {}
    for L in Ls:
        flat = fir_flat_tw(L)
        if flat:
            out[(L, 1.25)] = _nested(flat)
    return out
