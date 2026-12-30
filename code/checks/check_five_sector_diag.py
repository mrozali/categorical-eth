"""Binned diagonal curves of the open tau-string (bare, r = 6, lambda = 1.25) in the five sectors
W+, W-, W1, W2, W3 at L = 18, 20, 22, 24.

Paper claim: at fixed string length the binned curves of the diagonal matrix elements O_nn against E_n/L
coincide across the five sectors, the two allowed ones (W-, W1) and the three forbidden ones (W+, W2, W3), up to
differences that shrink with L (footnote of the Letter, subsection "Clebsch--Gordan structure", paragraph "The diagonal term").

Reads DATA_DIR/fibonacci/five_sector/perstate_L18_20_22_24.npz (per-state energies E/L, diagonal elements,
multiplicities and block labels of every sector, made by code/fibonacci/five_sector_diag_assemble.py from the
blocks of code/fibonacci/five_sector_diag_run.py) and prints, for each L and for both binnings,
  * the largest difference between two sectors over all bins, for all ten pairs,
  * the block-jackknife chi2 per bin and the largest |z| of the pair differences (jackknife over momentum blocks,
    sectors combined in quadrature),
  * the statement that W3 equals W2.
Binnings: q8 is 8 bins over the quartile window [q25, q75] of the pooled W+ and W- energies, c50 is 50 bins over
[q10, q90]. One grid for all sectors. Every sector is its full spectrum, with the multiplicity weights of the file.

    python code/checks/check_five_sector_diag.py
"""
import itertools
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
import numpy as np  # noqa: E402
from five_sector_binning import edges_for, CONV  # noqa: E402

SECS = ("Wp", "Wm", "W1", "W2", "W3")
NAME = {"Wp": "W+", "Wm": "W-", "W1": "W1", "W2": "W2", "W3": "W3"}
A = np.load(FIB + "five_sector/perstate_L18_20_22_24.npz")


def binmean(E, d, w, edges, minc):
    """Weighted bin means, nan in the bins with fewer than minc states."""
    idx = np.digitize(E, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        s = idx == b
        if s.sum() >= minc:
            out[b] = np.sum(w[s] * d[s]) / np.sum(w[s])
    return out


def jackknife_se(E, d, w, blk, edges, minc):
    """Delete-one-block jackknife standard error of the bin means (blocks = momentum blocks)."""
    ub = np.unique(blk)
    th = np.array([binmean(E[blk != b], d[blk != b], w[blk != b], edges, minc) for b in ub])
    n = len(ub)
    return np.sqrt((n - 1) / n * np.nansum((th - np.nanmean(th, 0)) ** 2, 0))


print("five-sector diagonal of the open string, r = 6, lambda = 1.25")
for L in (18, 20, 22, 24):
    dims = {s: int(A[f"L{L}_{s}_w"].sum()) for s in SECS}
    print(f"L={L}: sector dimensions " + " ".join(f"{NAME[s]} {dims[s]}" for s in SECS))
    Eref = np.concatenate([np.repeat(A[f"L{L}_{s}_E"], A[f"L{L}_{s}_w"]) for s in ("Wp", "Wm")])
    for conv in ("q8", "c50"):
        e = edges_for(Eref, conv)
        minc = CONV[conv][3]
        M, J = {}, {}
        for s in SECS:
            E, d = A[f"L{L}_{s}_E"], A[f"L{L}_{s}_d"]
            w, blk = A[f"L{L}_{s}_w"].astype(float), A[f"L{L}_{s}_blk"]
            M[s] = binmean(E, d, w, e, minc)
            J[s] = jackknife_se(E, d, w, blk, e, minc)
        diffs = {}
        for a, b in itertools.combinations(SECS, 2):
            ok = np.isfinite(M[a]) & np.isfinite(M[b])
            diffs[(a, b)] = np.abs(M[b] - M[a])[ok].max()
        (pa, pb), dmax = max(diffs.items(), key=lambda kv: kv[1])
        nb = int(np.isfinite(M["Wp"]).sum())
        print(f"  [{conv}] bins {nb} of {len(e) - 1}, window E/L in [{e[0]:.4f}, {e[-1]:.4f}]: "
              f"max pairwise binned difference {dmax:.2e} ({NAME[pb]} - {NAME[pa]})")
        print("    pairs: " + ", ".join(f"{NAME[b]}-{NAME[a]} {v:.2e}" for (a, b), v in diffs.items()))
        # jackknife chi2 per bin of the independent sectors (W3 = W2, W1 and W- are isospectral partners
        # of the same dimension but are treated as independent, as in the quadrature rule of the note)
        out = []
        for a, b in (("Wp", "Wm"), ("Wp", "W1"), ("Wp", "W2"), ("Wm", "W2"), ("W1", "W2")):
            z = (M[b] - M[a]) / np.hypot(J[a], J[b])
            z = z[np.isfinite(z)]
            out.append((f"{NAME[b]}-{NAME[a]}", np.mean(z ** 2), np.abs(z).max()))
        al = 0.5 * (M["Wm"] + M["W1"])
        fo = (M["Wp"] + 2 * M["W2"]) / 3
        sa = 0.5 * np.hypot(J["Wm"], J["W1"])
        sf = np.hypot(J["Wp"], 2 * J["W2"]) / 3
        z = (al - fo) / np.hypot(sa, sf)
        z = z[np.isfinite(z)]
        out.append(("allowed-forbidden", np.mean(z ** 2), np.abs(z).max()))
        print("    jackknife chi2/bin and max|z|: " + ", ".join(f"{n} {c:.2f} ({m:.1f})" for n, c, m in out))
        print(f"    jackknife chi2/bin range {min(o[1] for o in out):.2f} to {max(o[1] for o in out):.2f}, "
              f"max|z| over the pairs {max(o[2] for o in out):.1f}")
    # state by state after sorting by energy (the file stores W3 under the block label 5L - m)
    o2 = np.lexsort((A[f"L{L}_W2_d"], A[f"L{L}_W2_E"]))
    o3 = np.lexsort((A[f"L{L}_W3_d"], A[f"L{L}_W3_E"]))
    dE = np.abs(A[f"L{L}_W2_E"][o2] - A[f"L{L}_W3_E"][o3]).max()
    dd = np.abs(A[f"L{L}_W2_d"][o2] - A[f"L{L}_W3_d"][o3]).max()
    same = A[f"L{L}_W2_E"].shape == A[f"L{L}_W3_E"].shape and dE < 1e-9 and dd < 1e-9
    print(f"  W3 equals W2 state by state (sorted by energy): {same}, max |dE/L| {dE:.0e}, max |d(W3) - d(W2)| {dd:.0e}")
print("W2 = W3: the chiral pair P_D K maps sector 2 at m onto sector 3 at 5L - m, so there are four independent curves")
