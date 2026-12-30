"""Binning conventions for the five-sector diagonal comparison.

(a) 'q8'  : 8 linear bins over the quartile window [q25, q75] of the pooled
            REFERENCE energies (W+ u W-), min 2 states/bin/sector
            (as in check_string_diag_agreement.py).
(b) 'c50' : 50 linear bins over the central 80% [q10, q90] of the pooled
            reference energies, min 5 states/bin/sector.
Energies are E/L (same L for both chains). Range for % = ptp of the pooled
valid bin means of the sectors being compared unless a
range is passed explicitly.
"""
import numpy as np

CONV = {"q8": (0.25, 0.75, 8, 2), "c50": (0.10, 0.90, 50, 5)}


def edges_for(Eref, conv):
    q1, q2, nb, _ = CONV[conv]
    lo, hi = np.quantile(Eref, [q1, q2])
    return np.linspace(lo, hi, nb + 1)


def bin_stats(E, d, edges, minc, w=None):
    """Bin means (optionally weighted by integer multiplicity w), standard
    errors and counts.  Bins with fewer than minc states -> nan."""
    nb = len(edges) - 1
    mean = np.full(nb, np.nan); se = np.full(nb, np.nan); cnt = np.zeros(nb, int)
    if w is None:
        w = np.ones_like(d)
    for b in range(nb):
        s = (E >= edges[b]) & (E < edges[b + 1])
        n = int(s.sum()); cnt[b] = n
        if n >= minc:
            ww = w[s]; x = d[s]
            mu = np.sum(ww * x) / np.sum(ww)
            mean[b] = mu
            # standard error with unweighted count (conservative-ish)
            se[b] = np.sqrt(np.sum(ww * (x - mu) ** 2) / np.sum(ww) / max(n - 1, 1))
    return mean, se, cnt


def compare(curA, curB, rng=None):
    """max |B - A| over bins valid in both, % of range, sign pattern, z."""
    (mA, sA, _), (mB, sB, _) = curA, curB
    ok = np.isfinite(mA) & np.isfinite(mB)
    diff = (mB - mA)[ok]
    z = diff / np.hypot(sA[ok], sB[ok])
    if rng is None:
        rng = np.ptp(np.concatenate([mA[ok], mB[ok]]))
    sig = np.hypot(sA[ok], sB[ok])
    wts = 1 / sig ** 2
    wmean = float(np.sum(wts * diff) / np.sum(wts)); wmean_se = float(1 / np.sqrt(np.sum(wts)))
    i = np.argmax(np.abs(diff))
    return {"maxabs": float(np.abs(diff[i])), "pct": float(100 * np.abs(diff[i]) / rng),
            "range": float(rng), "nbins": int(ok.sum()),
            "npos": int((diff > 0).sum()), "nneg": int((diff < 0).sum()),
            "mean_signed": float(diff.mean()), "rms": float(np.sqrt(np.mean(diff ** 2))),
            "chi2_per_bin": float(np.mean(z ** 2)), "maxz": float(np.max(np.abs(z))),
            "wmean": wmean, "wmean_se": wmean_se, "mean_se": float(np.median(sig)),
            "signs": "".join("+" if x > 0 else "-" for x in diff)}
