"""Off-diagonal magnitude ratio Gamma = mean|M|^2 / (mean|M|)^2 (LeBlond) for the neutral observables zz, field, pair
in the samples A, B, C, central 50% window, over all pairs (not the F3 subsample).

Same block, window and pair selection as central_stats / window_stats (pairs 0 < |E_n - E_m| < w, both orderings),
with the first absolute moment added.  Cumulative thresholds w = 0.05, 0.2, 20 spacings (as C3), plus omega bins.
The second and fourth moments at w = 0.05 reproduce Sigma_od2 and the kurtosis of results/L{L}_summary.json (cross-check).

    python typeIII_clean_gamma.py L SAMPLE [--out DIR]       -> DIR/gamma_L{L}_{SAMPLE}.json
"""
import sys, os, json, time, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
from typeIII_clean import *
from typeIII_clean_analysis import NTHREADS, sample_specs

BIN_EDGES = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])


def window_moments(Ec, Uc, blk, thresholds, nthreads=1, chunk=2048):
    """window_stats with s1 = sum |M_nm| added, cumulative thresholds and omega bins.  Real blocks only."""
    assert not blk.is_complex
    Nc = len(Ec)
    P = apply_blk(blk, Uc, nthreads)
    nt = len(thresholds); nb = len(BIN_EDGES) - 1
    cnt = np.zeros(nt, np.int64); s1 = np.zeros(nt); s2 = np.zeros(nt); s4 = np.zeros(nt)
    bc = np.zeros(nb, np.int64); b1 = np.zeros(nb); b2 = np.zeros(nb); b4 = np.zeros(nb)
    for i0 in range(0, Nc, chunk):
        i1 = min(Nc, i0 + chunk); n = i1 - i0
        Ui = np.ascontiguousarray(Uc[:, i0:i1].T)
        a = np.abs(Ui @ P)
        om = np.abs(Ec[i0:i1, None] - Ec[None, :])
        om[np.arange(n), np.arange(i0, i1)] = np.inf
        om[om == 0] = np.inf
        for ti, w in enumerate(thresholds):
            v = a[om < w]; v2 = v * v
            cnt[ti] += v.size; s1[ti] += v.sum(); s2[ti] += v2.sum(); s4[ti] += (v2 * v2).sum()
        sel = om < BIN_EDGES[-1]
        ib = np.searchsorted(BIN_EDGES, om[sel], side="right") - 1
        v = a[sel]; v2 = v * v
        bc += np.bincount(ib, minlength=nb)[:nb]
        b1 += np.bincount(ib, weights=v, minlength=nb)[:nb]
        b2 += np.bincount(ib, weights=v2, minlength=nb)[:nb]
        b4 += np.bincount(ib, weights=v2 * v2, minlength=nb)[:nb]
    return (cnt, s1, s2, s4), (bc, b1, b2, b4)


def stats(c, s1, s2, s4):
    out = []
    for i in range(len(c)):
        if c[i] == 0:
            out.append({"npairs": 0}); continue
        m1 = s1[i] / c[i]; m2 = s2[i] / c[i]; m4 = s4[i] / c[i]
        out.append({"npairs": int(c[i]), "mean_abs": m1, "Sigma_od2": m2, "kurtosis": m4 / m2 ** 2, "Gamma": m2 / m1 ** 2})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int); ap.add_argument("sample", choices=["A", "B", "C"])
    ap.add_argument("--out", default=str(WORK_DIR / "typeIII_regen" / "results" / "gamma"))
    a = ap.parse_args()
    L, name = a.L, a.sample
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"gamma_L{L}_{name}.json"
    if f.exists():
        print("exists", f); return
    t0 = time.time()
    eps, q, m, p = sample_specs(L)[name]
    B = Basis(L, eps, q, m, p)
    H = H_block_dense(L, B)
    E, U = eigh_dense(H, True); del H
    t_eigh = time.time() - t0
    print(f"[L={L} {name}] D={B.D} eigh {t_eigh:.0f}s rss {peak_rss_mb():.0f} MB", flush=True)
    c = central(E); Ec = E[c]; Uc = np.ascontiguousarray(U[:, c]); del U
    spacing = float(np.diff(Ec).mean())
    th = [0.05, 0.2, 20.0 * spacing]
    S = seeds(L)
    res = {"L": L, "sample": name, "spec": [eps, q, m, p], "D": int(B.D), "Nc": int(len(Ec)), "mean_spacing": spacing,
           "thresholds": th, "threshold_names": ["w0.05", "w0.2", "w20sp"], "bin_edges": BIN_EDGES.tolist(),
           "Gamma_GOE": float(np.pi / 2), "obs": {}}
    for ob in ("zz", "field", "pair"):
        t1 = time.time()
        blk = block_matrix(S[ob][0], B, B)
        cum, bins = window_moments(Ec, Uc, blk, th, NTHREADS)
        r = {"cumulative": dict(zip(res["threshold_names"], stats(*cum))), "bins": stats(*bins), "seconds": time.time() - t1}
        res["obs"][ob] = r
        w = r["cumulative"]["w0.05"]
        print(f"   {ob}: Gamma(w<0.05) = {w['Gamma']:.4f}  kurt {w['kurtosis']:.3f}  Sigma_od2 {w['Sigma_od2']:.4e}  pairs {w['npairs']}", flush=True)
    res["seconds"] = time.time() - t0; res["peak_rss_mb"] = peak_rss_mb()
    json.dump(res, open(f, "w"), indent=1)
    print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
