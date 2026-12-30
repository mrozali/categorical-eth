"""Five-sector binned-diagonal comparison of the bare r=6 open string.

Pooling ('all momenta', the main convention): every sector is its FULL
spectrum.  Untwisted k = 0..L/2 computed, k and L-k identical (complex
conjugation, H and Ssym real; gated 1e-14 at L<=12) -> weight 2 for
0<k<L/2.  Twisted sector 1 m and 5L-m identical, sector 3 at 5L-m identical
to sector 2 at m (P_D K chiral pair; gated 1e-14 at L<=12 and on all blocks
at L=18-22).  When a twisted block set is 'reduced' the mirrors are filled in
from these identities (and spot-checked).

Also 'script' convention for W+-: k = 1..L/2, weight 1, optionally only the
states the single-x* flux_labels of eth_string_diag_lowmem.py would keep
(reproduces data/eth_string_diag_L*_r6.npz).

Energy axis: E/L, same L for both chains (H_tw has L local terms; W- and W1
are isospectral, checked per block below).

Run: python five_sector_diag_assemble.py 18 20 22 24   (reads the block pickles of five_sector_diag_run.py,
writes results_L18_20_22_24.json and perstate_L18_20_22_24.npz to DATA_DIR/fibonacci/five_sector/)
"""
import os, sys, pickle, json
import numpy as np
from five_sector_binning import edges_for, bin_stats, compare, CONV
from five_sector_diag_lib import SCR, FIVE

from repo_paths import DATA_DIR  # noqa: E402

ETHD = str(DATA_DIR / "fibonacci")
SECS = ("Wp", "Wm", "W1", "W2", "W3")


def load(L):
    U = {}
    for k in range(L // 2 + 1):
        fn = os.path.join(SCR, f"tdiag_L{L}_untw_{k}.pkl")
        if os.path.exists(fn):
            U[k] = pickle.load(open(fn, "rb"))
    Tw = {}
    for m in range(5 * L):
        fn = os.path.join(SCR, f"tdiag_L{L}_tw_{m}.pkl")
        if os.path.exists(fn):
            Tw[m] = pickle.load(open(fn, "rb"))
    return U, Tw


def assemble(L, U, Tw):
    """Return per-sector dict of (E/L, d, weight, blocklabel) and mirror checks."""
    fiveL = 5 * L
    S = {s: {"E": [], "d": [], "w": [], "blk": []} for s in SECS}
    for k, rec in U.items():
        wk = 1 if k in (0, L // 2) else 2
        for t, s in (("p", "Wp"), ("m", "Wm")):
            S[s]["E"].append(rec[t]["E"] / L); S[s]["d"].append(rec[t]["d"])
            S[s]["w"].append(np.full(len(rec[t]["E"]), wk)); S[s]["blk"].append(np.full(len(rec[t]["E"]), k))
    mirror = {"s1": [], "s23": []}
    have = set(Tw)
    for m, rec in Tw.items():
        i = rec["sector"]; mp = (fiveL - m) % fiveL
        if i == 1:
            if mp in have and mp != m:
                mirror["s1"].append(max(np.abs(rec["E"] - Tw[mp]["E"]).max(),
                                        np.abs(rec["d"] - Tw[mp]["d"]).max()))
            if m > fiveL // 2:
                continue                          # represented by its mirror 5L-m
            w = 1 if m in (0, fiveL // 2) else 2
            S["W1"]["E"].append(rec["E"] / L); S["W1"]["d"].append(rec["d"])
            S["W1"]["w"].append(np.full(len(rec["E"]), w)); S["W1"]["blk"].append(np.full(len(rec["E"]), m))
        elif i == 2:
            S["W2"]["E"].append(rec["E"] / L); S["W2"]["d"].append(rec["d"])
            S["W2"]["w"].append(np.ones(len(rec["E"]))); S["W2"]["blk"].append(np.full(len(rec["E"]), m))
            if mp in have:
                mirror["s23"].append(max(np.abs(rec["E"] - Tw[mp]["E"]).max(),
                                         np.abs(rec["d"] - Tw[mp]["d"]).max()))
    s3_full = sum(1 for m in Tw if Tw[m]["sector"] == 3) == L
    for m, rec in Tw.items():
        if rec["sector"] == 3 and s3_full:
            S["W3"]["E"].append(rec["E"] / L); S["W3"]["d"].append(rec["d"])
            S["W3"]["w"].append(np.ones(len(rec["E"]))); S["W3"]["blk"].append(np.full(len(rec["E"]), m))
    if not s3_full:                                   # fill from the exact chiral mirror
        for key in ("E", "d", "w", "blk"):
            S["W3"][key] = list(S["W2"][key])
    out = {}
    for s in SECS:
        if not S[s]["E"]:
            continue
        out[s] = {key: np.concatenate(S[s][key]) for key in ("E", "d", "w", "blk")}
    return out, mirror, s3_full


def match_Wm_W1(L, U, Tw):
    """Per-state W1 - W- difference via block matching by spectrum."""
    fiveL = 5 * L
    Dl, El, wl, worstE = [], [], [], 0.0
    for m, rec in Tw.items():
        if rec["sector"] != 1 or m > fiveL // 2:
            continue
        best, bk = np.inf, None
        for k, ru in U.items():
            Em = ru["m"]["E"]
            if len(Em) != len(rec["E"]):
                continue
            dd = np.abs(Em - rec["E"]).max()
            if dd < best:
                best, bk = dd, k
        if bk is None:
            print(f"   !! no W- block of dim {len(rec['E'])} for m={m}")
            continue
        worstE = max(worstE, best)
        w = 1 if m in (0, fiveL // 2) else 2
        Dl.append(rec["d"] - U[bk]["m"]["d"]); El.append(rec["E"] / L)
        wl.append(np.full(len(rec["E"]), w))
    return np.concatenate(El), np.concatenate(Dl), np.concatenate(wl), worstE


def sigma_ratio(recs):
    sd2 = sum(r["sd2"] for r in recs); nd = sum(r["nd"] for r in recs)
    o2 = np.concatenate([r["o2"] for r in recs])
    return (sd2 / max(nd, 1)) / o2.mean(), sd2 / max(nd, 1), o2.mean()


def analyze(L, verbose=True):
    U, Tw = load(L)
    res = {"L": L}
    if not U or not Tw:
        print(f"L={L}: missing data (untw {len(U)}, tw {len(Tw)})"); return None
    S, mirror, s3_full = assemble(L, U, Tw)
    dims = {s: int(S[s]["w"].sum()) for s in S}
    gates = {g: max(Tw[m]["gates"][g] for m in Tw) for g in ("res", "teig", "orth", "ddiff", "imag")}
    nunl = sum(U[k]["nunl"] for k in U)
    res.update(dims=dims, gates=gates, unlabelled_untw=nunl,
               mirror_s1=max(mirror["s1"]) if mirror["s1"] else None,
               mirror_s23=max(mirror["s23"]) if mirror["s23"] else None,
               n_mirror_s23=len(mirror["s23"]), s3_full=s3_full, ntw=len(Tw))
    print(f"\n===== L={L} =====  dims {dims}  (pred W+ F{L-1}={fib_(L-1)}, W- F{L+1}={fib_(L+1)}, "
          f"W1 {fib_(L+1)}, W2=W3 {fib_(L)})")
    print(f"  twisted blocks {len(Tw)} (s3 computed: {s3_full}); gates max: " +
          ", ".join(f"{g}={v:.1e}" for g, v in gates.items()))
    print(f"  untwisted unlabelled (robust) = {nunl}; mirror identities: s1 m<->5L-m "
          f"{res['mirror_s1']}, s2(m)<->s3(5L-m) {res['mirror_s23']} over {len(mirror['s23'])} pairs")
    Ed, Dd, wd, worstE = match_Wm_W1(L, U, Tw)
    res["isospectral_Wm_W1"] = worstE
    print(f"  W- <-> W1 isospectrality (per matched block, max |dE|) = {worstE:.1e}")

    # sigma ratios
    sr = {}
    sr["Wp"] = sigma_ratio([{"sd2": U[k]["p"]["sd2"], "nd": U[k]["p"]["nd"], "o2": U[k]["p"]["o2"]} for k in U])
    sr["Wm"] = sigma_ratio([{"sd2": U[k]["m"]["sd2"], "nd": U[k]["m"]["nd"], "o2": U[k]["m"]["o2"]} for k in U])
    sr["Wp_script"] = sigma_ratio([{"sd2": U[k]["p"]["sd2"], "nd": U[k]["p"]["nd"], "o2": U[k]["p"]["o2"]} for k in U if k >= 1])
    sr["Wm_script"] = sigma_ratio([{"sd2": U[k]["m"]["sd2"], "nd": U[k]["m"]["nd"], "o2": U[k]["m"]["o2"]} for k in U if k >= 1])
    for i in (1, 2, 3):
        recs = [Tw[m] for m in Tw if Tw[m]["sector"] == i]
        if recs:
            sr[f"W{i}"] = sigma_ratio(recs)
    # parity-free blocks only (k=0, L/2 and m=0, 5L/2 carry an unresolved
    # reflection parity -> zero cross-parity |O_mn|^2 bias the ratio upward)
    kk = [k for k in U if 0 < k < L // 2]
    sr["Wp_noP"] = sigma_ratio([{"sd2": U[k]["p"]["sd2"], "nd": U[k]["p"]["nd"], "o2": U[k]["p"]["o2"]} for k in kk])
    sr["Wm_noP"] = sigma_ratio([{"sd2": U[k]["m"]["sd2"], "nd": U[k]["m"]["nd"], "o2": U[k]["m"]["o2"]} for k in kk])
    sr["W1_noP"] = sigma_ratio([Tw[m] for m in Tw if Tw[m]["sector"] == 1 and m not in (0, 5 * L // 2)])
    res["sigma_ratio"] = {s: v[0] for s, v in sr.items()}
    print("  Sigma_d^2/Sigma_od^2: " + ", ".join(f"{s} {v[0]:.3f}" for s, v in sr.items()))

    # alternative denominator: range of the binned curve over the WHOLE spectrum
    Eall = np.concatenate([np.repeat(S[s]["E"], S[s]["w"].astype(int)) for s in ("Wp", "Wm")])
    ef = np.linspace(Eall.min(), Eall.max() + 1e-12, 21)
    Rf = {}
    for s in S:
        mfull = bin_stats(S[s]["E"], S[s]["d"], ef, 5, S[s]["w"])[0]
        Rf[s] = float(np.nanmax(mfull) - np.nanmin(mfull))
    res["range_fullspectrum_20bins"] = Rf
    print("  full-spectrum binned range (20 bins, min 5): " + ", ".join(f"{s} {v:.3f}" for s, v in Rf.items()))
    res["conv"] = {}
    for conv in ("q8", "c50"):
        mc = CONV[conv][3]
        Eref = np.concatenate([np.repeat(S[s]["E"], S[s]["w"].astype(int)) for s in ("Wp", "Wm")])
        e = edges_for(Eref, conv)
        cur = {s: bin_stats(S[s]["E"], S[s]["d"], e, mc, S[s]["w"]) for s in S}
        allm = np.concatenate([cur[s][0] for s in S]); R = np.nanmax(allm) - np.nanmin(allm)
        # allowed vs forbidden averaged curves
        def avg(ss):
            m_ = np.mean([cur[s][0] for s in ss], axis=0)
            se_ = np.sqrt(np.sum([cur[s][1] ** 2 for s in ss], axis=0)) / len(ss)
            return (m_, se_, None)
        cur["allowed"] = avg(("Wm", "W1")); cur["forbidden"] = avg(("Wp", "W2", "W3"))
        cur["forbidden_noW3"] = avg(("Wp", "W2"))
        dcur = bin_stats(Ed, Dd, e, mc, wd)                   # per-state W1 - W-
        pairs = [("Wp", "Wm"), ("Wp", "W1"), ("Wp", "W2"), ("Wp", "W3"), ("Wm", "W1"),
                 ("W2", "W3"), ("Wm", "W2"), ("W1", "W2"), ("forbidden", "allowed")]
        rows = {}
        print(f"  [{conv}] window E/L in [{e[0]:.4f}, {e[-1]:.4f}], five-sector curve range R = {R:.4e}")
        for a, b in pairs:
            r = compare(cur[a], cur[b], rng=R)
            rows[f"{b}-{a}"] = r
            print(f"    {b:>9}-{a:<9}: max|diff| {r['maxabs']:.3e} ({r['pct']:5.1f}% of R) "
                  f"+/- {r['npos']:2d}/{r['nneg']:2d} mean {r['mean_signed']:+.2e} "
                  f"chi2/bin {r['chi2_per_bin']:6.2f} max|z| {r['maxz']:.1f} "
                  f"offset {r['wmean']:+.1e}+-{r['wmean_se']:.1e} medSE {r['mean_se']:.1e}")
        # per-state charged estimator
        ok = np.isfinite(dcur[0])
        z = dcur[0][ok] / dcur[1][ok]
        wts = 1 / dcur[1][ok] ** 2
        off, off_se = float(np.sum(wts * dcur[0][ok]) / wts.sum()), float(1 / np.sqrt(wts.sum()))
        rows["perstate_W1-Wm"] = {"maxabs": float(np.abs(dcur[0][ok]).max()),
                                  "pct": float(100 * np.abs(dcur[0][ok]).max() / R),
                                  "mean_signed": float(dcur[0][ok].mean()),
                                  "chi2_per_bin": float(np.mean(z ** 2)), "maxz": float(np.abs(z).max()),
                                  "npos": int((dcur[0][ok] > 0).sum()), "nneg": int((dcur[0][ok] < 0).sum()),
                                  "rms_state": float(np.sqrt(np.average(Dd ** 2, weights=wd))),
                                  "wmean": off, "wmean_se": off_se, "mean_se": float(np.median(dcur[1][ok]))}
        r = rows["perstate_W1-Wm"]
        print(f"    per-state <d_W1 - d_W->_bin: max {r['maxabs']:.3e} ({r['pct']:.1f}% of R) +/- "
              f"{r['npos']}/{r['nneg']} mean {r['mean_signed']:+.2e} chi2/bin {r['chi2_per_bin']:.2f} "
              f"max|z| {r['maxz']:.1f}; per-state rms {r['rms_state']:.3e} offset {off:+.1e}+-{off_se:.1e} medSE {r['mean_se']:.1e}")
        res["conv"][conv] = {"range": float(R), "edges": e.tolist(), "pairs": rows,
                             "curves": {s: cur[s][0].tolist() for s in cur},
                             "se": {s: cur[s][1].tolist() for s in cur},
                             "dW1mWm": dcur[0].tolist(), "dW1mWm_se": dcur[1].tolist()}
    # script-convention W+- (k=1..L/2), all labelled states and single-x* subset
    for tag, use_clean in (("script_all", False), ("script_clean1", True)):
        P = {}
        for t, s in (("p", "Wp"), ("m", "Wm")):
            E = np.concatenate([U[k][t]["E"] for k in U if k >= 1]) / L
            d = np.concatenate([U[k][t]["d"] for k in U if k >= 1])
            c = np.concatenate([U[k][t]["clean1"] for k in U if k >= 1])
            if use_clean:
                E, d = E[c], d[c]
            P[s] = (E, d)
        res[tag] = {}
        for conv in ("q8", "c50"):
            e = edges_for(np.concatenate([P["Wp"][0], P["Wm"][0]]), conv); mc = CONV[conv][3]
            r = compare(bin_stats(*P["Wp"], e, mc), bin_stats(*P["Wm"], e, mc))
            res[tag][conv] = r
            print(f"  {tag:14s} [{conv}] W- - W+: max {r['maxabs']:.3e} ({r['pct']:.1f}% of pair range) "
                  f"n={len(P['Wp'][0])}/{len(P['Wm'][0])}")
        if use_clean:
            fn = os.path.join(ETHD, f"eth_string_diag_L{L}_r6.npz")
            if os.path.exists(fn):
                b = np.load(fn)
                same = (len(b["Ep"]) == len(P["Wp"][0]) and len(b["Em"]) == len(P["Wm"][0]))
                msg = f"  banked file {os.path.basename(fn)}: counts {len(b['Ep'])}/{len(b['Em'])}"
                if same:
                    def srt(E, d):
                        o = np.lexsort((d, E)); return E[o], d[o]
                    e1, d1 = srt(b["Ep"] / L, b["dp"]); e2, d2 = srt(*P["Wp"])
                    f1, g1 = srt(b["Em"] / L, b["dm"]); f2, g2 = srt(*P["Wm"])
                    msg += (f" == mine; max|dE/L| {max(np.abs(e1-e2).max(), np.abs(f1-f2).max()):.1e}, "
                            f"max|dd| {max(np.abs(d1-d2).max(), np.abs(g1-g2).max()):.1e}")
                    res["banked_match"] = float(max(np.abs(d1-d2).max(), np.abs(g1-g2).max()))
                else:
                    msg += f" != mine {len(P['Wp'][0])}/{len(P['Wm'][0])}"
                print(msg)
    return res, S, (Ed, Dd, wd)


def fib_(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


if __name__ == "__main__":
    Ls = [int(a) for a in sys.argv[1:]]
    allres = {}
    arrays = {}
    for L in Ls:
        out = analyze(L)
        if out is None:
            continue
        res, S, (Ed, Dd, wd) = out
        allres[L] = res
        for s in S:
            arrays[f"L{L}_{s}_E"] = S[s]["E"]; arrays[f"L{L}_{s}_d"] = S[s]["d"]
            arrays[f"L{L}_{s}_w"] = S[s]["w"].astype(np.int8); arrays[f"L{L}_{s}_blk"] = S[s]["blk"].astype(np.int16)
        arrays[f"L{L}_W1mWm_E"] = Ed; arrays[f"L{L}_W1mWm_d"] = Dd; arrays[f"L{L}_W1mWm_w"] = wd.astype(np.int8)
    # scaling table
    print("\n===== scaling of max |binned diff| (abs, % of five-sector range) =====")
    for conv in ("q8", "c50"):
        print(f"  [{conv}]")
        keys = list(next(iter(allres.values()))["conv"][conv]["pairs"].keys())
        for kk in keys:
            vals = [(L, allres[L]["conv"][conv]["pairs"][kk]) for L in sorted(allres)]
            s = "  ".join(f"L{L}: {v['maxabs']:.2e} ({v['pct']:.1f}%)" for L, v in vals)
            rat = "  ".join(f"{vals[j][1]['maxabs']/max(vals[j+1][1]['maxabs'], 1e-300):.2f}"
                            for j in range(len(vals) - 1))
            print(f"    {kk:>22}: {s}   ratios {rat}")
    tag = "_".join(str(L) for L in sorted(allres))
    json.dump(allres, open(FIVE / f"results_L{tag}.json", "w"), indent=1, default=float)
    np.savez_compressed(FIVE / f"perstate_L{tag}.npz", **arrays)
    print(f"\nwrote results_L{tag}.json, perstate_L{tag}.npz")
