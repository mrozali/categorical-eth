"""Print a plain-text report of DATA_DIR/typeIII/results/L{L}_summary.json (tables for the hand-off).  Usage: python typeIII_clean_report.py L [L ...]"""
import json, sys
from pathlib import Path
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = DATA_DIR / "typeIII"
for L in [int(a) for a in sys.argv[1:]]:
    s = json.load(open(ROOT / "results" / f"L{L}_summary.json"))
    print(f"\n=== L={L}  tasks {s['n_tasks']}, missing {s['missing_tasks']}")
    print("blocks (name, D, r50, r80, min gap, #gaps<1e-8, seconds, peak RSS MB)")
    for nm, b in s["blocks"].items():
        print(f"  {nm:20s} D={b['D']:6d} r50={b['r50']:.4f} r80={b['r80']:.4f} mingap={b['min_gap']:.2e} ndeg={b['n_gaps_lt_1e-8']} t={b['task_seconds']:.0f}s rss={b['peak_rss_mb_task']:.0f}")
    print(f"  total in-block degeneracies: {s['total_in_block_degeneracies']}   isospectrality max |dE| over pairs: {s['isospectrality_maxdiff_max']}")
    if s.get("identities"):
        ids = {k: v for k, v in s["identities"].items() if isinstance(v, float)}
        ex = {k: v for k, v in ids.items() if k.startswith("C1") and "undressed" not in k}
        print(f"  identities: max exact {max(ex.values()):.2e}; undressed [H,eta_c] = {ids['C1_comm_He_eta_c_undressed']:.3f}; untwisted max {max(v for k, v in ids.items() if k.startswith('C1u')):.2e}")
        print("     charges pass:", all(v["pass"] for v in s["charges"].values()))
    if s.get("partner_identification"):
        print("  partner:", s["partner_identification"])
    for nm in ("A", "B", "C"):
        if nm not in s["samples"] or "C3" not in s["samples"][nm]:
            continue
        r0 = s["samples"][nm]
        print(f"  sample {nm}: D={r0['D']} r50={r0['r50']:.4f} r80={r0['r80']:.4f}  times {', '.join(f'{k}={v:.0f}s' for k, v in r0['timing'].items())}  peakRSS={r0['peak_rss_mb']:.0f} MB")
        for ob, r in r0["C3"].items():
            print(f"    C3 {ob:5s} Sigma_d={r['Sigma_d']:.3e} Nc={r['Nc']} spacing={r['mean_spacing']:.2e} | w=.05: Sod2={r['Sigma_od2_w0.05']:.3e} ratio={r['ratio_w0.05']:.3f} kurt={r['kurtosis_w0.05']:.2f} n={r['npairs_w0.05']}"
                  f" | w=.2: ratio={r['ratio_w0.2']:.3f} kurt={r['kurtosis_w0.2']:.2f} | w=20sp: ratio={r['ratio_w20sp']:.3f} kurt={r['kurtosis_w20sp']:.2f} n={r['npairs_w20sp']}"
                  f" | rare: maxdev={r['rare_max_abs_dev']:.2e} maxz={r['rare_max_z']:.2f} vs sqrt(2lnN)={r['rare_gauss_expect_sqrt2lnN']:.2f}")
    if "A" in s["samples"] and "C2" in s["samples"]["A"]:
        c2 = s["samples"]["A"]["C2"]
        print("  C2:", {k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in c2.items()})
        for nm, r in s["samples"]["A"]["local_charged"].items():
            print(f"  charged {nm}: mean={r['mean']:.2e} rms_d={r['rms_d']:.3e} rms_runmean={r['rms_runmean']:.3e} var_ratio={r['ratio']:.3f} max_imag={r['max_imag_d']:.1e}" + (f" sanity={r['sanity_identity_maxerr']:.1e}" if 'sanity_identity_maxerr' in r else ""))
        print("  F3:", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in s["samples"]["A"]["F3"].items()})
