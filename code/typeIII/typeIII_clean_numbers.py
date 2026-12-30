"""
Post-processing of the C3 statistics for the paper.  Reads DATA_DIR/typeIII/blocks/L*/{A,B,C}.npz (stored *_diag_central arrays) and
DATA_DIR/typeIII/results/L*_summary.json, writes OUT_DIR/typeIII_paper_numbers.json and OUT_DIR/typeIII_paper_numbers.md.

Per L, sample (A,B,C), observable (zz, field, pair):
  Sigma_d(nn)      = sqrt( var(diff(O_nn)) / 2 )  over the central window (nearest-neighbour difference estimator)
  Sigma_d(rm w)    = std(O_nn - running mean) with Gaussian running-mean width = range/20, /40, /80
  ratios Sigma_d^2 / Sigma_od^2 for each estimator against Sigma_od^2 at omega < 0.05 and omega < 20 x mean spacing (from the summary json)
  kurtosis (as stored), npairs.
gamma: fit Sigma_d(nn) ~ D^(-gamma), pooled over A,B,C and A only, L >= 14.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
DATA = DATA_DIR / "typeIII" / "blocks"; RES = DATA_DIR / "typeIII" / "results"
OBS = ("zz", "field", "pair")
LMIN_FIT = 14


def running_mean(E, y, width, chunk=1024):
    out = np.empty(len(E))
    for i0 in range(0, len(E), chunk):
        w = np.exp(-0.5 * ((E[i0:i0 + chunk, None] - E[None, :]) / width) ** 2)
        out[i0:i0 + chunk] = (w @ y) / w.sum(1)
    return out


def sigma_nn(d):
    return float(np.sqrt(np.var(np.diff(d)) / 2.0))


def available_Ls():
    out = []
    for p in RES.glob("L*_summary.json"):
        try:
            L = int(p.stem[1:].split("_")[0])
        except ValueError:
            continue
        if (DATA / f"L{L}").exists():
            out.append(L)
    return sorted(out)


def compute():
    rows = []
    for L in available_Ls():
        s = json.load(open(RES / f"L{L}_summary.json"))
        for smp in ("A", "B", "C"):
            if smp not in s["samples"] or "C3" not in s["samples"][smp]:
                continue
            npz = np.load(DATA / f"L{L}" / f"{smp}.npz")
            Ec = npz["Ec_central"]; rng = Ec[-1] - Ec[0]
            for ob in OBS:
                d = npz[f"{ob}_diag_central"]; c3 = s["samples"][smp]["C3"][ob]
                r = {"L": L, "sample": smp, "obs": ob, "D": int(s["samples"][smp]["D"]), "Nc": len(Ec),
                     "mean_spacing": c3["mean_spacing"], "Sigma_d_nn": sigma_nn(d)}
                for den in (20, 40, 80):
                    r[f"Sigma_d_rm{den}"] = float((d - running_mean(Ec, d, rng / den)).std())
                for key, tag in (("w0.05", "w005"), ("w20sp", "w20sp")):
                    od2 = c3[f"Sigma_od2_{key}"]
                    r[f"Sigma_od2_{tag}"] = od2; r[f"npairs_{tag}"] = c3[f"npairs_{key}"]; r[f"kurtosis_{tag}"] = c3[f"kurtosis_{key}"]
                    dv = (lambda x: x / od2 if od2 > 0 else float("nan"))
                    r[f"ratio_nn_{tag}"] = dv(r["Sigma_d_nn"] ** 2)
                    for den in (20, 40, 80):
                        r[f"ratio_rm{den}_{tag}"] = dv(r[f"Sigma_d_rm{den}"] ** 2)
                rows.append(r)
    return rows


def gammas(rows):
    out = {}
    for ob in OBS:
        for name, smps in (("pooled_ABC", ("A", "B", "C")), ("A_only", ("A",))):
            sel = [r for r in rows if r["obs"] == ob and r["sample"] in smps and r["L"] >= LMIN_FIT]
            if len(sel) < 2:
                continue
            D = np.array([r["D"] for r in sel], float); S = np.array([r["Sigma_d_nn"] for r in sel])
            p = np.polyfit(np.log(D), np.log(S), 1)
            out[f"{ob}_{name}"] = {"gamma": float(-p[0]), "prefactor": float(np.exp(p[1])), "npoints": len(sel), "Lmin": LMIN_FIT,
                                   "Lmax": max(r["L"] for r in sel)}
    return out


def main():
    rows = compute(); g = gammas(rows)
    json.dump({"rows": rows, "gamma": g, "definition": __doc__}, open(OUT_DIR / "typeIII_paper_numbers.json", "w"), indent=1)
    md = ["# C3 numbers for the paper (clean chain, uniform couplings (1,1,1/2))", "",
          "Sigma_d(nn) = sqrt(var(diff O_nn)/2) over the central 50%. Ratios are Sigma_d^2 / Sigma_od^2 with Sigma_od^2 at omega<0.05 (a) and omega<20 spacings (b).", "",
          "| L | sample | obs | D | Sigma_d(nn) | Sigma_d(rm/20) | rm/40 | rm/80 | ratio nn (a) | ratio nn (b) | ratio rm/20 (a) | rm/80 (a) | kurt (a) | npairs (a) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['L']} | {r['sample']} | {r['obs']} | {r['D']} | {r['Sigma_d_nn']:.3e} | {r['Sigma_d_rm20']:.3e} | {r['Sigma_d_rm40']:.3e} | {r['Sigma_d_rm80']:.3e} | "
                  f"{r['ratio_nn_w005']:.3f} | {r['ratio_nn_w20sp']:.3f} | {r['ratio_rm20_w005']:.3f} | {r['ratio_rm80_w005']:.3f} | {r['kurtosis_w005']:.2f} | {r['npairs_w005']} |")
    md += ["", f"## Fitted exponent gamma, Sigma_d(nn) ~ D^(-gamma), L >= {LMIN_FIT}", "", "| observable | samples | gamma | points | Lmax |", "|---|---|---|---|---|"]
    for k, v in g.items():
        ob, nm = k.split("_", 1)
        md.append(f"| {ob} | {nm} | {v['gamma']:.3f} | {v['npoints']} | {v['Lmax']} |")
    (OUT_DIR / "typeIII_paper_numbers.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
