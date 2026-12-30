"""Cross-Hilbert ratio_a = F2_u/F2_t: L-extrapolation incl. L=18, and fast
closed-form recognition of the sector-Gram ratios.

F2_u(L,r) is exact by transfer (ov_stage1_untw.F2_transfer); F2_t(L,r) is the
dense stage0 value (L<=16 stage0.json, L=18 stage0_L18.json).  We extrapolate
ratio_a(L, r=2) and the r-plateau in L (Aitken / Richardson) and test -> phi.
Also PSLQ-recognize G0/G2, G0/G3, R_kin in Q(phi^{1/2}).

Run: python tw_ratio_extrap.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys, os, json
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
OVN = str(DATA_DIR / "fibonacci" / "overnight")   # stored overnight data in the data tree
from ov_stage1_untw import F2_transfer

phi = (1 + np.sqrt(5)) / 2


def load_tw():
    ft = {}
    d = json.load(open(f"{OVN}/data/stage0.json"))
    for L in d["tw"]:
        ft[int(L)] = {int(r): v["F2_full"] for r, v in d["tw"][L]["r"].items()}
    d18 = json.load(open(f"{OVN}/data/stage0_L18.json"))
    ft[18] = {int(r): v["F2_full"] for r, v in d18["tw"]["r"].items()}
    return ft


def aitken(seq):
    seq = np.asarray(seq, float)
    out = []
    for i in range(len(seq) - 2):
        d1 = seq[i + 1] - seq[i]
        d2 = seq[i + 2] - seq[i + 1]
        den = d2 - d1
        out.append(seq[i + 2] - d2 * d2 / den if abs(den) > 0 else np.nan)
    return np.array(out)


def main():
    ft = load_tw()
    Ls = sorted(ft)
    print("=== ratio_a(L, r) = F2_u(transfer) / F2_t(dense) ===")
    r2seq, platseq = [], []
    for L in Ls:
        row = {}
        for r in sorted(ft[L]):
            fu = F2_transfer(L, r)
            row[r] = fu / ft[L][r]
        # r=2 and plateau (mean of r=2..floor(L/2)-1, excluding L/2 anomaly)
        rmax = L // 2 - 1
        plat = [row[r] for r in row if 2 <= r <= rmax]
        r2seq.append(row[2])
        platseq.append(np.mean(plat) if plat else row[2])
        print(f"  L={L:>2}: " + " ".join(f"r{r}={row[r]:.5f}" for r in sorted(row))
              + f"   | plateau(r2..{rmax})={platseq[-1]:.5f}")

    print(f"\nphi = {phi:.6f}")
    print("=== r=2 column extrapolation ===")
    print("  L   :", "  ".join(f"{L:>8d}" for L in Ls))
    print("  r2  :", "  ".join(f"{x:.6f}" for x in r2seq))
    ait = aitken(r2seq)
    print("  Aitken:", "  ".join(f"{x:.6f}" for x in ait),
          f"   [-> {ait[-1]:.6f}, phi={phi:.6f}, diff {ait[-1]-phi:+.2e}]")
    ait2 = aitken(ait)
    if len(ait2):
        print("  Aitken^2:", "  ".join(f"{x:.6f}" for x in ait2))

    print("=== plateau column extrapolation ===")
    print("  plat:", "  ".join(f"{x:.6f}" for x in platseq))
    aitp = aitken(platseq)
    print("  Aitken:", "  ".join(f"{x:.6f}" for x in aitp),
          f"   [-> {aitp[-1]:.6f}, diff {aitp[-1]-phi:+.2e}]")

    # geometric-tail fit r2(L) = R + A x^L on last 4 points
    x = np.array(Ls[-4:], float); y = np.array(r2seq[-4:], float)
    d = np.diff(y)
    base = d[1:] / d[:-1]
    print(f"  successive diff ratios (r2): {np.round(base,4)}  "
          f"(x^2 est ~ {base[-1]:.3f}, x ~ {np.sqrt(abs(base[-1])):.3f})")

    # ---- closed-form recognition of the exactly-L-independent constants ----
    print("\n=== closed-form recognition (Q(phi^1/2)) ===")
    mp.mp.dps = 40
    PHI = (1 + mp.sqrt(5)) / 2
    t = mp.sqrt(PHI)
    basis = [mp.mpf(1), t, t ** 2, t ** 3]      # Q(phi^1/2) integral basis
    # recompute the exact constants from the caps (mp)
    from tw_route2_Rkin import eig_projectors, Gamma
    cs = eig_projectors()
    a = {s: sum(abs(cs[s][nu]) ** 2 for nu in (0, 1)) for s in cs}
    b = {s: sum(abs(cs[s][nu]) ** 2 for nu in (0, 1, 2, 3)) - a[s] for s in cs}
    G = {s: a[s] + PHI * b[s] for s in cs}       # G^(s)/Gamma0
    consts = {"R_kin=G2/G3": G[2] / G[3], "G0/G2": G[0] / G[2],
              "G0/G3": G[0] / G[3], "G2/G0": G[2] / G[0]}
    for name, val in consts.items():
        rel = mp.pslq([val] + basis, maxcoeff=10 ** 4, maxsteps=10 ** 5)
        s = "None"
        if rel:
            # val = -(rel1 + rel2 t + rel3 t^2 + rel4 t^3)/rel0
            c0 = rel[0]
            if c0:
                num = "+".join(f"{-rel[i]}*t^{i-1}" for i in range(1, 5))
                s = f"val = ({num})/{c0}   rel={rel}"
            else:
                s = f"rel={rel}"
        print(f"  {name} = {mp.nstr(val,20)}\n      PSLQ: {s}")
    # confirm R_kin guess
    guess = (PHI ** mp.mpf('2.5') + 2 * PHI) / (PHI ** mp.mpf('2.5') + 1)
    print(f"  R_kin - (phi^5/2+2phi)/(phi^5/2+1) = "
          f"{mp.nstr(G[2]/G[3] - guess, 6)}")


if __name__ == "__main__":
    main()
