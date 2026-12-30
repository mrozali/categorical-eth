"""Post-campaign analysis of the Fir twisted L=26 (all 78 blocks) and L=28
(s2 + 2 mirror spot-checks) runs:

  1. pooled r-statistics per sector, central-50% window
     (L=26 sector 1 excludes the self-conjugate blocks m=0, 65 -- the known
      two-parity-superposition pitfall);
  2. chiral-mirror check, ALL 26 pairs at L=26 + the two L=28 spot pairs:
     sigma(2, m) == sigma(3, 5L-m) spectra + |O|^2 summaries;
  3. production-scale Mat_2 check at L=26: twisted s1 block m=5k vs untwisted
     (k, W-) spectra, k=1..12.
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import numpy as np
import glob, os

DATA = str(DATA_DIR / "fibonacci" / "eth_fir_data")

def load_blocks(L):
    out = {}
    for fn in glob.glob(os.path.join(DATA, f"eth_lowmem_tw_L{L}_lam1.25_b*.npz")):
        d = np.load(fn)
        lab = d.files[0].split("|")[0]
        out[lab] = d
    return out

def rstat(E, wfrac=0.5):
    n = len(E)
    lo, hi = int((1 - wfrac) / 2 * n), int((1 + wfrac) / 2 * n)
    s = np.diff(np.sort(E)[lo:hi])
    r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return r

def pooled_r(blocks, labs):
    rs = np.concatenate([rstat(blocks[l][f"{l}|E"]) for l in labs])
    return rs.mean(), rs.std() / np.sqrt(len(rs)), len(rs)

# ---------------------------------------------------------------- 1. <r>
print("=" * 64)
for L in (26, 28):
    B = load_blocks(L)
    fiveL = 5 * L
    labs = sorted(B)
    by_sec = {i: [l for l in labs if l.startswith(f"s{i}")] for i in (1, 2, 3)}
    print(f"L={L}: {len(labs)} blocks "
          f"(s1 {len(by_sec[1])}, s2 {len(by_sec[2])}, s3 {len(by_sec[3])})")
    for i in (1, 2, 3):
        ls = by_sec[i]
        if not ls:
            continue
        if i == 1:   # sector 1 is self-mirror (m and 5L-m both have
            # m mod 5 = 0): drop the self-conjugate m=0,5L/2 (parity
            # superposition) AND keep only m < 5L/2, else the exact P_D K
            # mirror twins double-count -- n inflated x2, s.e.m. understated
            # by sqrt(2) (mean unchanged).
            ls = [l for l in ls if int(l[3:]) not in (0, fiveL // 2)
                  and int(l[3:]) < fiveL // 2]
        m, sem, n = pooled_r(B, ls)
        print(f"  sector {i} ({len(ls)} blocks): <r> = {m:.4f} +- {sem:.4f}  (n={n})")
    # chiral pair = sector 2 ONLY; sector 3 blocks are its exact P_D K mirror
    # copies (isospectral to 6.5e-14), so pooling s2+s3 double-counts.
    if by_sec[2] and L == 26:
        m, sem, n = pooled_r(B, by_sec[2])
        print(f"  chiral pair (s2 only):   <r> = {m:.4f} +- {sem:.4f}  (n={n})")
    print(f"  [GOE 0.5307; L=22 reference: chiral 0.5319(20), s1-resolved 0.5302]")

# ------------------------------------------------------- 2. mirror checks
print("=" * 64)
print("Chiral mirror sigma(2,m) == sigma(3,5L-m):")
for L, pairs in ((26, None), (28, [("s2m2", "s3m138"), ("s2m72", "s3m68")])):
    B = load_blocks(L)
    fiveL = 5 * L
    if pairs is None:      # all pairs present at L=26
        pairs = []
        for l in sorted(B):
            if l.startswith("s2"):
                m = int(l[3:])
                mm = (fiveL - m) % fiveL
                if f"s3m{mm}" in B:
                    pairs.append((l, f"s3m{mm}"))
    worstE = 0.0
    same = {n: 0.0 for n in ("eps", "c2", "j")}
    flip = {n: 0.0 for n in ("eps", "c2", "j")}
    for a, b in pairs:
        # spectra: a set equality, so sorting both sides is the right compare
        dE = np.max(np.abs(np.sort(B[a][f"{a}|E"]) - np.sort(B[b][f"{b}|E"])))
        worstE = max(worstE, dE)
        # diagonals are stored in ENERGY order (index-aligned to |E), so
        # compare index-by-index -- do NOT re-sort: an independent value-sort
        # applies opposite permutations to the sign-flipped current j and
        # destroys the correspondence. same = |da-db| (mirror-even),
        # flip = |da+db| (mirror-odd).
        for name in ("eps", "c2", "j"):
            da, db = B[a][f"{a}|{name}|diag"], B[b][f"{b}|{name}|diag"]
            same[name] = max(same[name], float(np.max(np.abs(da - db))))
            flip[name] = max(flip[name], float(np.max(np.abs(da + db))))
    print(f"  L={L}: {len(pairs)} pairs  max|dE| = {worstE:.2e}")
    for name in ("eps", "c2", "j"):
        parity = "ODD (mirror-antisymmetric)" if flip[name] < same[name] \
            else "EVEN (mirror-symmetric)"
        print(f"    {name:3s}: same|da-db| {same[name]:.2e}  "
              f"flip|da+db| {flip[name]:.2e}  -> {parity}")

# ------------------------------------------- 3. Mat_2: s1 vs untwisted W-
print("=" * 64)
print("Mat_2 at L=26: twisted s1 (m=5k) vs untwisted (k, W-):")
B = load_blocks(26)
U = np.load(os.path.join(DATA, "eth_lowmem_L26_lam1.25.npz"))
worst = 0.0
rows = []
for k in range(1, 13):
    lab_t, lab_u = f"s1m{5*k}", f"k{k}W-"
    Et = np.sort(B[lab_t][f"{lab_t}|E"])
    Eu = np.sort(U[f"{lab_u}|E"])
    if len(Et) != len(Eu):
        rows.append(f"  k={k:2d}: DIM MISMATCH twisted {len(Et)} vs untwisted {len(Eu)}")
        continue
    dE = float(np.max(np.abs(Et - Eu)))
    worst = max(worst, dE)
    rows.append(f"  k={k:2d}: nb={len(Et):5d}  max|dE| = {dE:.2e}")
print("\n".join(rows))
print(f"  WORST over k=1..12: {worst:.2e}"
      f"   ({'EXACT ISOSPECTRALITY CONFIRMED' if worst < 1e-8 else 'CHECK'})")
