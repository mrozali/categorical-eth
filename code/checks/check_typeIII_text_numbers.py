"""
check_typeIII_text_numbers.py : numbers behind the type-III sentences of categorical_eth_note.tex (section on the type-III chain) and Table II of categorical_eth_prl.tex.
Reads ONLY the stored DATA_DIR/typeIII/results/*.json and DATA_DIR/typeIII/blocks/L*/*.npz (no diagonalization).  No plots.
Usage (repository root): python code/checks/check_typeIII_text_numbers.py
Sections:  partner eigenvectors and isospectrality | exponents against dim M = 2^(L-2) | thermal-curve differences | factor 1.99 at L = 22 |
           factor 440 of the caption of the naive-frame figure | Table II type-III column | further numbers of the same section of the note
           (variance ratio and kurtosis, gap ratio, smallest gaps, identities).
Each section prints the statement of the paper, the numbers recomputed from the data, and a comparison.
The statements are those of categorical_eth_note.tex (section on the type-III chain) and categorical_eth_prl.tex.
"""
import json
import warnings
import numpy as np

import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "typeIII")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = DATA_DIR / "typeIII"                      # folder holding blocks/ and results/
from typeIII_clean import central, running_mean
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)           # factor 440 at L=12: no pair has |omega| < 0.02, the value is printed as nan,
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning)   # and numpy would print both warnings with a file path

OBS = ("zz", "field", "pair")
LS = (12, 14, 16, 18, 20, 22)
RES = DATA / "results"; DAT = DATA / "blocks"
S = {L: json.load(open(RES / f"L{L}_summary.json")) for L in LS}
PN = json.load(open(RES / "typeIII_paper_numbers.json"))


def npz(L, n):
    p = DAT / f"L{L}" / f"{n}.npz"
    return np.load(p) if p.exists() else None


def sigma_nn(d):
    return float(np.sqrt(np.var(np.diff(d)) / 2.0))


def hdr(t):
    print("\n" + "=" * 110 + f"\n{t}\n" + "=" * 110)


# ---------------------------------------------------------------------------------------------------------------- partner eigenvectors
def t04():
    hdr("partner eigenvectors and isospectrality of the two eta_o blocks")
    print("Paper text: note, type-III section, subsection \"The model and its symmetry\", paragraph \"Spatial symmetries and checks\": the two eta_o blocks at fixed epsilon, k and parity \"are isospectral to 1e-11 or better. At L<=16 their eigenvectors are related by eta_c~ to 1e-12.\"")
    print("stored: results/L*_summary.json['partner_identification'] (A vs A-, k=0 even parity; eigenvectors only for L<=16), plus C2 partner_map")
    print(f"{'L':>3} {'1-|overlap| max (C1_partner_identification_maxdev)':>52} {'max|W - c U| after sign (C1_partner_W_equals_ecU_maxdev)':>58} {'isospec recomputed':>19} {'A min gap':>10} {'C2.partner_map_maxdev':>22}")
    for L in LS:
        pi = S[L].get("partner_identification"); c2 = S[L]["samples"]["A"]["C2"]; mg = S[L]["samples"]["A"]["min_gap"]
        if pi:
            print(f"{L:3d} {pi['C1_partner_identification_maxdev']:52.2e} {pi['C1_partner_W_equals_ecU_maxdev']:58.2e} {pi['isospectral_maxdiff_recomputed']:19.2e} {mg:10.2e} {c2['partner_map_maxdev']:22.2e}")
        else:
            print(f"{L:3d} {'not stored (eigenvectors of A- not computed)':>52} {'':>58} {'':>19} {mg:10.2e} {c2['partner_map_maxdev']:22.2e}")
    w = [S[L]["partner_identification"]["C1_partner_W_equals_ecU_maxdev"] for L in (12, 14, 16)]
    o = [S[L]["partner_identification"]["C1_partner_identification_maxdev"] for L in (12, 14, 16)]
    print(f"max over L<=16: W=ecU measure {max(w):.2e}  (below the stated 1e-12: {max(w) < 1e-12}),   1-overlap measure {max(o):.2e}  (below 1e-12: {max(o) < 1e-12})")
    print("other C2 identities at L<=16 (stored): " + "; ".join(
        f"L={L}: Ox_block_equals_c_zz {S[L]['samples']['A']['C2']['Ox_block_equals_c_zz_maxdev']:.1e}, Z1partner=<etac> {S[L]['samples']['A']['C2']['C2_Z1_partner_equals_etac_diag_maxdev']:.1e}" for L in (12, 14, 16)))
    print("isospectrality_maxdiff_max: " + ", ".join(f"L={L}: {S[L]['isospectrality_maxdiff_max']:.2e}" for L in LS)
          + f"   (largest {max(S[L]['isospectrality_maxdiff_max'] for L in LS):.2e}, stated 1e-11 or better: {max(S[L]['isospectrality_maxdiff_max'] for L in LS) < 1e-11})")


# ---------------------------------------------------------------------------------------------------------------- exponents
def fit(Ls, vals):
    x = (np.array(Ls, float) - 2) * np.log(2.0); y = np.log(np.array(vals))
    return float(-np.polyfit(x, y, 1)[0])


def t08():
    hdr("width of the diagonal scatter ~ (dim M)^-gamma, dim M = 2^(L-2), L = 14..22 (Sigma_d = nearest-neighbour estimator, central 50%)")
    print("Paper text: note, type-III section, subsection \"The categorical ETH in the twisted sector\": for the zz term the width \"falls as (dim M)^-0.48 over L=14 to 22\", and as (dim M)^-0.49 and (dim M)^-0.50 for the field and the pair term (block A, k=0 even parity). Letter, same subsection of the type-III section (\"Tying it together\"): (dim M)^-0.48. Table II, type-III column: 0.46--0.50, over the three blocks and the three observables.")
    sig = {}   # (L, blk, ob) -> Sigma_d_nn recomputed from data
    for L in LS:
        for b in ("A", "B", "C"):
            z = npz(L, b)
            if z is None or L < 14 and False:
                continue
            for ob in OBS:
                sig[(L, b, ob)] = sigma_nn(z[f"{ob}_diag_central"])
    rows = {(r["L"], r["sample"], r["obs"]): r for r in PN["rows"]}
    dev = max(abs(sig[k] / rows[k]["Sigma_d_nn"] - 1) for k in rows)
    print(f"recomputed Sigma_d_nn from data npz vs typeIII_paper_numbers.json rows: max rel. difference {dev:.1e}")
    print("\nSigma_d (nn) per L, block, observable   [dim M = 2^(L-2), D = block dimension]")
    print(f"{'L':>3} {'blk':>3} {'D':>6} {'dimM':>8} " + " ".join(f"{o:>12}" for o in OBS))
    for L in LS:
        if L < 14: continue
        for b in ("A", "B", "C"):
            if (L, b, "zz") in sig:
                print(f"{L:3d} {b:>3} {S[L]['samples'][b]['D']:6d} {2**(L-2):8d} " + " ".join(f"{sig[(L,b,o)]:12.5e}" for o in OBS))
    print("\nexponent gamma_M from ln Sigma_d vs ln dim M (least squares), L=14..22")
    print(f"{'observable':>10} | {'A alone (5 pts)':>16} {'B alone (5)':>12} {'C alone (3)':>12} | {'pooled A,B,C (13 pts, one line)':>32} {'pooled, per-block intercepts':>29} | {'A,B (10 pts)':>12}")
    for ob in OBS:
        def ptsof(bs, Lmin=14):
            P = [(L, sig[(L, b, ob)], b) for L in LS for b in bs if L >= Lmin and (L, b, ob) in sig]
            return P
        gA = fit(*zip(*[(p[0], p[1]) for p in ptsof("A")]))
        gB = fit(*zip(*[(p[0], p[1]) for p in ptsof("B")]))
        gC = fit(*zip(*[(p[0], p[1]) for p in ptsof("C")]))
        P = ptsof("ABC"); gP = fit([p[0] for p in P], [p[1] for p in P])
        # per-block intercepts, common slope
        x = np.array([(p[0] - 2) * np.log(2.0) for p in P]); y = np.log([p[1] for p in P])
        X = np.column_stack([x] + [np.array([1.0 if p[2] == b else 0.0 for p in P]) for b in "ABC"])
        gI = -np.linalg.lstsq(X, y, rcond=None)[0][0]
        P2 = ptsof("AB"); gAB = fit([p[0] for p in P2], [p[1] for p in P2])
        print(f"{ob:>10} | {gA:16.4f} {gB:12.4f} {gC:12.4f} | {gP:32.4f} {gI:29.4f} | {gAB:12.4f}")
    print("\nfor comparison: stored exponents against the BLOCK dimension D (results/typeIII_paper_numbers.json['gamma'], fit over L>=14):")
    for k, v in PN["gamma"].items():
        print(f"   {k:>18}: gamma_D = {v['gamma']:.4f}  ({v['npoints']} points, Lmax {v['Lmax']})")
    print("recomputed gamma_D (ln Sigma_d vs ln D, same points):")
    for ob in OBS:
        for nm, bs in (("A_only", "A"), ("pooled_ABC", "ABC")):
            P = [(S[L]['samples'][b]['D'], sig[(L, b, ob)]) for L in LS for b in bs if L >= 14 and (L, b, ob) in sig]
            g = -np.polyfit(np.log([p[0] for p in P]), np.log([p[1] for p in P]), 1)[0]
            print(f"   {ob+'_'+nm:>18}: {g:.4f}")
    print("Comparison: block A alone gives " + ", ".join(f"{ob} {fit(*zip(*[(L, sig[(L, 'A', ob)]) for L in LS if L >= 14])):.2f}" for ob in OBS)
          + " (stated 0.48, 0.49, 0.50). Over the blocks A, B, C and the three observables the single-block fits give "
          + f"{min(fit(*zip(*[(L, sig[(L, b, ob)]) for L in LS if L >= 14 and (L, b, ob) in sig])) for ob in OBS for b in 'ABC'):.2f}--"
          + f"{max(fit(*zip(*[(L, sig[(L, b, ob)]) for L in LS if L >= 14 and (L, b, ob) in sig])) for ob in OBS for b in 'ABC'):.2f} (Table II: 0.46--0.50).")
    print("Local slopes (A alone, successive L):")
    for ob in OBS:
        Ls = [L for L in LS if L >= 14]
        print(f"   {ob:>6}: " + ", ".join(f"{Ls[i]}->{Ls[i+1]}: {fit([Ls[i], Ls[i+1]], [sig[(Ls[i],'A',ob)], sig[(Ls[i+1],'A',ob)]]):.3f}" for i in range(len(Ls) - 1)))


# ---------------------------------------------------------------------------------------------------------------- thermal curves
def t13():
    hdr("running-mean thermal curves of the even-parity blocks eps=+1 (A: k=0) and eps=-1 (C: k=pi)")
    print("Paper text: note, type-III section, subsection \"The categorical ETH in the twisted sector\": the running means of the three observables in the two even-parity blocks \"differ by at most 1.3e-3 at L=22, down from 4e-2 at L=14 and 7e-3 at L=18, while the curves themselves vary by 0.12--0.30 across the window\". Letter Table II, type-III column, last row: <= 1.3e-3.")
    print("curves: stored <ob>_runmean_central vs Ec_central (Gaussian running mean of the diagonal elements, width = range/20, central 50% of each block spectrum).")
    print("Interpolation: C curve linearly interpolated onto the A energies (np.interp), compared on the common energy range of the two windows.")
    print("Variants: (v1) all A energies inside the common range, (v2) additionally excluding one running-mean width (range_A/20) from each end of the common range,")
    print("          (v3) A interpolated onto the C energies, v1 range, (v4) rms of v1.  'curve range' = max-min of the A curve over its full window / over the common range.")
    print(f"{'L':>3} {'obs':>6} {'v1 max|A-C|':>12} {'v2 trimmed':>11} {'v3 C-grid':>10} {'v4 rms(v1)':>11} {'A curve range':>14} {'C curve range':>14} {'A range, common':>16} {'common window':>22} {'A window':>20} {'C window':>20}")
    out = {}
    for L in (14, 18, 22):
        A = npz(L, "A"); C = npz(L, "C")
        for ob in OBS:
            Ea, ra = A["Ec_central"], A[f"{ob}_runmean_central"]; Ex, rx = C["Ec_central"], C[f"{ob}_runmean_central"]
            lo, hi = max(Ea[0], Ex[0]), min(Ea[-1], Ex[-1])
            m = (Ea >= lo) & (Ea <= hi); d = ra[m] - np.interp(Ea[m], Ex, rx)
            w = (Ea[-1] - Ea[0]) / 20.0; m2 = (Ea > lo + w) & (Ea < hi - w); d2 = ra[m2] - np.interp(Ea[m2], Ex, rx)
            m3 = (Ex >= lo) & (Ex <= hi); d3 = rx[m3] - np.interp(Ex[m3], Ea, ra)
            out[(L, ob)] = (np.abs(d).max(), np.abs(d2).max())
            print(f"{L:3d} {ob:>6} {np.abs(d).max():12.2e} {np.abs(d2).max():11.2e} {np.abs(d3).max():10.2e} {np.sqrt((d**2).mean()):11.2e} {np.ptp(ra):14.4f} {np.ptp(rx):14.4f} {np.ptp(ra[m]):16.4f} "
                  f"[{lo:8.3f},{hi:8.3f}]  [{Ea[0]:7.3f},{Ea[-1]:7.3f}]  [{Ex[0]:7.3f},{Ex[-1]:7.3f}]")
    for L in (14, 18, 22):
        print(f"L={L}: largest difference over the three observables: v1 {max(out[(L,o)][0] for o in OBS):.2e}, v2 {max(out[(L,o)][1] for o in OBS):.2e}")
    print("Comparison: largest difference " + ", ".join(f"{max(out[(L, o)][0] for o in OBS):.1e} (L={L}, stated {st})" for L, st in ((22, "1.3e-3"), (18, "7e-3"), (14, "4e-2"))) + ". The A curve varies by " + "--".join(f"{f(np.ptp(npz(22, 'A')[o + '_runmean_central']) for o in OBS):.2f}" for f in (min, max)) + " across the window at L=22 (stated 0.12--0.30).")
    print("For orientation, eps=+1 odd-parity block B (stored too) vs A at the same L (not in the text): " + "; ".join(
        f"L={L}: " + ", ".join(f"{o} {np.abs(npz(L,'A')[o+'_runmean_central'] - np.interp(npz(L,'A')['Ec_central'], npz(L,'B')['Ec_central'], npz(L,'B')[o+'_runmean_central']))[(npz(L,'A')['Ec_central']>=npz(L,'B')['Ec_central'][0])&(npz(L,'A')['Ec_central']<=npz(L,'B')['Ec_central'][-1])].max():.1e}" for o in OBS) for L in (14, 18, 22)))


# ---------------------------------------------------------------------------------------------------------------- factor 1.99
def t16():
    hdr("average of the eta_c diagonal over the k=0 even block against 2^(1-L/2)")
    print("Paper text: note, type-III section, subsection \"The categorical ETH in the twisted sector\", paragraph \"Local charged operators\": over the block with k=0 and even parity the average is \"close to twice this value, 1.99 x 2^(1-L/2) at L=22\".")
    print("stored (samples.A.C2): etac_block_trace_over_D = mean over the orbit basis of eta_c = Tr(Q^T eta_c Q)/D;  prediction 2^(1-L/2) is the full-charge-block trace scale")
    print(f"{'L':>3} {'D':>6} {'etac trace/D':>13} {'2^(1-L/2)':>11} {'ratio':>8} | {'mean_n <n|etac|n> (ec_diag, all)':>34} {'ratio':>8} | {'central-50% mean':>17} {'ratio':>8} {'std':>9}")
    for L in LS:
        c2 = S[L]["samples"]["A"]["C2"]; z = npz(L, "A"); pred = 2.0 ** (1 - L / 2)
        t = c2["etac_block_trace_over_D"]; ec = float(z["ec_diag"].mean()); cm = c2["C2_etac_diag_mean_central"]
        print(f"{L:3d} {S[L]['samples']['A']['D']:6d} {t:13.5e} {pred:11.5e} {t/pred:8.4f} | {ec:34.5e} {ec/pred:8.4f} | {cm:17.5e} {cm/pred:8.3f} {c2['C2_etac_diag_std_central']:9.2e}")
    print(f"Comparison: ratio at L=22 {S[22]['samples']['A']['C2']['etac_block_trace_over_D'] / 2.0 ** (1 - 22 / 2):.3f} (stated 1.99).")


# ---------------------------------------------------------------------------------------------------------------- factor 440
def t14():
    hdr("partner weight of O_x against its off-diagonal weight at small omega")
    print("Paper text: note, type-III section, subsection \"The categorical ETH in the twisted sector\", caption of the naive-frame figure: the partner weight of O_x is \"440 times its off-diagonal weight at small omega for L=22, while that of Z_1 is twice its off-diagonal weight\".")
    print("stored: samples.A.F3.F3_partner_Ox2_over_small_omega_Ox2 = mean_window (O_nn)^2 / mean over sampled pairs with |omega|<0.05 of |(O_M)_nm|^2 ; arrays partner_Ox2, sub_Ox2, sub_omega in data/L*/A.npz")
    print(f"{'L':>3} {'stored ratio':>13} {'recomputed (|w|<0.05)':>22} {'|w|<0.02':>9} {'|w|<0.1':>8} {'#pairs<0.05':>12} {'Z1 stored':>10} {'Z1 recomputed':>14}")
    for L in LS:
        F = S[L]["samples"]["A"]["F3"]; z = npz(L, "A")
        def rr(a, b, w):
            sel = np.abs(z["sub_omega"]) < w
            return z[a].mean() / z[b][sel].mean(), int(sel.sum())
        r05, n05 = rr("partner_Ox2", "sub_Ox2", 0.05); r02, _ = rr("partner_Ox2", "sub_Ox2", 0.02); r1, _ = rr("partner_Ox2", "sub_Ox2", 0.1)
        z1, _ = rr("partner_Z12", "sub_Z12", 0.05)
        print(f"{L:3d} {F['F3_partner_Ox2_over_small_omega_Ox2']:13.2f} {r05:22.2f} {r02:9.1f} {r1:8.1f} {n05:12d} {F['F3_partner_Z12_over_small_omega_Z12']:10.3f} {z1:14.3f}")
    print(f"Comparison at L=22: O_x {S[22]['samples']['A']['F3']['F3_partner_Ox2_over_small_omega_Ox2']:.1f} (stated 440), Z_1 {S[22]['samples']['A']['F3']['F3_partner_Z12_over_small_omega_Z12']:.2f} (stated twice).")


# ---------------------------------------------------------------------------------------------------------------- Table II
def table2():
    hdr("Letter Table II, type-III column (largest sizes), with the entry of the table after each quantity")
    Lmax = max(LS); s = S[Lmax]
    print(f"largest L stored: {Lmax} (Table II: 22)")
    print("blocks at L=22:  " + "; ".join(f"{n}: D={v['D']}" for n, v in s["samples"].items()) + f"   largest D = {max(v['D'] for v in s['samples'].values())} (Table II: 4.8e4)")
    print("\n<r> at L=22 (GOE 0.5307):")
    for n in ("A", "B", "C"):
        v = s["samples"][n]; print(f"   {n}: r50 (central 50%) = {v['r50']:.4f}, r80 = {v['r80']:.4f}")
    r50 = [s["samples"][n]["r50"] for n in "ABC"]; r80 = [s["samples"][n]["r80"] for n in "ABC"]
    print(f"   range r50 {min(r50):.4f}-{max(r50):.4f}, r80 {min(r80):.4f}-{max(r80):.4f}  (Table II: 0.530--0.531)")
    for L in (18, 20):
        rr = [b["r50"] for b in S[L]["blocks"].values()]; print(f"   L={L}: all {len(rr)} blocks r50 {min(rr):.4f}-{max(rr):.4f} (note: 0.522--0.537 \"in every block at L=18 and 20\")")
    # exponent
    print("\nSigma_d exponent against ln dim M (L=14-22), see the section on the exponents above (Table II: 0.46--0.50 over blocks and observables).  A alone / pooled:")
    for ob in OBS:
        P = [(r["L"], r["Sigma_d_nn"]) for r in PN["rows"] if r["obs"] == ob and r["sample"] == "A" and r["L"] >= 14]
        Q = [(r["L"], r["Sigma_d_nn"]) for r in PN["rows"] if r["obs"] == ob and r["L"] >= 14]
        print(f"   {ob:>6}: A alone {fit(*zip(*P)):.4f}   pooled A,B,C {fit(*zip(*Q)):.4f}")
    # variance ratio
    print("\nvariance ratio Sigma_d^2/Sigma_od^2 at L=22 (Sigma_od2 stored in summaries, omega<0.05; Sigma_d = nn estimator recomputed from data):")
    vals = {"w0.05": [], "w0.2": [], "w20sp": []}
    for n in ("A", "B", "C"):
        z = npz(22, n)
        for ob in OBS:
            sd2 = sigma_nn(z[f"{ob}_diag_central"]) ** 2; c3 = s["samples"][n]["C3"][ob]
            row = {k: sd2 / c3[f"Sigma_od2_{k}"] for k in vals}
            for k in vals: vals[k].append(row[k])
            print(f"   {n} {ob:>6}: ratio(w<0.05) {row['w0.05']:.3f}  (w<0.2) {row['w0.2']:.3f}  (w<20 spacings) {row['w20sp']:.3f}   kurtosis(w<0.05) {c3['kurtosis_w0.05']:.3f}")
    for k, v in vals.items(): print(f"   range ({k}): {min(v):.3f}-{max(v):.3f}")
    print("   Table II: 1.97--2.04 (omega<0.05).")
    # Gamma
    print("\nGamma_O (mean |O_mn| magnitude ratio) at L=22, from results/gamma/gamma_L22_{A,B,C}.json (GOE pi/2 = 1.5708):")
    gs = {"w0.05": [], "w0.2": [], "w20sp": []}
    for n in ("A", "B", "C"):
        g = json.load(open(RES / "gamma" / f"gamma_L22_{n}.json"))
        for ob in OBS:
            cu = g["obs"][ob]["cumulative"]
            for k in gs: gs[k].append(cu[k]["Gamma"])
            print(f"   {n} {ob:>6}: " + "  ".join(f"{k}: {cu[k]['Gamma']:.4f}" for k in gs))
    for k, v in gs.items(): print(f"   range ({k}): {min(v):.4f}-{max(v):.4f}")
    print("   Table II: 1.57. Note, type-III section: 1.572--1.574 (|omega|<0.05).")
    # z excess
    print("\nmax|z| - sqrt(2 ln N) at L=22 (rare-eigenstate scan stored in C3):")
    ex = []
    for n in ("A", "B", "C"):
        for ob in OBS:
            c3 = s["samples"][n]["C3"][ob]; e = c3["rare_max_z"] - c3["rare_gauss_expect_sqrt2lnN"]; ex.append(e)
            print(f"   {n} {ob:>6}: max|z| {c3['rare_max_z']:.3f}, sqrt(2 ln N) {c3['rare_gauss_expect_sqrt2lnN']:.3f}, excess {e:+.3f}")
    print(f"   largest excess {max(ex):+.3f}, number with positive excess {sum(e > 0 for e in ex)} of {len(ex)}   (Table II: <= 0.5, note: exceeded in two of the nine combinations)")
    print("   other L (largest excess): " + ", ".join(f"L={L}: " + f"{max(v['C3'][o]['rare_max_z'] - v['C3'][o]['rare_gauss_expect_sqrt2lnN'] for v in [S[L]['samples'][n] for n in 'ABC' if n in S[L]['samples']] for o in OBS):+.3f}" for L in (14, 16, 18, 20)))
    print("\nspread of thermal curves: largest |A-C| at L=22 (variants v1 and v2 of the thermal-curve section above): " + ", ".join(
        f"{ob} {np.abs(npz(22,'A')[ob+'_runmean_central'][(npz(22,'A')['Ec_central']>=max(npz(22,'A')['Ec_central'][0],npz(22,'C')['Ec_central'][0]))&(npz(22,'A')['Ec_central']<=min(npz(22,'A')['Ec_central'][-1],npz(22,'C')['Ec_central'][-1]))] - np.interp(npz(22,'A')['Ec_central'][(npz(22,'A')['Ec_central']>=max(npz(22,'A')['Ec_central'][0],npz(22,'C')['Ec_central'][0]))&(npz(22,'A')['Ec_central']<=min(npz(22,'A')['Ec_central'][-1],npz(22,'C')['Ec_central'][-1]))], npz(22,'C')['Ec_central'], npz(22,'C')[ob+'_runmean_central'])).max():.2e}" for ob in OBS) + "   (Table II: <= 1.3e-3)")


# ---------------------------------------------------------------------------------------------------------------- other
def others():
    hdr("Further numbers of the type-III section of the note (stored values, recomputed from the data where cheap)")
    print("Paper text: note, type-III section, subsection \"The categorical ETH in the twisted sector\": at L=22 the variance ratios of the three observables in block A are 2.00, 2.00 and 2.02, the kurtosis 3.01--3.03, over the three blocks the ratios lie at 1.97--2.04, the ratio of the field term at L=20 is 2.4, the envelope sqrt(2 ln N) is 4.49, the mean gap ratio lies at 0.530--0.531 at L=22.")
    r22 = [r for r in PN["rows"] if r["L"] == 22]
    print("variance ratio, L=22 block A (zz, field, pair) [typeIII_paper_numbers.json ratio_nn_w005]: " + ", ".join(f"{r['ratio_nn_w005']:.3f}" for r in r22 if r["sample"] == "A") + "   (note: 2.00, 2.00, 2.02)")
    print(f"all of A, B, C x 3 obs: ratio {min(r['ratio_nn_w005'] for r in r22):.3f}-{max(r['ratio_nn_w005'] for r in r22):.3f}, kurtosis {min(r['kurtosis_w005'] for r in r22):.3f}-{max(r['kurtosis_w005'] for r in r22):.3f}; block A kurtosis "
          + ", ".join(f"{r['kurtosis_w005']:.3f}" for r in r22 if r['sample'] == 'A') + "   (note: 1.97--2.04, 3.01--3.03, Letter: 3.01 for zz)")
    print("running-mean width range/20 at L=20 (ratio_rm20_w005, stored rows): " + ", ".join(f"{r['sample']} {r['obs']} {r['ratio_rm20_w005']:.3f}" for r in PN['rows'] if r['L'] == 20) + "   (note: 2.4 for the field term)")
    for n in ("A", "B"):
        z = npz(20, n); Ec = z["Ec_central"]; d = z["field_diag_central"]; rng = Ec[-1] - Ec[0]
        rm = running_mean(Ec, d, rng / 20.0); od2 = S[20]["samples"][n]["C3"]["field"]["Sigma_od2_w0.05"]
        print(f"   recomputed from data, L=20 {n} field: (d - runmean(range/20)).var / Sigma_od2 = {(d-rm).var()/od2:.3f}")
    print("gap ratio L=22 r50: " + ", ".join(f"{n} {S[22]['samples'][n]['r50']:.4f}" for n in 'ABC') + " (note: 0.530--0.531, GOE 0.5307)")
    print(f"no degenerate level: total_in_block_degeneracies per L: " + ", ".join(f"L={L}: {S[L]['total_in_block_degeneracies']}" for L in LS) +
          "; min gaps (samples) at L=22: " + ", ".join(f"{n} {S[22]['samples'][n]['min_gap']:.1e}" for n in S[22]['samples']))
    print("sqrt(2 ln N) at L=22 (N = central window): " + ", ".join(f"{n} {S[22]['samples'][n]['C3']['zz']['rare_gauss_expect_sqrt2lnN']:.3f} (N={S[22]['samples'][n]['C3']['zz']['Nc']})" for n in 'ABC') + " (note: 4.49)")
    print("dim M = 2^(L-2) at L=22 = %d; 2^(1-L/2) = %.4e; pi/2 = %.4f" % (2 ** 20, 2.0 ** (-10), np.pi / 2))
    print("identities at L=22: " + ", ".join(f"{k} {v:.1e}" for k, v in S[22]["identities"].items() if k.startswith(("C1_comm", "C1_anticomm")) and isinstance(v, float)))


if __name__ == "__main__":
    t04(); t08(); t13(); t16(); t14(); table2(); others()
