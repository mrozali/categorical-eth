"""
Plateau of the string-dressed O_x autocorrelation function against that of the neutral O (note and caption of the naive-frame figure),
and Z_1 plateau x block dimension.

How the pipeline computes the O_x plateau (typeIII_clean_analysis.naive_frame, sample A, O = Z_j Z_{j+2}, j odd):
  window = central 50% of the block spectrum, cs = central(E) = slice(int(n/4), int(3n/4)), Nw states;
  Ox[n,m] = <-,n|O_x|+,m> = sum_r U_rn zz_r U_rm = (O_M)_nm  (W_n = c U_n absorbed: the c(r)^2 = 1),
  F3_plateau_Ox = mean_{n in window} Ox[n,n]^2   (no further normalisation),
  C_Ox(t) = (1/Nw) sum_{n in window} sum_m Ox[n,m]^2 cos((E_n-E_m) t)   on TGRID, C_Ox(0) = F3_C0_Ox.
Neutral O in the same block: C_O(t) has the same formula with <+,n|O|+,m> = the same matrix (O_M)_nm, so its plateau is mean_window (O_nn)^2.
Parts:  A  stored arrays (all L): neutral plateau from Onn[cs]^2, O_x plateau from partner_Ox2 and from the summary, difference.
        B  dense recomputation, independent of the stored arrays and of the W=cU shortcut: A and A- blocks diagonalized separately, eigenvectors embedded
           in the full 2^L space, <-,n|eta_c^(e) zz|+,n>^2 and <+,n|zz|+,n>^2 evaluated with the full-space operator (L=12,14,16).
        C  Z_1 plateau x D (stored) and its log-log slope against D.
Usage (repository root): python code/checks/check_typeIII_plateau.py
"""
import json, time
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "typeIII")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
DATA = str(DATA_DIR / 'typeIII')
import numpy as np
from typeIII_clean import *
from typeIII_clean_analysis import central

LS = (12, 14, 16, 18, 20, 22)


def part_A():
    print("=== A. stored arrays (sample A, O = zz, central 50% window)")
    print(f"{'L':>3} {'D':>6} {'Nw':>6} {'plateau O_x (summary)':>22} {'O_x from partner_Ox2':>21} {'neutral mean Onn^2':>19} {'diff (Ox-neutral)':>18} {'rel diff':>9} {'C0(Ox)':>8} {'plateau/C0':>11}")
    for L in LS:
        s = json.load(open(f"{DATA}/results/L{L}_summary.json"))["samples"]["A"]
        z = np.load(f"{DATA}/blocks/L{L}/A.npz")
        E = z["E"]; cs = central(E)
        neu = float((z["Onn"][cs] ** 2).mean())
        ox_arr = float(z["partner_Ox2"].mean()); ox_sum = s["F3"]["F3_plateau_Ox"]
        # variant: neutral plateau from the stored diag_central array of the C3 block (same quantity, other storage)
        neu2 = float((z["zz_diag_central"] ** 2).mean())
        print(f"{L:3d} {s['D']:6d} {len(E[cs]):6d} {ox_sum:22.10e} {ox_arr:21.10e} {neu:19.10e} {ox_sum-neu:18.2e} {(ox_sum-neu)/neu:9.1e} {s['F3']['F3_C0_Ox']:8.4f} {ox_sum/s['F3']['F3_C0_Ox']:11.3e}")
        print(f"      variant: neutral plateau from zz_diag_central^2 = {neu2:.10e} (diff to Ox {ox_sum-neu2:.2e}); Ox_partner array == Onn: max|diff| = {np.abs(z['Ox_partner']-z['Onn']).max():.2e}")
        # late-time value of the stored C_Ox
        t = z["tgrid"]; C = z["C_Ox"]; late = t > 1000
        print(f"      stored C_Ox(t) mean over t in ({t[late][0]:.0f},{t[-1]:.0f}) = {C[late].mean():.4e}  (plateau {ox_sum:.4e}, ratio {C[late].mean()/ox_sum:.3f})")


def neutral_and_Ox_dense(L):
    hJK = HJK_DEFAULT
    BA = Basis(L, 1, 1, 0, +1); BM = Basis(L, 1, -1, 0, +1)
    EA, UA = eigh_dense(H_block_dense(L, BA, hJK), True)
    EM, UM = eigh_dense(H_block_dense(L, BM, hJK), True)
    S = seeds(L); zz = S["zz"][0]; Ox_op = omul(ECT(L), zz)
    XA = BA.embed(UA); XM = BM.embed(UM)
    D = len(EA); cs = central(EA); idx = np.arange(D)[cs]
    neu = np.empty(D); ox = np.empty(D)
    N = 1 << L
    for n in idx:
        u = XA[:, n]; v = XM[:, n]
        neu[n] = u @ apply_terms(L, zz, u)
        ox[n] = v @ apply_terms(L, Ox_op, u)
    # check pairing by energy
    pair_dev = float(np.abs(EA - EM).max())
    # full C(0) for neutral and O_x windows via the full block matrices
    Mn = XA.T @ np.column_stack([apply_terms(L, zz, XA[:, j]) for j in range(D)])   # (O_M)_nm, neutral, all elements
    Mx = XM.T @ np.column_stack([apply_terms(L, Ox_op, XA[:, j]) for j in range(D)])
    C0n = float((Mn[cs] ** 2).sum(1).mean()); C0x = float((Mx[cs] ** 2).sum(1).mean())
    return dict(D=D, Nw=len(idx), neu=float((neu[idx] ** 2).mean()), ox=float((ox[idx] ** 2).mean()), pair_dev=pair_dev,
                C0n=C0n, C0x=C0x, mat_dev=float(np.abs(np.abs(Mn) - np.abs(Mx)).max()))


def part_B():
    print("\n=== B. dense recomputation with full-space operators (independent of stored arrays and of W = c U)")
    print(f"{'L':>3} {'D':>6} {'plateau neutral':>16} {'plateau O_x':>16} {'diff':>10} {'stored O_x plateau':>19} {'C0 neutral':>11} {'C0 O_x':>11} {'max||Mn|-|Mx||':>15} {'E pair dev':>10}")
    for L in (12, 14, 16):
        t0 = time.time(); r = neutral_and_Ox_dense(L)
        stored = json.load(open(f"{DATA}/results/L{L}_summary.json"))["samples"]["A"]["F3"]["F3_plateau_Ox"]
        print(f"{L:3d} {r['D']:6d} {r['neu']:16.10e} {r['ox']:16.10e} {r['ox']-r['neu']:10.1e} {stored:19.10e} {r['C0n']:11.5f} {r['C0x']:11.5f} {r['mat_dev']:15.1e} {r['pair_dev']:10.1e}")


def part_C():
    print("\n=== C. Z_1 plateau (sample A, window-averaged <-,n|Z_1|+,n>^2) times block dimension D")
    rows = []
    for L in LS:
        s = json.load(open(f"{DATA}/results/L{L}_summary.json"))["samples"]["A"]
        z = np.load(f"{DATA}/blocks/L{L}/A.npz")
        p = s["F3"]["F3_plateau_Z1"]; D = s["D"]
        # independent: <-,n|Z1|+,n> = <+,n|eta_c|+,n> = ec_diag?  stored Z1_partner array (all n)
        cs = central(z["E"]); p2 = float((z["Z1_partner"][cs] ** 2).mean())
        rows.append((L, D, p))
        print(f"L={L:2d} D={D:6d} plateau_Z1={p:.5e} (from Z1_partner^2: {p2:.5e})  plateau*D = {p*D:.4f}   plateau*2^(L-2) = {p*2**(L-2):.4f}   D/2^(L-2) = {D/2**(L-2):.4f}")
    r = np.array(rows, float)
    for lo in (12, 14):
        m = r[:, 0] >= lo
        sl_ = np.polyfit(np.log(r[m, 1]), np.log(r[m, 2]), 1)[0]
        print(f"slope d ln(plateau_Z1)/d ln D, L>={lo}: {sl_:.3f}   (1/D would be -1)")
    sl2 = np.polyfit((r[:, 0] - 2) * np.log(2), np.log(r[:, 2]), 1)[0]
    print(f"slope against ln 2^(L-2), L>=12: {sl2:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    part_A(); part_B(); part_C()
    print(f"\ntotal run time {time.time()-t0:.1f} s")
