"""
Step-3 finite-size study at L = 20: the three flagged quantities of the
boundary-changing / endpoint-multiplet program (the note, supplementary/note/categorical_eth_note.tex).

  (1) chirality ratio of bare-seam defect creation, vacuum source:
      strength(W+ -> 2)/strength(W+ -> 3) at L = 16, 18, 20 with
      jackknife-over-k errors, then 1/L vs 1/L^2 extrapolation
      (phi = 1.618... vs 3/2 discrimination);
  (2) pencil tiers at L = 20 (untwisted eth_string_multiplets pipeline,
      r = 5, 6): three-mode suppressed tier vs 1/(2 phi) = 0.309,
      ten-mode cluster vs 1, top-mode drift;
  (3) W+ channels at L = 20 (source blocks ~209 states): per-block
      Gamma; and the source-momentum form factor of the W- -> chiral
      strength (period-L/2 candidate structure seen at L = 16).

The boundary pipeline reuses eth_boundary_ops UNCHANGED (untwisted
bases, insertion family, graded averages, window, estimators, gates)
but streams the twisted side one momentum block at a time (dim 24476
at L = 20; one Z_{5L} character sweep per sector, 20 accumulators),
so the full set of twisted eigenbases is never in memory.  Per-source-k
strength and Gamma are recorded alongside the pooled quantities; the
pooled estimators are bit-identical in form to eth_boundary_ops.run.
Regression: the smoke14 stage cross-validates streaming against
eth_boundary_ops.run(14) channel by channel; the L = 16, 18 reruns
must reproduce the recorded ratios 1.496 / 1.525 and the pooled
statistics archived in eth_boundary_data.npz.

Stages (each checkpointed to its own npz):
    smoke14                          cross-validation, ~1 min
    boundary16 boundary18 boundary20 -> eth_step3_boundary_L{L}.npz
    multiplets20                     -> eth_step3_multiplets_L20.npz
    analyze                          final tables, trend fits, form factor

Run from fib_chain/:
    python -u eth_step3_L20.py smoke14
    python -u eth_step3_L20.py boundary16 \
        boundary18 boundary20 multiplets20 analyze
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "exploration")
import os
_DD = DATA_DIR / "fibonacci"; _DD.mkdir(parents=True, exist_ok=True)
os.chdir(_DD)   # read and write the stored files of the data tree

from scipy.linalg.blas import zaxpy

import eth_boundary_ops as EBO
from eth_boundary_ops import (TYPES, SECTOR_CLASS, LAMBDA,
                              untwisted_blocks_full, insertion_family,
                              graded_averages, gate)
import eth_string_multiplets as ESM
from eth_string_multiplets import win
from twisted_sparse_stats import build_sparse
from fib_syk_lib import fib, phi

SECTOR_OF = {0: 1, 2: 2, 3: 3}          # m mod 5 -> twisted sector


def _axpy(a, x, y):
    """y += a*x in place (BLAS, no temporaries), with a safe fallback."""
    yr = zaxpy(x.reshape(-1), y.reshape(-1), a=a)
    if not np.shares_memory(yr, y):
        y += a * x


# --------------------------------------------------------------- boundary

def boundary_stream(L, seed=5):
    """eth_boundary_ops.run(L) with a streamed twisted side and per-k
    (source momentum) resolved channel data.  Returns (results, extras)."""
    print(f"\n=== boundary-changing operators (streaming), L = {L} ===")
    t0 = time.time()
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, H_t = build_sparse(L, LAMBDA)
    fiveL = 5 * L
    print(f"  bases built: untw dim {ch_u.D}, tw dim {ch_t.D} "
          f"({time.time()-t0:.0f}s)")
    fam = insertion_family(L, ch_u, ch_t)
    Dbare = sum(fam.values())

    # gate (i): bulk intertwining (identical to eth_boundary_ops.run)
    worst = 0.0
    for j in (2, 3, L // 2, L - 2):
        diff = (ch_t.e(j) @ Dbare) - (Dbare @ ch_u.e(j - 1))
        worst = max(worst, sp.linalg.norm(diff) / sp.linalg.norm(Dbare))
    gate("bulk intertwining P^tw_j D = D P^u_{j-1}", worst)

    # graded averages, all 5 spin classes, per family member (reused as is)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L) for mu in fam}
    print(f"  graded averages done ({time.time()-t0:.0f}s); "
          f"nnz(mu=0, s=0) = {Og[0][0].nnz}")

    # gate (ii): empty spin classes
    for s_empty in (1, 4):
        worst = max(sp.linalg.norm(Og[mu][s_empty]) for mu in fam)
        gate(f"empty spin class s = {s_empty} (no such anyon in Z(Fib))",
             worst, tol=1e-9)
    for mu in fam:                       # free what the gates no longer need
        del Og[mu][1], Og[mu][4]
    OgH = {(mu, sc): Og[mu][sc].getH().tocsr()
           for mu in fam for sc in (0, 2, 3)}

    # gate (iii) sources (identical construction to eth_boundary_ops.run)
    rng2 = np.random.default_rng(2)
    Z3 = rng2.standard_normal((ch_u.D, 3))
    OZ = {sc: np.asarray(Og[3][sc] @ Z3) for sc in (0, 2, 3)}
    nOZ = {sc: np.linalg.norm(OZ[sc]) for sc in OZ}
    leak2 = {(i2, j): 0.0 for i2 in SECTOR_CLASS for j in SECTOR_CLASS
             if i2 != j}

    rng = np.random.default_rng(seed)
    ks = sorted(ublocks)
    chan = {(i, w): {"Ms": {mu: {} for mu in fam}, "om": {},
                     "rho_u": {}, "rho_t": {}}
            for i in SECTOR_CLASS for w in ("p", "m")}
    nb_tot = 0
    pair_rows, pair_k = {}, {}

    for cls in (0, 2, 3):
        i = SECTOR_OF[cls]
        ms = [m for m in range(fiveL) if m % 5 == cls]
        n_target = (fib(L + 1) if i == 1 else fib(L)) // L
        ncols = n_target + 25
        Zb = (rng.standard_normal((ch_t.D, ncols))
              + 1j * rng.standard_normal((ch_t.D, ncols)))
        accs = {m: np.zeros_like(Zb) for m in ms}
        cur = Zb
        tS = time.time()
        for n in range(fiveL):
            for m in ms:
                _axpy(np.exp(-2j * np.pi * m * n / fiveL), cur, accs[m])
            if n < fiveL - 1:
                cur = T_t @ cur
        del Zb, cur
        print(f"  sector ({i}): character sweep done ({time.time()-tS:.0f}s)")
        for m in ms:
            acc = accs.pop(m)
            U0, sv, _ = np.linalg.svd(acc, full_matrices=False)
            del acc
            nb = int(np.sum(sv > 1e-7 * sv[0]))
            Q = np.ascontiguousarray(U0[:, :nb])
            del U0
            nb_tot += nb
            Hb = Q.conj().T @ (H_t @ Q)
            Et, Ue = la.eigh(0.5 * (Hb + Hb.conj().T))
            for sc2 in (0, 2, 3):                    # gate (iii) accumulation
                if SECTOR_OF[sc2] != i:
                    leak2[(SECTOR_OF[sc2], i)] += \
                        np.linalg.norm(Q.conj().T @ OZ[sc2]) ** 2
            Ct = {mu: np.ascontiguousarray((OgH[(mu, cls)] @ Q).conj().T)
                  for mu in fam}
            Cb = Ct[0] + Ct[1] + Ct[2] + Ct[3]
            row = np.array([np.linalg.norm(Cb @ ublocks[k]["Bm"])
                            for k in ks])
            pair_rows[(i, m)] = row
            kp = (m - cls) // 5                      # slope-5 pairing map
            paired = kp in ublocks
            pair_k[(i, m)] = kp if paired else None
            if paired:
                ub = ublocks[kp]
                lt, ht = win(Et)
                UeW = np.ascontiguousarray(Ue[:, lt:ht])
                rho_t = (ht - lt) / (Et[ht - 1] - Et[lt])
                for wlab in ("p", "m"):
                    Bu, Eu = ub["B" + wlab], ub["E" + wlab]
                    lu, hu = win(Eu)
                    c = chan[(i, wlab)]
                    for mu in fam:
                        M = UeW.conj().T @ (Ct[mu] @ Bu[:, lu:hu])
                        c["Ms"][mu][kp] = M.ravel()
                    c["om"][kp] = np.abs(Et[lt:ht, None]
                                         - Eu[None, lu:hu]).ravel()
                    c["rho_u"][kp] = (hu - lu) / (Eu[hu - 1] - Eu[lu])
                    c["rho_t"][kp] = rho_t
            del Q, Ct, Cb, Ue
        print(f"  sector ({i}): {len(ms)} blocks streamed "
              f"({time.time()-t0:.0f}s)")

    gate("twisted block completeness sum nb = dim",
         float(abs(nb_tot - ch_t.D)), tol=0.5)
    for (i2, j), v in sorted(leak2.items()):
        gate(f"Pi_{j} O_(class {SECTOR_CLASS[i2]}) = 0",
             np.sqrt(v) / nOZ[SECTOR_CLASS[i2]], tol=1e-8)

    # pairing gates: predicted m = 5k + {0,2,3}, unique and exclusive
    scale = {i: max(r.max() for (ii, m), r in pair_rows.items() if ii == i)
             for i in SECTOR_CLASS}
    for (i, m), row in sorted(pair_rows.items()):
        kp = pair_k[(i, m)]
        order = np.argsort(row)[::-1]
        if kp is None:
            if row.max() > 1e-8 * scale[i]:
                EBO.FAILS.append(f"L={L} sector {i} m={m}: unpaired block "
                                 f"not empty ({row.max()/scale[i]:.1e})")
        else:
            if ks[order[0]] != kp:
                EBO.FAILS.append(f"L={L} sector {i} m={m}: argmax k = "
                                 f"{ks[order[0]]} != predicted {kp}")
            if row[order[1]] > 1e-8 * max(row[order[0]], 1e-300):
                EBO.FAILS.append(f"L={L} k={kp} sector {i}: pairing not "
                                 f"unique ({row[order[1]]/row[order[0]]:.1e})")
    print(f"  measured pairing: m = (5 k + off_i) mod {fiveL}, "
          f"off_i = {{1: 0, 2: 2, 3: 3}}, verified over all blocks")

    # channel statistics -- pooled estimators identical to eth_boundary_ops
    print("  --- channels: Gram rank / Gamma / strength (bare insertion) ---")
    results = {}
    for i in SECTOR_CLASS:
        for wlab in ("p", "m"):
            c = chan[(i, wlab)]
            kls = sorted(c["om"])
            Mstack = np.array([np.concatenate([c["Ms"][mu][k] for k in kls])
                               for mu in sorted(fam)])
            G = Mstack.conj() @ Mstack.T / Mstack.shape[1]
            ev = la.eigvalsh(0.5 * (G + G.conj().T))
            rank = int(np.sum(ev > 1e-8 * ev.max())) if ev.max() > 0 else 0
            Mbare = np.ones(len(TYPES)) @ Mstack
            o2 = np.abs(Mbare) ** 2
            gam = (np.mean(o2) / np.mean(np.sqrt(o2)) ** 2
                   if o2.mean() > 0 else np.nan)
            rhok = np.array([np.sqrt(c["rho_u"][k] * c["rho_t"][k])
                             for k in kls])
            strength = np.mean(rhok) * np.mean(o2)
            lens = [len(c["om"][k]) for k in kls]
            edges = np.cumsum([0] + lens)
            mo2k = np.array([o2[a:b].mean()
                             for a, b in zip(edges[:-1], edges[1:])])
            gamk = np.array([o2[a:b].mean()
                             / np.mean(np.sqrt(o2[a:b])) ** 2
                             for a, b in zip(edges[:-1], edges[1:])])
            sk = rhok * mo2k
            results[(i, wlab)] = {
                "rank": rank, "gamma": gam, "strength": strength,
                "ks": np.array(kls), "sk": sk, "gamk": gamk, "mo2k": mo2k,
                "rhok": rhok, "nk": np.array(lens),
                "om": np.concatenate([c["om"][k] for k in kls]), "o2": o2}
            print(f"    W{'+' if wlab == 'p' else '-'} -> sector ({i}): "
                  f"rank {rank}/{len(TYPES)}, Gamma = {gam:.4f} "
                  f"(per-block {gamk.mean():.4f} +- "
                  f"{gamk.std()/np.sqrt(len(gamk)):.4f}), "
                  f"e^S<|M|^2> = {strength:.3e}")

    def _strength_jk(res, kdrop):
        keep = res["ks"] != kdrop
        w = res["nk"][keep]
        return (np.mean(res["rhok"][keep])
                * np.sum(res["mo2k"][keep] * w) / np.sum(w))

    ratios = {}
    for wlab, tag in (("p", "vacuum"), ("m", "W-")):
        r23 = (results[(2, wlab)]["strength"]
               / results[(3, wlab)]["strength"])
        rjk = np.array([_strength_jk(results[(2, wlab)], k)
                        / _strength_jk(results[(3, wlab)], k)
                        for k in results[(2, wlab)]["ks"]])
        n = len(rjk)
        err = np.sqrt((n - 1) / n * np.sum((rjk - rjk.mean()) ** 2))
        ratios[wlab] = (r23, err)
        print(f"  chirality asymmetry ({tag} source): "
              f"strength(2)/strength(3) = {r23:.4f} +- {err:.4f} (jk)")
    print(f"  total {time.time()-t0:.0f}s")

    np.savez_compressed(
        f"eth_step3_boundary_L{L}.npz",
        ratio23_p=np.array(ratios["p"]), ratio23_m=np.array(ratios["m"]),
        **{f"{i}{w}|{q}": np.asarray(results[(i, w)][q])
           for (i, w) in results
           for q in ("rank", "gamma", "strength", "ks", "sk", "gamk",
                     "mo2k", "rhok", "nk", "o2", "om")})
    print(f"  -> eth_step3_boundary_L{L}.npz")
    return results, ratios


# ------------------------------------------------------------------ smoke

def smoke(L=14):
    """Cross-validate the streaming pipeline against eth_boundary_ops.run."""
    print(f"\n=== smoke test: streaming vs original, L = {L} ===")
    resA = EBO.run(L)
    resB, _ = boundary_stream(L)
    worst = 0.0
    for key in resA:
        for q in ("gamma", "strength"):
            d = abs(resA[key][q] - resB[key][q]) / abs(resA[key][q])
            worst = max(worst, d)
        if resA[key]["rank"] != resB[key]["rank"]:
            EBO.FAILS.append(f"smoke L={L} {key}: rank mismatch")
    gate("streaming == original (gamma, strength, all channels)",
         worst, tol=1e-6)


# ------------------------------------------------------------- multiplets

def multiplets20():
    out = ESM.run(20, (5, 6))
    np.savez_compressed(
        "eth_step3_multiplets_L20.npz",
        **{f"L20|r{r}|{q}": out[r][q] for r in out
           for q in ("lam_pm", "lam_pp")})
    print("  -> eth_step3_multiplets_L20.npz")
    return out


# ---------------------------------------------------------------- analyze

def _wfit(x, y, sig):
    """Weighted least squares y = c0 + c1 x; returns (c, cerr, chi2)."""
    w = 1.0 / np.asarray(sig) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    C = np.linalg.inv(A.T @ (A * w[:, None]))
    p = C @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - A @ p) ** 2))
    return p, np.sqrt(np.diag(C)), chi2


def _tiers(lam):
    """Split a lam_pm spectrum into (cluster >0.6, triplet 0.05-0.6,
    zeros <0.05)."""
    lam = np.sort(np.asarray(lam))[::-1]
    return (lam[lam > 0.6], lam[(lam > 0.05) & (lam <= 0.6)],
            lam[lam <= 0.05])


def analyze():
    print("\n" + "=" * 72)
    print("STEP-3 ANALYSIS")
    print("=" * 72)

    # ---------- (1) chirality ratio trend ----------
    Ls = np.array([16, 18, 20])
    rs, es = [], []
    for L in Ls:
        z = np.load(f"eth_step3_boundary_L{L}.npz")
        r, e = z["ratio23_p"]
        rs.append(r)
        es.append(e)
    rs, es = np.array(rs), np.array(es)
    print("\n(1) chirality ratio, vacuum source: strength(2)/strength(3)")
    for L, r, e in zip(Ls, rs, es):
        print(f"    L = {L}: {r:.4f} +- {e:.4f} (jackknife over k)")
    print(f"    targets: phi = {phi:.4f}, 3/2 = 1.5000")
    for p, lab in ((1, "1/L"), (2, "1/L^2")):
        c, ce, chi2 = _wfit(1.0 / Ls.astype(float) ** p, rs, es)
        print(f"    fit r = r_inf + a*{lab}:  r_inf = {c[0]:.4f} "
              f"+- {ce[0]:.4f}  (a = {c[1]:.3g}, chi2/dof = {chi2:.2f}/1)")
    # exact 2-point extrapolations (stability indicator)
    for p, lab in ((1, "1/L"), (2, "1/L^2")):
        x = 1.0 / Ls.astype(float) ** p
        r_inf2 = rs[2] - x[2] * (rs[2] - rs[1]) / (x[2] - x[1])
        print(f"    2-point (18,20) {lab} extrapolation: r_inf = {r_inf2:.4f}")

    # ---------- (2) pencil tiers ----------
    print("\n(2) pencil tiers (gen-eig (+-)/(--) spectra)")
    old = np.load("eth_string_multiplets.npz")
    new = np.load("eth_step3_multiplets_L20.npz")
    spectra = {}
    for key, z in [("L16|r4", old), ("L16|r5", old), ("L16|r6", old),
                   ("L18|r5", old), ("L18|r6", old),
                   ("L20|r5", new), ("L20|r6", new)]:
        spectra[key] = z[key + "|lam_pm"]
    print("    %-8s %-28s %-22s %s" % ("(L,r)", "cluster mean+-sd [top]",
                                       "triplet", "zeros"))
    for key, lam in spectra.items():
        cl, tr, ze = _tiers(lam)
        print(f"    {key}:  {cl.mean():.4f} +- {cl.std():.4f}  "
              f"[top {cl.max():.4f}]   "
              f"({', '.join(f'{x:.4f}' for x in tr)}; "
              f"mean {tr.mean():.4f})   {len(ze)}")
    print(f"    triplet targets: 1/(2phi) = {1/(2*phi):.4f}, "
          f"phi^-2 = {phi**-2:.4f}, phi^-3 = {phi**-3:.4f}")

    # ---------- (3) W+ channels and W- form factor ----------
    print("\n(3) W+ per-block Gamma and W- -> chiral form factor")
    for L in (16, 18, 20):
        z = np.load(f"eth_step3_boundary_L{L}.npz")
        print(f"  L = {L}:")
        for i in (1, 2, 3):
            g = z[f"{i}p|gamk"]
            print(f"    W+ -> ({i}): per-block Gamma = {g.mean():.4f} "
                  f"+- {g.std()/np.sqrt(len(g)):.4f} "
                  f"(spread {g.std():.3f}, n = {len(g)})")
        for i in (1, 2, 3):
            g = z[f"{i}m|gamk"]
            print(f"    W- -> ({i}): per-block Gamma = {g.mean():.4f} "
                  f"+- {g.std()/np.sqrt(len(g)):.4f} "
                  f"(spread {g.std():.3f})")
        Lhalf = L // 2
        for i in (2, 3):
            ks = z[f"{i}m|ks"]
            sk = z[f"{i}m|sk"]
            u = sk / sk.mean()
            idx = {k: a for a, k in enumerate(ks)}
            pairs_h = [(a, idx[(k + Lhalf) % L]) for a, k in enumerate(ks)
                       if (k + Lhalf) % L in idx]
            pairs_r = [(a, idx[(L - k) % L]) for a, k in enumerate(ks)
                       if (L - k) % L in idx]
            ch = np.corrcoef(u[[p[0] for p in pairs_h]],
                             u[[p[1] for p in pairs_h]])[0, 1]
            cr = np.corrcoef(u[[p[0] for p in pairs_r]],
                             u[[p[1] for p in pairs_r]])[0, 1]
            print(f"    W- -> ({i}) strength profile: sigma/mu = "
                  f"{sk.std()/sk.mean():.3f}, corr(k, k+L/2) = {ch:+.3f}, "
                  f"corr(k, -k) = {cr:+.3f}")
            print("      s_k/mean: " + ", ".join(
                f"{k}:{v:.2f}" for k, v in zip(ks, u)))


# ------------------------------------------------------------------- main

if __name__ == "__main__":
    stages = sys.argv[1:] or ["all"]
    if "all" in stages:
        stages = ["smoke14", "boundary16", "boundary18", "boundary20",
                  "multiplets20", "analyze"]
    for st in stages:
        if st == "smoke14":
            smoke(14)
        elif st.startswith("boundary"):
            boundary_stream(int(st[len("boundary"):]))
        elif st == "multiplets20":
            multiplets20()
        elif st == "analyze":
            analyze()
        else:
            raise SystemExit(f"unknown stage {st}")
    allfails = EBO.FAILS + ESM.FAILS
    print(f"\n{'ALL PASS' if not allfails else 'FAILURES: ' + str(allfails)}")
