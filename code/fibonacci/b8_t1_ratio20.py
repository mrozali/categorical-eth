"""b8_t1_ratio20.py -- extend ratio_a(L,r=2) = F2_u/F2_t to L=20 via
randomized range-finding of the twisted transfer operator T_tw's
fine-momentum eigenspaces (character projectors), avoiding the dense
L=20 Schur decomposition (D=24476) that ov_stage0_dense.tw_all uses.

Method: for each
needed label m (the 2L values with m%5 in {2,3}, i.e. the L pairs
(m,m+1) with m%5==2), build an orthonormal basis Q_m for the range of
the character projector

    Pi_m = (1/5L) sum_{n=0}^{5L-1} exp(-2 pi i m n /5L) T_tw^n

applied to a SHARED random dense D x k matrix R, via the recursion
X_n = T_tw @ X_{n-1} (sparse @ dense, D x k array) -- T_tw^n is NEVER
formed/stored as an explicit sparse D x D matrix (avoids the
Fibonacci/golden-ratio fill-in blowup).
Labels are processed in batches to bound memory.

Gates per block: T_tw @ Q_m =~ Q_m * exp(2 pi i m/5L) to ~machine eps,
and Q_m^H T_tw Q_m =~ exp(2 pi i m/5L) * I.  Then

    F2_t(L,r) = sum_{m%5==2} || Q_{m+1}^H A Q_m ||_F^2

exactly as in ov_stage0_dense.tw_all, with A = 0.5*(S+S^T) the
Hermitized arc kept SPARSE throughout (A @ Q_m is a sparse@dense
product; the dense D x D array A is never formed -- unnecessary and,
at L=20, an 8-9 GB object we simply avoid).

MANDATORY GATE: reproduce F2_t(14,2) and F2_t(16,2) this way and
compare against the dense reference two ways: (i) the direct dense
F2_full already stored in overnight/data/stage0.json (read-only), and
(ii) F2_u(L,2)/ratio_a_known(L,2) using the quoted 6-digit ratio_a
table.  Only attempt L=20 if the gate passes.

Does NOT modify any existing file, it only reads and imports (read-only):
    twisted_sparse_stats.build_sparse
    eth_charged_string.string_arc
    ov_stage1_untw.F2_transfer      (exact F2_u, cheap at any L)
    tw_ratio_extrap.aitken          (Aitken Delta^2 extrapolation)
    overnight/data/stage0.json      (dense F2_t ground truth, L<=16)

Writes only: overnight/b8_t1_result.json.

Run: python b8_t1_ratio20.py
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys, os, json, time, traceback
import numpy as np

T_START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
OVN = str(DATA_DIR / "fibonacci" / "overnight")   # stored overnight data in the data tree

from twisted_sparse_stats import build_sparse           # noqa: E402
from eth_charged_string import string_arc                # noqa: E402
from ov_stage1_untw import F2_transfer                    # noqa: E402
from tw_ratio_extrap import aitken                        # noqa: E402

phi = (1 + np.sqrt(5)) / 2
LAM = 1.25
RATIO_A_KNOWN = {8: 1.644706, 10: 1.626919, 12: 1.622230,
                 14: 1.620705, 16: 1.620000, 18: 1.619573}


def log(*a):
    print(f"[{time.time()-T_START:7.1f}s]", *a, flush=True)


def load_stage0_dense(L, r):
    """Read-only lookup of the direct dense F2_t(L,r) from the existing
    stage0 JSON data files (never modified here)."""
    for fn in (f"{OVN}/data/stage0.json", f"{OVN}/data/stage0_L18.json"):
        if not os.path.exists(fn):
            continue
        with open(fn) as f:
            d = json.load(f)
        tw = d.get("tw", {})
        try:
            if str(L) in tw:
                return tw[str(L)]["r"][str(r)]["F2_full"]
            if "r" in tw and str(r) in tw["r"]:
                # single-L file (e.g. stage0_L18.json): trust caller's L
                return tw["r"][str(r)]["F2_full"]
        except KeyError:
            continue
    return None


def sparse_F2_t(L, r, k, batch, a=1, lam=LAM, seed=0, verbose=True):
    """Sparse F2_t(L,r) via randomized character-projector range-finding.
    Never forms T_tw^n as a stored sparse matrix; only sparse@dense
    products with a fixed-width dense array."""
    t0 = time.time()
    ch, T, H = build_sparse(L, lam)      # H unused; T is sparse D x D
    D = ch.D
    fiveL = 5 * L
    m2 = [m for m in range(fiveL) if m % 5 == 2]                 # L labels
    labels = sorted(set(m2) | {(m + 1) % fiveL for m in m2})     # 2L labels
    if verbose:
        log(f"  build_sparse(L={L}) done: D={D}, T.nnz={T.nnz} "
            f"({time.time()-t0:.1f}s so far)")

    rng = np.random.default_rng(seed)
    R = (rng.standard_normal((D, k)) + 1j * rng.standard_normal((D, k)))

    proj = {}
    for bstart in range(0, len(labels), batch):
        blab = labels[bstart:bstart + batch]
        accs = {m: np.zeros((D, k), dtype=complex) for m in blab}
        phase_step = {m: np.exp(-2j * np.pi * m / fiveL) for m in blab}
        cur_phase = {m: 1.0 + 0j for m in blab}
        X = R.copy()
        for n in range(fiveL):
            for m in blab:
                accs[m] += cur_phase[m] * X
                cur_phase[m] *= phase_step[m]
            if n < fiveL - 1:
                X = T @ X
        for m in blab:
            proj[m] = accs[m] / fiveL
        if verbose:
            log(f"    batch {blab[0]}..{blab[-1]} swept "
                f"({time.time()-t0:.1f}s so far)")

    Qs, diag = {}, {}
    for m in labels:
        U, s, _ = np.linalg.svd(proj[m], full_matrices=False)
        nb = int(np.sum(s > 1e-7 * s[0])) if s[0] > 0 else 0
        Q = U[:, :nb]
        next_ratio = float(s[nb] / s[0]) if (nb < len(s) and s[0] > 0) else 0.0
        kept_min_ratio = float(s[nb - 1] / s[0]) if nb > 0 else 0.0
        leak = phase_err = None
        if nb > 0:
            TQ = T @ Q
            proj_TQ = Q @ (Q.conj().T @ TQ)
            leak = float(np.linalg.norm(TQ - proj_TQ) / np.linalg.norm(TQ))
            blk = Q.conj().T @ TQ
            phase_err = float(np.linalg.norm(
                blk - np.exp(2j * np.pi * m / fiveL) * np.eye(nb)))
        Qs[m] = Q
        diag[m] = dict(nb=nb, kept_min_sv_ratio=kept_min_ratio,
                        next_sv_ratio=next_ratio, leak=leak, phase_err=phase_err)
        if verbose:
            log(f"    m={m:4d}: nb={nb:4d}  kept_min/s0={kept_min_ratio:.2e}  "
                f"next/s0={next_ratio:.2e}  leak={leak:.2e}  "
                f"phase_err={phase_err:.2e}")

    S = string_arc(L + 1, ch.states, ch.index, a, r)
    Asp = (S + S.T) * 0.5
    Asp = Asp.tocsr()
    if verbose:
        log(f"  string_arc + symmetrize built ({time.time()-t0:.1f}s so far)")

    F2, npairs = 0.0, 0
    for m in m2:
        mp_ = (m + 1) % fiveL
        Qm, Qmp = Qs.get(m), Qs.get(mp_)
        if Qm is None or Qmp is None or Qm.shape[1] == 0 or Qmp.shape[1] == 0:
            continue
        AQ = Asp @ Qm                       # sparse @ dense, D x nb
        M = Qmp.conj().T @ AQ               # small dense matrix
        F2 += float(np.sum(np.abs(M) ** 2))
        npairs += M.size

    t_total = time.time() - t0
    if verbose:
        log(f"  F2_t = {F2:.12e}  (npairs={npairs}, {t_total:.1f}s total)")
    return dict(F2_t=F2, D=D, npairs=npairs, k=k, batch=batch,
                time_sec=t_total, diag=diag)


def run_gate(L, k, batch):
    log(f"=== GATE L={L} ===")
    t0 = time.time()
    fu = F2_transfer(L, 2)
    res = sparse_F2_t(L, 2, k=k, batch=batch, verbose=True)
    ft_sparse = res["F2_t"]
    ratio_known = RATIO_A_KNOWN[L]
    ft_via_ratio = fu / ratio_known
    ft_direct = load_stage0_dense(L, 2)
    ref = ft_direct if ft_direct is not None else ft_via_ratio
    ref_source = "stage0_direct" if ft_direct is not None else "ratio_table(6digit)"
    rel_err = abs(ft_sparse - ref) / abs(ref)
    rel_err_vs_ratio_table = abs(ft_sparse - ft_via_ratio) / abs(ft_via_ratio)
    t_total = time.time() - t0
    log(f"  F2_u={fu:.10f}  F2_t_sparse={ft_sparse:.10f}")
    log(f"  F2_t_dense_direct(stage0.json)={ft_direct}  "
        f"F2_t_dense(via 6-digit ratio table)={ft_via_ratio:.10f}")
    log(f"  rel_err vs {ref_source} = {rel_err:.3e}   "
        f"rel_err vs ratio-table = {rel_err_vs_ratio_table:.3e}   ({t_total:.1f}s)")
    return dict(F2_t_sparse=ft_sparse, F2_t_dense_ref=ref,
                F2_t_dense_ref_source=ref_source,
                F2_t_dense_via_ratio_table=ft_via_ratio,
                F2_u=fu, rel_err=rel_err,
                rel_err_vs_ratio_table=rel_err_vs_ratio_table,
                time_sec=t_total, D=res["D"], npairs=res["npairs"],
                k=k, batch=batch, diag=res["diag"])


def checkpoint(result):
    outfn = os.path.join(OVN, "b8_t1_result.json")
    result["total_time_sec"] = time.time() - T_START
    with open(outfn, "w") as f:
        json.dump(result, f, indent=1, default=str)
    log(f"checkpoint written to {outfn}")


def main():
    result = {}
    BUDGET_SEC = 30 * 60

    # ---- mandatory gate: L=14, L=16 ----
    result["gate_L14"] = run_gate(14, k=150, batch=40)
    checkpoint(result)
    result["gate_L16"] = run_gate(16, k=220, batch=40)
    checkpoint(result)

    elapsed = time.time() - T_START
    log(f"Gates complete. elapsed={elapsed:.1f}s")
    gate_ok = (result["gate_L14"]["rel_err"] <= 1e-8 and
               result["gate_L16"]["rel_err"] <= 1e-8)
    budget_left = BUDGET_SEC - elapsed
    log(f"gate_ok={gate_ok}  budget_left={budget_left:.1f}s")

    result["L20"] = {"attempted": False, "success": False,
                      "F2_t": None, "F2_u": None, "ratio_a": None,
                      "time_sec": None, "note": ""}

    if not gate_ok:
        result["L20"]["note"] = (
            "gate FAILED (rel_err above 1e-8 at L=14 and/or L=16); "
            "not attempting L=20 per instructions.")
        log(result["L20"]["note"])
    elif budget_left < 240:
        result["L20"]["note"] = (
            f"insufficient time budget left ({budget_left:.0f}s < 240s "
            "safety margin); stopping early, not attempting L=20.")
        log(result["L20"]["note"])
    else:
        result["L20"]["attempted"] = True
        log("=== L=20 attempt ===")
        try:
            t0 = time.time()
            fu20 = F2_transfer(20, 2)
            log(f"  F2_u(20,2) = {fu20:.10f} ({time.time()-t0:.1f}s)")
            res20 = sparse_F2_t(20, 2, k=450, batch=10, verbose=True)
            ft20 = res20["F2_t"]
            ratio20 = fu20 / ft20
            t20 = time.time() - t0
            result["L20"].update(
                success=True, F2_t=ft20, F2_u=fu20, ratio_a=ratio20,
                time_sec=t20, D=res20["D"], npairs=res20["npairs"],
                diag=res20["diag"], note="ok")
            log(f"  ratio_a(20,2) = {ratio20:.6f}  ({t20:.1f}s)")
        except Exception as e:
            result["L20"]["note"] = f"exception during L=20 attempt: {e!r}"
            result["L20"]["traceback"] = traceback.format_exc()
            log(result["L20"]["note"])
            log(result["L20"]["traceback"])
        checkpoint(result)

    # ---- extrapolation (only if L=20 succeeded) ----
    if result["L20"]["success"]:
        r2seq = [RATIO_A_KNOWN[L] for L in (8, 10, 12, 14, 16, 18)] + \
                [result["L20"]["ratio_a"]]
        ait = aitken(r2seq)          # same Delta^2 as tw_ratio_extrap.py
        ait2 = aitken(ait)
        result["aitken_new"] = [float(x) for x in ait]
        result["aitken2_new"] = [float(x) for x in ait2]
        result["ratio_a_star_new"] = float(ait[-1])
        result["ratio_a_star_spread"] = (
            float(abs(ait[-1] - ait2[-1])) if len(ait2) else None)
        result["deviation_from_phi_pct"] = float((ait[-1] - phi) / phi * 100)
        log(f"r2seq (L=8..20) = {r2seq}")
        log(f"Aitken = {result['aitken_new']}")
        log(f"Aitken^2 = {result['aitken2_new']}")
        log(f"ratio_a_star_new = {result['ratio_a_star_new']:.6f}  "
            f"(spread {result['ratio_a_star_spread']:.2e}), "
            f"phi={phi:.10f}, deviation={result['deviation_from_phi_pct']:+.4f}%")
    else:
        result["aitken_new"] = None
        result["ratio_a_star_new"] = None

    checkpoint(result)
    log(f"DONE. total_time_sec={result['total_time_sec']:.1f}")


if __name__ == "__main__":
    main()
