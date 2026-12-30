"""Stage 0: dense ground truth for the kinematic (Frobenius) strength ratios.

Pure Frobenius objects (NO eigenstates):
  F2_u(L,r) = Tr[P_+ O P_- O],  O = translation-averaged Hermitized arc (untw ring L)
  F2_t(L,r) = sum_{m%5=2} Tr[P_m Osym P_{m+1} Osym]  (fine T_tw projectors, chain L+1)
  F2_s(L)   = ||O_0 P_+||_F^2,  O_0 = class-0 graded seam insertion (bare)
plus production-style kinematic estimators (with rho and block subsets) for the
dictionary to the published numbers.  Saves JSON to overnight/data/stage0.json in the data tree.

Run: python ov_stage0_dense.py [Lmin Lmax]
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys, os, json, time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from fib_chain_L22 import (build_H_sparse, build_Wtau, fib_states_int,
                           momentum_orbits, momentum_basis, wtau_split)
from eth_charged_string import string_arc, shift_perm, orbit_average, window_pairs
from eth_boundary_ops import insertion_family, graded_averages, TYPES
from twisted_sparse_stats import build_sparse
from fib_syk_lib import Chain

phi = (1 + np.sqrt(5)) / 2
HERE = os.path.dirname(os.path.abspath(__file__))
OVN = str(DATA_DIR / "fibonacci" / "overnight")   # stored overnight data in the data tree
os.makedirs(os.path.join(OVN, "data"), exist_ok=True)
LAM = 1.25

def span(E): return E[int(0.75 * len(E))] - E[int(0.25 * len(E))]
def rho_of(E): return 0.5 * len(E) / span(E)


# ---------------------------------------------------------------- untwisted
def untw_all(L, r_list, do_prod=True):
    """Pure Frobenius F2_u (full trace + per-k pieces) and production-style
    kinematic strengths for the W+ -> W- arc channel."""
    t0 = time.time()
    states = fib_states_int(L)
    index = {int(s): i for i, s in enumerate(states)}
    N = len(states)
    W = build_Wtau(L, states, verbose=False)
    T = shift_perm(L, states, index)
    s5 = phi + 1 / phi
    Wd = W.toarray()
    Pp = (Wd + np.eye(N) / phi) / s5
    Pm = (np.eye(N) * phi - Wd) / s5
    # permutation vector of T: T[perm[i], i] = 1
    perm = np.asarray(T.argmax(axis=0)).ravel()
    out = {"L": L, "N": N, "r": {}, "t_build": time.time() - t0}

    # block dims n_pm(k) via traces: Tr[P_pm P_k]
    trWT = np.empty(L); trT = np.empty(L)
    Pcur = np.arange(N)
    for n in range(L):
        # Tr[W T^n] = sum_i W[i, T^n applied...]: (T^n)[j,i] = delta_{j, perm^n(i)}
        trWT[n] = Wd[Pcur, np.arange(N)].sum()
        trT[n] = np.sum(Pcur == np.arange(N))
        Pcur = perm[Pcur]
    def nblocks(k):
        ph = np.exp(-2j * np.pi * k * np.arange(L) / L)
        np_ = np.real((ph * (trWT + trT / phi)).sum() / (L * s5))
        nm_ = np.real((ph * (trT * phi - trWT)).sum() / (L * s5))
        return np_, nm_
    dims = {k: nblocks(k) for k in range(L)}
    out["dims"] = {k: (round(a, 6), round(b, 6)) for k, (a, b) in dims.items()}

    if do_prod:
        H = build_H_sparse(L, LAM, states)
        orbits, _ = momentum_orbits(states, L)
    for r in r_list:
        S = string_arc(L, states, index, 0, r)
        O = orbit_average(S, T, L).toarray()
        X = Pp @ O @ Pm @ O
        F2 = float(np.trace(X).real)
        # per-momentum pieces via t_n = Tr[T^n X]
        tn = np.empty(L, complex)
        Pcur = np.arange(N)
        for n in range(L):
            tn[n] = X[Pcur, np.arange(N)].sum()
            Pcur = perm[Pcur]
        F2k = {k: float(np.real(np.exp(-2j * np.pi * k * np.arange(L) / L)
                                @ tn / L)) for k in range(L)}
        rec = {"F2_full": F2, "F2_k": F2k}
        # production-style (whole-spectrum) strength: k in 1..(L-1)//2
        if do_prod:
            frob_half, npairs_half, rhos = 0.0, 0.0, []
            for k in range(1, (L + 1) // 2):
                if 2 * k == L: continue
                V = momentum_basis(orbits, k, L, N)
                if V is None: continue
                Vp, Vm = wtau_split(V, W.astype(complex))
                Hp = Vp.conj().T @ (H @ Vp); Hp = 0.5 * (Hp + Hp.conj().T)
                Hm = Vm.conj().T @ (H @ Vm); Hm = 0.5 * (Hm + Hm.conj().T)
                Ep, Up = la.eigh(Hp); Em, Um = la.eigh(Hm)
                M = (Vp @ Up).conj().T @ (O @ (Vm @ Um))
                frob_half += float(np.sum(np.abs(M) ** 2))
                npairs_half += M.size
                rhos.append(np.sqrt(rho_of(Ep) * rho_of(Em)))
            rec["prod_strength"] = float(np.mean(rhos)) * frob_half / npairs_half
            rec["prod_frob_half"] = frob_half
            rec["prod_npairs"] = npairs_half
            rec["prod_rho"] = float(np.mean(rhos))
        out["r"][r] = rec
        print(f"  untw L={L} r={r}: F2_full={F2:.12e}"
              + (f", prod_strength={rec['prod_strength']:.6e}" if do_prod else ""),
              flush=True)
    out["time"] = time.time() - t0
    return out


# ------------------------------------------------------------------ twisted
def tw_all(L, r_list, a=1, do_prod=True):
    """Pure Frobenius F2_t (fine-graded m%5=2 -> m+1) and production-style
    strengths for the twisted string channel, chain of L+1 links."""
    t0 = time.time()
    ch, T_t, H_t = build_sparse(L, LAM)
    D = ch.D
    fiveL = 5 * L
    Td = T_t.toarray()
    Tm, Q = la.schur(Td, output="complex")
    mlab = np.round(np.angle(np.diag(Tm)) / (2 * np.pi / fiveL)).astype(int) % fiveL
    # gate: T_tw^(5L) = 1 exactly on the labels
    resid = np.abs(np.diag(Tm) - np.exp(2j * np.pi * mlab / fiveL)).max()
    cols = {m: np.where(mlab == m)[0] for m in range(fiveL)}
    ndim = {m: len(cols[m]) for m in range(fiveL)}
    out = {"L": L, "D": D, "a": a, "r": {}, "schur_resid": float(resid),
           "ndim": {m: ndim[m] for m in range(fiveL) if ndim[m]}}
    print(f"  tw L={L}: D={D}, schur label resid={resid:.2e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    Hd = None
    if do_prod:
        Hd = H_t.toarray(); Hd = 0.5 * (Hd + Hd.conj().T)
        eig = {}
        for m in range(fiveL):
            if ndim[m] == 0: continue
            Qm = Q[:, cols[m]]
            Hm = Qm.conj().T @ Hd @ Qm; Hm = 0.5 * (Hm + Hm.conj().T)
            E, U = la.eigh(Hm)
            eig[m] = (E, Qm @ U)
    for r in r_list:
        S = string_arc(L + 1, ch.states, ch.index, a, r)
        A = 0.5 * (S + S.T).toarray()
        F2, npairs = 0.0, 0
        for m in range(fiveL):
            if m % 5 != 2 or ndim[m] == 0: continue
            mp = (m + 1) % fiveL
            if ndim[mp] == 0: continue
            M = Q[:, cols[mp]].conj().T @ A @ Q[:, cols[m]]
            F2 += float(np.sum(np.abs(M) ** 2))
            npairs += M.size
        rec = {"F2_full": F2, "npairs": npairs}
        if do_prod:
            frob, npr, rhos = 0.0, 0, []
            for m in range(fiveL):
                if m % 5 != 2 or m not in eig: continue
                mp = (m + 1) % fiveL
                if mp not in eig: continue
                E2, B2 = eig[m]; E3, B3 = eig[mp]
                if len(E2) < 8 or len(E3) < 8: continue   # production cut
                M = B3.conj().T @ A @ B2
                frob += float(np.sum(np.abs(M) ** 2)); npr += M.size
                rhos.append(np.sqrt(rho_of(E2) * rho_of(E3)))
            rec["prod_strength"] = float(np.mean(rhos)) * frob / npr
            rec["prod_frob"] = frob; rec["prod_npairs"] = npr
            rec["prod_rho"] = float(np.mean(rhos))
        out["r"][r] = rec
        print(f"  tw L={L} r={r}: F2_full={F2:.12e} (npairs {npairs})"
              + (f", prod_strength={rec['prod_strength']:.6e}" if do_prod else ""),
              flush=True)
    out["time"] = time.time() - t0
    return out


# -------------------------------------------------------------------- seam
def seam_all(L, do_prod=True):
    """Pure Frobenius F2_s = ||O_0 P_+||^2 and production-style strength for
    the seam W+ -> W1 channel."""
    t0 = time.time()
    states = fib_states_int(L)
    index = {int(s): i for i, s in enumerate(states)}
    N = len(states)
    W = build_Wtau(L, states, verbose=False)
    T_u = shift_perm(L, states, index)
    s5 = phi + 1 / phi
    Pp = (W.toarray() + np.eye(N) / phi) / s5
    ch_u = Chain(L)
    ch_t, T_t, H_t = build_sparse(L, LAM)
    fam = insertion_family(L, ch_u, ch_t)
    D_bare = sum(fam.values())
    G0 = graded_averages(D_bare, T_t, T_u, L, classes=(0,))[0].toarray()
    F2 = float(np.linalg.norm(G0 @ Pp, 'fro') ** 2)
    # sector-1 purity gate: || (1 - Pi_1) G0 ||: Pi_1 = (1/5) sum_q Pi^q
    PiL = np.linalg.matrix_power(T_t.toarray(), L)
    acc = np.zeros_like(PiL); cur = np.eye(ch_t.D, dtype=complex)
    for q in range(5):
        acc += cur; cur = cur @ PiL
    Pi1 = acc / 5
    purity = float(np.linalg.norm(G0 - Pi1 @ G0) / np.linalg.norm(G0))
    out = {"L": L, "F2_full": F2, "purity_W1": purity}
    print(f"  seam L={L}: F2_full={F2:.12e}, (1-Pi_1)G0 leak={purity:.2e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if do_prod:
        # production estimator: source (k,+) k=1..(L-1)//2, target best W1 fine block
        H = build_H_sparse(L, LAM, states)
        orbits, _ = momentum_orbits(states, L)
        fiveL = 5 * L
        Td = T_t.toarray()
        Tm, Q = la.schur(Td, output="complex")
        mlab = np.round(np.angle(np.diag(Tm)) / (2 * np.pi / fiveL)).astype(int) % fiveL
        Hd = H_t.toarray(); Hd = 0.5 * (Hd + Hd.conj().T)
        eig = {}
        for m in range(fiveL):
            cix = np.where(mlab == m)[0]
            if cix.size < 4 or m % 5 != 0: continue
            Qm = Q[:, cix]
            Hm = Qm.conj().T @ Hd @ Qm; Hm = 0.5 * (Hm + Hm.conj().T)
            E, U = la.eigh(Hm)
            eig[m] = (E, Qm @ U)
        frob, npr, rhos = 0.0, 0, []
        pairmap = {}
        for k in range(1, (L + 1) // 2):
            if 2 * k == L: continue
            V = momentum_basis(orbits, k, L, N)
            if V is None: continue
            Vp, _ = wtau_split(V, W.astype(complex))
            Hp = Vp.conj().T @ (H @ Vp); Hp = 0.5 * (Hp + Hp.conj().T)
            Ep, Up = la.eigh(Hp)
            Bp = Vp @ Up
            best, bm, bM, bE = -1.0, None, None, None
            for m, (Et, Bt) in eig.items():
                M = Bt.conj().T @ (G0 @ Bp)
                nn = np.linalg.norm(M)
                if nn > best: best, bm, bM, bE = nn, m, M, Et
            pairmap[k] = bm
            frob += float(np.sum(np.abs(bM) ** 2)); npr += bM.size
            rhos.append(np.sqrt(rho_of(bE) * rho_of(Ep)))
        out["prod_strength"] = float(np.mean(rhos)) * frob / npr
        out["prod_frob"] = frob; out["prod_npairs"] = npr
        out["prod_rho"] = float(np.mean(rhos))
        out["pairmap"] = pairmap
        print(f"  seam L={L}: prod_strength={out['prod_strength']:.6e}, "
              f"pairmap={pairmap}", flush=True)
    out["time"] = time.time() - t0
    return out


def main():
    Ls = [8, 10, 12, 14, 16]
    if len(sys.argv) > 2:
        Ls = [L for L in Ls if int(sys.argv[1]) <= L <= int(sys.argv[2])]
    res = {"untw": {}, "tw": {}, "seam": {}}
    fn = os.path.join(OVN, "data", "stage0.json")
    for L in Ls:
        r_list = [r for r in (2, 3, 4, 5, 6, 7, 8) if r <= L - 3]
        do_prod = L >= 12
        print(f"=== L = {L} ===", flush=True)
        res["untw"][L] = untw_all(L, r_list, do_prod)
        res["tw"][L] = tw_all(L, r_list, 1, do_prod)
        res["seam"][L] = seam_all(L, do_prod)
        with open(fn, "w") as f:
            json.dump(res, f, indent=1, default=str)
        # ratios so far
        for r in r_list:
            fu = res["untw"][L]["r"][r]["F2_full"]
            ft = res["tw"][L]["r"][r]["F2_full"]
            print(f"  RATIO(a) pure L={L} r={r}: F2_u/F2_t = {fu/ft:.6f}")
        r6 = 6 if 6 in r_list else r_list[-1]
        fs = res["seam"][L]["F2_full"]
        fu = res["untw"][L]["r"][r6]["F2_full"]
        print(f"  RATIO(b) pure L={L}: F2_s/F2_u(r={r6}) = {fs/fu:.6f}", flush=True)
        if do_prod:
            su = res["untw"][L]["r"][r6]["prod_strength"]
            ss = res["seam"][L]["prod_strength"]
            print(f"  RATIO(b) production-style L={L}: seam/string(r={r6}) "
                  f"= {ss/su:.4f}  [published kinematic: 1.01/1.50/1.42 at 12/14/16]")
            rt = res["tw"][L]["r"].get(max(2, (L + 1) // 3))
            if rt and "prod_strength" in rt:
                print(f"  RATIO(a) production-style L={L}: untw(r=6)/tw(r={max(2,(L+1)//3)}) "
                      f"= {su/rt['prod_strength']:.4f}  [published ~1.56/1.69 at 14/16]",
                      flush=True)
    print("wrote", fn)


if __name__ == "__main__":
    main()
