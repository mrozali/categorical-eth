"""Reconstruct the archived exploratory data in overnight/b6_L<L>.npz.
Use a separate CATETH_DATA directory to avoid overwriting the original data.
The legacy covariance uses the phase sign described in b6_common.py and is
retained solely to reconstruct those arrays. For the published calculation
run python code/fibonacci/eth_gamma_doublet.py 16 18 20 from the root.
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402
import sys
import time

import numpy as np

from b6_common import (collect_blocks, gamma_of_q, r4_of_q,
                       CPq_from_cap_covariance, covar,
                       q_pred, gram_of_S, pooled_q_gamma_from_grams,
                       cell_moments_1d, coherence_disorder, C1, C2COEF, s)

N_BOOT = 8000
NCELL = 200


def main(L):
    t0 = time.time()
    blocks = collect_blocks(L)
    t_collect = time.time() - t0
    nb = len(blocks)
    print(f"L={L}: {nb} blocks collected in {t_collect:.1f}s")

    ks, Nk, Ck, Pk, qk, rhok, siga, sigb = ([] for _ in range(8))
    Gk_direct, r4k_direct, ncell_k = [], [], []
    std_arrays = []           # per-block cell-standardized |Z| arrays
    suf = []                  # per-block (S1,S2,S4,n) sufficient stats
    grams, gcounts = [], []   # per-block raw complex 2x2 Gram, count

    for b in blocks:
        S, om = b["S"], b["om"]
        Z = C1*S[0] + C2COEF*S[1]
        Cmat = covar(S)
        C, P, q = CPq_from_cap_covariance(C1, C2COEF, Cmat)
        rho = Cmat[0, 1] / np.sqrt(Cmat[0, 0]*Cmat[1, 1])
        m1, m2, m4, arr, ncell = cell_moments_1d(Z, om, ncell=NCELL)
        ks.append(b["k"]); Nk.append(Z.size)
        Ck.append(C); Pk.append(P); qk.append(q); rhok.append(rho)
        siga.append(np.sqrt(Cmat[0, 0])); sigb.append(np.sqrt(Cmat[1, 1]))
        Gk_direct.append(m2/m1**2); r4k_direct.append(m4/m2**2)
        ncell_k.append(ncell)
        std_arrays.append(arr)
        suf.append((arr.sum(), (arr**2).sum(), (arr**4).sum(), arr.size))
        G, n = gram_of_S(S)
        grams.append(G); gcounts.append(n)

    ks = np.array(ks); Nk = np.array(Nk)
    Ck = np.array(Ck); Pk = np.array(Pk); qk = np.array(qk)
    rhok = np.array(rhok); siga = np.array(siga); sigb = np.array(sigb)
    Gk_direct = np.array(Gk_direct); r4k_direct = np.array(r4k_direct)
    Gk_pred = gamma_of_q(qk); r4k_pred = r4_of_q(qk)
    suf = np.array(suf)                      # (nb,4)
    grams = np.array(grams)                  # (nb,2,2) complex
    gcounts = np.array(gcounts, dtype=float)

    # --- pooled, micro/covariance route (production convention) ---
    q_pooled, Gamma_pooled_micro = pooled_q_gamma_from_grams(
        list(zip(grams, gcounts)), C1, C2COEF)

    # --- pooled, direct route (concatenated cell-standardized magnitudes) ---
    all_std = np.concatenate(std_arrays)
    Gamma_pooled_direct = (all_std**2).mean() / all_std.mean()**2
    r4_pooled_direct = (all_std**4).mean() / (all_std**2).mean()**2

    # --- mixture (cell-count-weighted) averages of the per-block predictions ---
    w = Nk / Nk.sum()
    Gamma_mixture = np.sum(w*Gk_pred)
    r4_mixture = np.sum(w*r4k_pred)

    # --- T3: block bootstrap, micro/covariance route ---
    rng = np.random.default_rng(20260904)
    a_vec = np.array([C1*s[0], C2COEF*s[1]]).real
    b_vec = np.array([C1*s[0], C2COEF*s[1]]).imag
    idx = rng.integers(0, nb, size=(N_BOOT, nb))
    Gboot = grams[idx].sum(axis=1)           # (N_BOOT,2,2) complex
    Nboot = gcounts[idx].sum(axis=1)         # (N_BOOT,)
    Gm = Gboot / Nboot[:, None, None]
    # dephase: Cmat = Re( conj(s)_i Gm_ij s_j ), i,j in {0,1}
    sconj = np.conj(s[:2]); s2 = s[:2]
    Cmat_boot = np.real(sconj[None, :, None]*Gm*s2[None, None, :])
    sx = np.einsum('i,rij,j->r', a_vec, Cmat_boot, a_vec)
    sy = np.einsum('i,rij,j->r', b_vec, Cmat_boot, b_vec)
    sxy = np.einsum('i,rij,j->r', a_vec, Cmat_boot, b_vec)
    tr = sx + sy
    disc = np.sqrt(np.maximum(tr*tr/4 - (sx*sy - sxy*sxy), 0.0))
    l1, l2 = tr/2 + disc, tr/2 - disc
    q2_boot = np.clip(l2, 0, None)/l1
    q_boot_micro = np.sqrt(q2_boot)
    Gamma_boot_micro = gamma_of_q(q_boot_micro)

    # --- T3: block bootstrap, direct route ---
    idx2 = rng.integers(0, nb, size=(N_BOOT, nb))
    pooled_suf = suf[idx2].sum(axis=1)       # (N_BOOT,4) = [S1,S2,S4,n]
    S1b, S2b, S4b, Nb_ = pooled_suf.T
    Gamma_boot_direct = (S2b/Nb_) / (S1b/Nb_)**2
    r4_boot_direct = (S4b/Nb_) / (S2b/Nb_)**2
    # pooled "q" from the direct route: Gamma(q)=this value -> invert numerically
    from scipy.optimize import brentq
    def q_from_gamma(g):
        if g <= 4/np.pi + 1e-9:
            return 1.0
        if g >= np.pi/2 - 1e-9:
            return 0.0
        return brentq(lambda qq: gamma_of_q(qq) - g, 1e-6, 1-1e-6)
    q_pooled_direct = q_from_gamma(Gamma_pooled_direct)

    # --- mirror-block sign flip check ---
    mirror_resid = []
    kset = set(int(k) for k in ks)
    for k in kset:
        mk = L - k
        if mk in kset and mk > k:
            i, j = np.where(ks == k)[0][0], np.where(ks == mk)[0][0]
            mirror_resid.append(rhok[i] + rhok[j])
    mirror_resid = np.array(mirror_resid) if mirror_resid else np.array([np.nan])

    # --- coherence disorder scan (element-level Var(rho)) ---
    coh = coherence_disorder(blocks)

    # build ragged object arrays explicitly -- np.array(list_of_arrays,
    # dtype=object) can raise a spurious broadcast error on newer numpy when
    # blocks have unequal N (found at L=18: blocks are NOT all the same size
    # here, unlike L=16's uniform N_k=2450).
    block_S_arr = np.empty(nb, dtype=object)
    block_om_arr = np.empty(nb, dtype=object)
    for i, b in enumerate(blocks):
        block_S_arr[i] = b["S"]
        block_om_arr[i] = b["om"]

    t_total = time.time() - t0
    print(f"L={L}: pooled q(micro)={q_pooled:.4f}  "
          f"Gamma_micro={Gamma_pooled_micro:.4f} +/- "
          f"{Gamma_boot_micro.std():.4f} (bootstrap, n={N_BOOT})")
    print(f"L={L}: Gamma_direct(pooled)={Gamma_pooled_direct:.4f} +/- "
          f"{Gamma_boot_direct.std():.4f}; r4_direct(pooled)="
          f"{r4_pooled_direct:.4f} +/- {r4_boot_direct.std():.4f}")
    print(f"L={L}: mixture <Gamma(q_k)>={Gamma_mixture:.4f}, "
          f"mixture <r4(q_k)>={r4_mixture:.4f}")
    print(f"L={L}: q_k range [{qk.min():.3f},{qk.max():.3f}], "
          f"mirror rho_k+rho_(L-k) max|resid|="
          f"{np.nanmax(np.abs(mirror_resid)):.2e}")
    for tgt, (m, sem, n) in coh.items():
        print(f"  coherence scan target~{tgt:4d}: k22_excess={m:+.3f}"
              f"+-{sem:.3f} (n={n}) -> Var(rho)~{max(m,0)/2:.3f}, "
              f"std(rho)~{np.sqrt(max(m,0)/2):.3f}")
    print(f"L={L}: total wall time {t_total:.1f}s")

    np.savez_compressed(
        str(DATA_DIR / "fibonacci" / "overnight" / f"b6_L{L}.npz"),
        L=L, ks=ks, Nk=Nk, Ck=Ck, Pk=Pk, qk=qk, rhok=rhok,
        siga=siga, sigb=sigb, Gk_direct=Gk_direct, r4k_direct=r4k_direct,
        Gk_pred=Gk_pred, r4k_pred=r4k_pred, ncell_k=np.array(ncell_k),
        q_pooled_micro=q_pooled, Gamma_pooled_micro=Gamma_pooled_micro,
        Gamma_boot_micro=Gamma_boot_micro, q_boot_micro=q_boot_micro,
        Gamma_pooled_direct=Gamma_pooled_direct,
        r4_pooled_direct=r4_pooled_direct,
        Gamma_boot_direct=Gamma_boot_direct, r4_boot_direct=r4_boot_direct,
        q_pooled_direct=q_pooled_direct,
        Gamma_mixture=Gamma_mixture, r4_mixture=r4_mixture,
        mirror_resid=mirror_resid,
        coh_targets=np.array(list(coh.keys())),
        coh_mean=np.array([v[0] for v in coh.values()]),
        coh_sem=np.array([v[1] for v in coh.values()]),
        coh_n=np.array([v[2] for v in coh.values()]),
        block_S=block_S_arr,
        block_om=block_om_arr,
        t_collect=t_collect, t_total=t_total,
    )
    print(f"saved b6_L{L}.npz")


if __name__ == "__main__":
    main(int(sys.argv[1]))
