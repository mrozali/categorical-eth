"""
typeIII_clean_analysis: per-block / per-sample analyses (C1 spectra, C2 frame swap, C3 ETH, local charged, F3 naive frame)
for the clean chain.  Definitions mirror typeIII_run.py.
"""
import numpy as np, time, os, sys
from typeIII_clean import *

TGRID = np.concatenate([[0.0], np.logspace(-1, 3.5, 160)])
NTHREADS = int(os.environ.get("T3_THREADS", os.cpu_count() or 1))


def sample_specs(L):
    """name -> (eps, q, m, p).  C needs L/2 odd (k = pi in the eps = -1 sector)."""
    s = {"A": (1, 1, 0, +1), "B": (1, 1, 0, -1), "Am": (1, -1, 0, +1)}
    if (L // 2) % 2 == 1:
        s["C"] = (-1, 1, (L - 2) // 4, +1)
    return s


def block_name(eps, q, m, p):
    return f"S_e{eps:+d}_q{q:+d}_m{m}_p{'x' if p is None else ('+' if p == 1 else '-')}"


def all_blocks(L, qs=(1,)):
    """All independent twisted blocks (eps, q, m, p): k in [0, pi], both p at self-conjugate k."""
    out = []
    for eps in (1, -1):
        for m in range(L // 2):
            k = k_of(L, eps, m)
            if k > np.pi + 1e-12:
                continue
            for q in qs:
                if selfconj_k(L, eps, m):
                    out += [(eps, q, m, +1), (eps, q, m, -1)]
                else:
                    out.append((eps, q, m, None))
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


# ----------------------------------------------------------------------------- C3 / charged: central-window statistics
def central_stats(Ec, Uc, blk, label, rare=True, extra_thresholds=(), nthreads=NTHREADS):
    """Diagonal + off-diagonal statistics of an observable block in the central window."""
    Nc = len(Ec); width = (Ec[-1] - Ec[0]) / 20.0; spacing = float(np.diff(Ec).mean())
    ws = [0.05, 0.2, 20.0 * spacing] + list(extra_thresholds)
    d, cnt, m2, m4 = window_stats(Ec, Uc, blk, ws, nthreads)
    dre = d.real
    rm = running_mean(Ec, dre, width)
    dev = dre - rm
    r = {"Nc": Nc, "width": float(width), "mean_spacing": spacing, "Sigma_d": float(dev.std()),
         "mean": float(dre.mean()), "rms_d": float(np.sqrt((dre ** 2).mean())), "rms_runmean": float(np.sqrt((rm ** 2).mean())),
         "var_d_minus_rm": float(dev.var()), "max_imag_d": float(np.abs(d.imag).max()) if np.iscomplexobj(d) else 0.0}
    names = ["w0.05", "w0.2", "w20sp"] + [f"w{t}" for t in extra_thresholds]
    for i, nm in enumerate(names):
        r[f"npairs_{nm}"] = int(cnt[i]); r[f"Sigma_od2_{nm}"] = float(m2[i])
        r[f"ratio_{nm}"] = float(dev.var() / m2[i]) if m2[i] > 0 else float("nan")
        r[f"kurtosis_{nm}"] = float(m4[i] / m2[i] ** 2) if m2[i] > 0 else float("nan")
    r["var_offdiag"] = r["Sigma_od2_w0.05"]; r["ratio"] = r["ratio_w0.05"]; r["n_pairs"] = r["npairs_w0.05"]
    if rare:
        sd = np.sqrt(running_mean(Ec, dev ** 2, width))
        z = np.abs(dev) / sd
        r["rare_max_abs_dev"] = float(np.abs(dev).max()); r["rare_max_z"] = float(z.max())
        r["rare_gauss_expect_sqrt2lnN"] = float(np.sqrt(2.0 * np.log(Nc)))
        r["rare_argmax_z_rel"] = float(np.argmax(z) / Nc)
    return r, d, rm


# ----------------------------------------------------------------------------- sample analysis
def analyze_sample(L, name, spec, mode, hJK=HJK_DEFAULT, nthreads=NTHREADS, log=print):
    """Diagonalize one block and run the analyses.  Returns (arrays, scalars)."""
    eps, q, m, p = spec
    vectors = (mode == "vec")
    arr = {}; res = {"L": L, "name": name, "eps": eps, "q": q, "m": m, "p": p, "mode": mode, "hJK": list(hJK)}
    tm = {}; t0 = time.time()
    B = Basis(L, eps, q, m, p)
    res["k"] = float(B.k); res["D"] = B.D; res["real"] = B.real
    tm["basis"] = time.time() - t0; t1 = time.time()
    H = H_block_dense(L, B, hJK)
    tm["build_H"] = time.time() - t1; t1 = time.time()
    res["hermiticity_dev_sample"] = None
    E, U = eigh_dense(H, vectors); del H
    tm["eigh"] = time.time() - t1
    res["rss_after_eigh_mb"] = peak_rss_mb()
    log(f"[L={L} {name}] D={B.D} real={B.real} build {tm['build_H']:.1f}s eigh {tm['eigh']:.1f}s rss {res['rss_after_eigh_mb']:.0f} MB")
    res.update(gap_stats(E)); arr["E"] = E
    log(f"[L={L} {name}] r50={res['r50']:.4f} r80={res['r80']:.4f} min gap {res['min_gap']:.2e} #gaps<1e-8 {res['n_gaps_lt_1e-8']}")
    if vectors and name in ("A", "B", "C"):
        t1 = time.time()
        res["C3"] = neutral_C3(L, B, E, U, arr, nthreads, log)
        tm["C3"] = time.time() - t1
    if vectors and name == "A":
        t1 = time.time(); res["C2"] = frame_swap(L, B, E, U, arr, log); tm["C2"] = time.time() - t1
        t1 = time.time(); res["local_charged"] = local_charged(L, B, E, U, nthreads, log); tm["local_charged"] = time.time() - t1
        t1 = time.time(); res["F3"] = naive_frame(L, B, E, U, arr, nthreads, log); tm["F3"] = time.time() - t1
    res["timing"] = tm; res["seconds"] = time.time() - t0; res["peak_rss_mb"] = peak_rss_mb()
    return arr, res, (B, E, U)


def neutral_C3(L, B, E, U, arr, nthreads, log):
    c = central(E); Ec = E[c]; Uc = U[:, c]; S = seeds(L); out = {}
    for name in ("zz", "field", "pair"):
        blk = block_matrix(S[name][0], B, B)
        r, d, rm = central_stats(Ec, Uc, blk, name, nthreads=nthreads)
        r["r"] = rmean(E, 0.5); r["r80"] = rmean(E, 0.8); r["D"] = int(len(E)); r["block_is_diagonal"] = bool(blk.is_diag)
        out[name] = r
        arr[f"{name}_diag_central"] = d.real; arr[f"{name}_runmean_central"] = rm
        log(f"   C3 {name}: Sigma_d={r['Sigma_d']:.3e} ratio(.05)={r['ratio_w0.05']:.3f} ratio(.2)={r['ratio_w0.2']:.3f} ratio(20sp)={r['ratio_w20sp']:.3f} "
            f"kurt={r['kurtosis_w0.05']:.2f} maxz={r['rare_max_z']:.2f} (sqrt2lnN={r['rare_gauss_expect_sqrt2lnN']:.2f}) pairs {r['npairs_w0.05']}")
    arr["Ec_central"] = Ec
    return out


# ----------------------------------------------------------------------------- C2: frame swap + Z_1 partner  (sample A)
def frame_swap(L, B, E, U, arr, log):
    """All quantities of typeIII_run C2 for O = zz in sample A, from the structural map eta_c^(e) |r;+> = c(r)|r;->,
    W = c U, with every ingredient (block matrices between the +/- bases) computed explicitly."""
    S = seeds(L); zz = S["zz"][0]
    Bm = Basis(L, B.eps, -B.q, B.m, B.p)
    res = {}
    assert np.array_equal(Bm.col, B.col)
    c = B.cr()
    ecpm = block_matrix(ECT(L), Bm, B)                       # Q_-^dag eta_c^(e) Q_+
    res["partner_map_maxdev"] = float(np.abs(ecpm.vec - c).max())          # == c(r) exactly
    res["partner_map_cr_unit_modulus_dev"] = float(np.abs(np.abs(c) - 1).max())
    zzB = block_matrix(zz, B, B).vec; zzBm = block_matrix(zz, Bm, Bm).vec
    zzpm = block_matrix(zz, Bm, B).vec; zzmp = block_matrix(zz, B, Bm).vec
    oxmp = block_matrix(omul(ECT(L), zz), Bm, B).vec; oxpm = block_matrix(omul(ECT(L), zz), B, Bm).vec
    res["zz_block_offdiag_in_orbit_basis"] = 0.0           # diagonal by construction (zz is diagonal in x)
    res["zz_plusminus_block_maxabs"] = float(max(np.abs(zzpm).max(), np.abs(zzmp).max()))
    res["Ox_block_equals_c_zz_maxdev"] = float(max(np.abs(oxmp - c * zzB).max(), np.abs(oxpm - c * zzB).max()))
    res["zz_plus_minus_blocks_equal_maxdev"] = float(np.abs(zzB - zzBm).max())
    cs = lambda w: column_weighted_sum(U, w)
    Onn = cs(zzB); Onn_minus = cs(c * c * zzBm)
    res["C2_O_diag_plus_minus_maxdev"] = float(np.abs(Onn - Onn_minus).max())
    Ox_partner = cs(c * oxmp)                  # <-,n| eta_c^(e) O |+,n>
    Oz_partner = cs(c * zzpm)                  # <-,n| eta_o O |+,n> = <-,n|O|+,n>: exactly zero
    # two-block vectors in units of U: U -> 1, W = cU -> c;  me(bra, ket) = (1/2) sum_r U^2 (b+ k+ + b- k-)
    one = np.ones_like(c)
    me = lambda bra, ket: 0.5 * cs(bra[0] * ket[0] + bra[1] * ket[1])
    Ox_apply = lambda x: (oxpm * x[1], oxmp * x[0])
    Oz_apply = lambda x: (zzB * x[0], -zzBm * x[1])
    cp = (one, c); cm = (one, -c)
    Ox_diag_cplus = me(cp, Ox_apply(cp)); Ox_diag_cminus = me(cm, Ox_apply(cm))
    Oz_diag_c = me(cp, Oz_apply(cp)); Oz_partner_c = me(cm, Oz_apply(cp)); Ox_partner_c = me(cm, Ox_apply(cp))
    res["C2_check_Ox_diag_cframe_eq_Onn"] = float(np.abs(Ox_diag_cplus - Onn).max())
    res["C2_check_Ox_diag_cminus_eq_minus_Onn"] = float(np.abs(Ox_diag_cminus + Onn).max())
    res["C2_check_Oz_diag_cframe_zero"] = float(np.abs(Oz_diag_c).max())
    res["C2_check_Oz_partner_cframe_eq_Onn"] = float(np.abs(Oz_partner_c - Onn).max())
    res["C2_check_Ox_partner_cframe_zero"] = float(np.abs(Ox_partner_c).max())
    res["C2_check_Ox_partner_oframe_eq_Onn"] = float(np.abs(Ox_partner - Onn).max())
    res["C2_check_Oz_partner_oframe_zero"] = float(np.abs(Oz_partner).max())
    # Z_1 partner:  <-,n|Z_1|+,n> against <+,n|eta_c|+,n>
    etacB = block_matrix(ETAC(L), B, B)
    res["etac_block_is_diagonal_in_orbit_basis"] = bool(etacB.is_diag)
    e = etacB.vec
    z1pm = block_matrix(Z1D(L), Bm, B).vec                  # Z_1 itself (site 1, at the seam)
    q10pm = block_matrix(S["Q10"][0], Bm, B).vec             # Q10 = Z_jO (bulk seed)
    z1pm_seed = block_matrix(S["Q10seam"][0], Bm, B).vec
    res["Q10_block_equals_Z1_block_maxdev"] = float(np.abs(q10pm - z1pm).max())
    res["Z1_block_equals_c_etac_maxdev"] = float(np.abs(z1pm - c * e).max())
    Z1_partner = cs(c * z1pm); Z1_partner_Q10 = cs(c * q10pm); ec_diag = cs(e)
    res["C2_Z1_partner_equals_etac_diag_maxdev"] = float(np.abs(Z1_partner - ec_diag).max())
    res["C2_Q10_partner_equals_etac_diag_maxdev"] = float(np.abs(Z1_partner_Q10 - ec_diag).max())
    res["etac_block_trace_over_D"] = float(e.mean())
    res["etac_block_trace_prediction_2^(1-L/2)"] = float(2.0 ** (1 - L / 2))
    res["etac_diag_all_mean"] = float(ec_diag.mean())
    cc = central(E)
    res["C2_etac_diag_mean_central"] = float(ec_diag[cc].mean()); res["C2_etac_diag_std_central"] = float(ec_diag[cc].std())
    log(f"   C2: partner map {res['partner_map_maxdev']:.1e}, frame identities "
        f"{max(res[k] for k in res if k.startswith('C2_check')):.1e}, Z1 partner = <eta_c> {res['C2_Z1_partner_equals_etac_diag_maxdev']:.1e}; "
        f"Tr(Q^T eta_c Q)/D = {res['etac_block_trace_over_D']:.5f} (2^(1-L/2) = {res['etac_block_trace_prediction_2^(1-L/2)']:.5f}), "
        f"central mean {res['C2_etac_diag_mean_central']:.5f} std {res['C2_etac_diag_std_central']:.5f}")
    arr.update(Onn=Onn, Onn_minus=Onn_minus, Ox_partner=Ox_partner, Oz_partner=Oz_partner, Ox_diag_cplus=Ox_diag_cplus,
               Ox_diag_cminus=Ox_diag_cminus, Oz_diag_c=Oz_diag_c, Oz_partner_c=Oz_partner_c, Ox_partner_c=Ox_partner_c,
               Z1_partner=Z1_partner, ec_diag=ec_diag, c_r=c)
    return res


# ----------------------------------------------------------------------------- local charged operators (sample A)
def local_charged(L, B, E, U, nthreads, log):
    c = central(E); Ec = E[c]; Uc = U[:, c]; S = seeds(L); out = {}
    ect = ECT(L)
    for name in ("Q10", "Q01", "Q11", "zz", "Q10seam"):
        W, q = S[name]
        terms = omul(g_of(L, q), W)
        blk = block_matrix(terms, B, B)
        r, d, rm = central_stats(Ec, Uc, blk, name, rare=False, nthreads=nthreads)
        r["charges"] = list(q); r["block_is_diagonal"] = bool(blk.is_diag)
        if name == "Q01":
            idx = np.linspace(0, len(Ec) - 1, 6).astype(int); err = 0.0
            ni = np.arange(len(E))[c]
            for i in idx:
                u = B.embed(U[:, [ni[i]]])[:, 0]; mvec = apply_terms(L, ect, u)
                Wu = apply_terms(L, W, u); Wm = apply_terms(L, W, mvec)
                err = max(err, abs(u @ Wu - d.real[i]), abs(mvec @ Wm + d.real[i]))
            r["sanity_identity_maxerr"] = float(err)
        out[name] = r
        log(f"   charged {name}: mean={r['mean']:.2e} rms={r['rms_d']:.2e} rms_rm={r['rms_runmean']:.2e} ratio={r['ratio']:.2f} max imag {r['max_imag_d']:.1e}")
    return out


# ----------------------------------------------------------------------------- F3: naive charge frame (sample A)
def naive_frame(L, B, E, U, arr, nthreads, log, npair_max=300000, chunk=1024):
    S = seeds(L); Bm = Basis(L, B.eps, -B.q, B.m, B.p); c = B.cr()
    zzv = block_matrix(S["zz"][0], B, B).vec
    q10v = block_matrix(S["Q10"][0], Bm, B).vec              # <-|Q10|+>: Z_1-equivalent, in-block
    D = len(E); cs = central(E); Ec = E[cs]; Nw = len(Ec); idx_c = np.arange(D)[cs]
    Uw = U[:, cs]
    CM = np.cos(np.outer(E, TGRID)); SM = np.sin(np.outer(E, TGRID))
    rng = np.random.default_rng(1)
    npair = min(npair_max, Nw * D - Nw)
    flat = np.sort(rng.choice(Nw * D, npair, replace=False))
    rowp = flat // D; colp = flat % D
    keep = colp != idx_c[rowp]; flat = flat[keep]; rowp = rowp[keep]; colp = colp[keep]
    sub_om = np.empty(len(flat)); sub_O = np.empty(len(flat)); sub_Z = np.empty(len(flat))
    pO = np.empty(Nw); pZ = np.empty(Nw); C_O = np.zeros(len(TGRID)); C_Z = np.zeros(len(TGRID))
    cz = c * q10v
    for n0 in range(0, Nw, chunk):
        n1 = min(Nw, n0 + chunk); Ui = np.ascontiguousarray(Uw[:, n0:n1].T)
        Ox = (Ui * zzv[None, :]) @ U                         # <-,n|O_x|+,m> = (O_M)_{nm}
        Zc = (Ui * cz[None, :]) @ U                          # <-,n|Q10|+,m>  (W_n = c U_n)
        ii = np.arange(n1 - n0)
        pO[n0:n1] = Ox[ii, idx_c[n0:n1]] ** 2; pZ[n0:n1] = Zc[ii, idx_c[n0:n1]] ** 2
        a = np.searchsorted(rowp, n0); b = np.searchsorted(rowp, n1)
        rr = rowp[a:b] - n0; cc = colp[a:b]
        sub_O[a:b] = Ox[rr, cc] ** 2; sub_Z[a:b] = Zc[rr, cc] ** 2
        sub_om[a:b] = Ec[rowp[a:b]] - E[cc]
        for A, Cacc in ((Ox, C_O), (Zc, C_Z)):
            A2 = A ** 2
            P = A2 @ CM; Q = A2 @ SM
            Cacc += (CM[idx_c[n0:n1]] * P + SM[idx_c[n0:n1]] * Q).sum(0)
        del Ox, Zc
    C_O /= Nw; C_Z /= Nw
    small = np.abs(sub_om) < 0.05
    res = {"F3_plateau_Ox": float(pO.mean()), "F3_plateau_Z1": float(pZ.mean()), "F3_C0_Ox": float(C_O[0]), "F3_C0_Z1": float(C_Z[0]),
           "F3_offdiag_mean_Ox2_small_omega": float(sub_O[small].mean()) if small.any() else float("nan"),
           "F3_offdiag_mean_Z12_small_omega": float(sub_Z[small].mean()) if small.any() else float("nan"),
           "F3_npairs_sampled": int(len(flat)), "F3_npairs_small_omega": int(small.sum()), "F3_Nw": int(Nw),
           "F3_partner_Ox2_over_small_omega_Ox2": float(pO.mean() / sub_O[small].mean()) if small.any() else float("nan"),
           "F3_partner_Z12_over_small_omega_Z12": float(pZ.mean() / sub_Z[small].mean()) if small.any() else float("nan")}
    log(f"   F3: plateau O_x {res['F3_plateau_Ox']:.3e} (C(0)={C_O[0]:.3f}), plateau Z_1 {res['F3_plateau_Z1']:.3e} (C(0)={C_Z[0]:.3f}); "
        f"off-diag at small omega O_x {res['F3_offdiag_mean_Ox2_small_omega']:.2e} Z_1 {res['F3_offdiag_mean_Z12_small_omega']:.2e}")
    arr.update(sub_omega=sub_om, sub_Ox2=sub_O, sub_Z12=sub_Z, partner_Ox2=pO, partner_Z12=pZ, tgrid=TGRID, C_Ox=C_O, C_Z1=C_Z, Ec_window=Ec)
    return res


# ----------------------------------------------------------------------------- partner-block task (A-)
def partner_identification(L, hJK, log=print):
    """L <= 16: eigenvectors of A and A- (both computed), W_n vs eta_c^(e) U_n up to sign."""
    BA = Basis(L, 1, 1, 0, +1); BM = Basis(L, 1, -1, 0, +1)
    EA, UA = eigh_dense(H_block_dense(L, BA, hJK), True); EM, UM = eigh_dense(H_block_dense(L, BM, hJK), True)
    c = BA.cr()
    ov = np.abs(np.einsum("in,in->n", UM, c[:, None] * UA))
    return {"C1_partner_identification_maxdev": float((1 - ov).max()),
            "C1_partner_W_equals_ecU_maxdev": float(np.abs(UM * np.sign(np.einsum("in,in->n", UM, c[:, None] * UA))[None, :] - c[:, None] * UA).max()),
            "isospectral_maxdiff_recomputed": float(np.abs(EA - EM).max())}
