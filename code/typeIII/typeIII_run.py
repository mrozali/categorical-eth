"""
Z2^3 type-III chain: minimal calculations C1-C3 for the Fib-ETH invertible companion section.

Convention (as in the type-III section of the note, supplementary/note/categorical_eth_note.tex): sites j = 1..L (L even), index = j-1,
bit of site j = (s >> (j-1)) & 1.
    eta_o = prod_{j odd} X_j,  eta_e = prod_{j even} X_j,  eta_c = prod_j CZ_{j,j+1}.
    H = sum_j h_j (X_j + Z_{j-1}X_jZ_{j+1}) + J_j Z_jZ_{j+2} + K_j (X_jX_{j+2} + Z_{j-1}X_jX_{j+2}Z_{j+3}),
    random couplings (seed fixed).
Twisted sector: eta_e defect on the link (L,1). Terms straddling it have their part on the sites
1,2,... conjugated by eta_e (Z on even sites -> -Z).  Twisted generators: eta_o, eta_e, eta_c^(e) = eta_c Z_1.

Flip-adapted basis: orbits of <flip_o, flip_e> on bit strings, representative has bit(site 1) = bit(site 2) = 0,
block label t = s >> 2 (bits of sites 3..L).  |t; eps, q> = 1/2 sum_{a,b} eps^b q^a |flip_o^a flip_e^b (t<<2)>.
In this basis (block (eps,q), dim 2^{L-2}):  eta_e = eps,  eta_o = q,  eta_c = diag(eta_c(t)) (flip invariant),
O = Z_j Z_{j+2} = diag(o(t)),  Z_1 : (eps,q) -> (eps,-q) with coefficient +1 (bit 1 of the representative is 0),
eta_c^(e) = eta_c Z_1 : (eps,q) -> (eps,-q) with diag(eta_c(t)).

Role in this repository: the reference implementation (earlier chain with random couplings) against which the self-test
code/typeIII/typeIII_clean_tests.py checks the clean chain. Its run() writes typeIII_L{L}.npz + .json to WORK_DIR/typeIII_reference.
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import WORK_DIR  # noqa: E402
import numpy as np, scipy.sparse as sp, json, sys, time, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = WORK_DIR / "typeIII_reference"; DATA.mkdir(parents=True, exist_ok=True)   # only used by run(), which the self-test does not call

# ----------------------------------------------------------------------------- model
def couplings(L, seed=7):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.8, 1.2, L); J = rng.uniform(0.6, 1.0, L); K = rng.uniform(0.3, 0.6, L)
    return h, J, K

def pauli_terms(L, h, J, K, twist):
    """Yield (coef, Xsites, Zsites) with sites in 1..L, twist applied if twist=True (eta_e defect on link (L,1))."""
    def emit(coef, sites, kinds):
        # sites: unwrapped (may be <=0 or >L), kinds: 'X'/'Z'
        fwd = any(s > L for s in sites); bwd = any(s < 1 for s in sites)
        assert not (fwd and bwd)
        sign = 1.0; Xs = []; Zs = []
        for s, k in zip(sites, kinds):
            right = (fwd and s > L) or (bwd and s >= 1)
            sw = (s - 1) % L + 1
            if twist and right and sw % 2 == 0 and k == 'Z':
                sign = -sign                       # X_even Z X_even = -Z
            (Xs if k == 'X' else Zs).append(sw)
        return coef * sign, tuple(Xs), tuple(Zs)
    for j in range(1, L + 1):
        yield emit(h[j-1], [j], ['X'])
        yield emit(h[j-1], [j-1, j, j+1], ['Z', 'X', 'Z'])
        yield emit(J[j-1], [j, j+2], ['Z', 'Z'])
        yield emit(K[j-1], [j, j+2], ['X', 'X'])
        yield emit(K[j-1], [j-1, j, j+2, j+3], ['Z', 'X', 'X', 'Z'])

def mask(sites):
    m = 0
    for s in sites: m |= 1 << (s - 1)
    return m

def popcount(a):
    a = np.asarray(a, dtype=np.uint64)
    return np.array([bin(int(x)).count("1") for x in a]) if a.size < 64 else _popcount_vec(a)

def _popcount_vec(a):
    a = a.copy()
    c = np.zeros_like(a)
    while np.any(a):
        c += a & np.uint64(1); a >>= np.uint64(1)
    return c

def sparse_pauli(L, coef, Xs, Zs):
    N = 1 << L; s = np.arange(N, dtype=np.int64)
    rows = s ^ mask(Xs)
    sign = 1 - 2 * (_popcount_vec((s & mask(Zs)).astype(np.uint64)).astype(np.int64) & 1)
    return sp.csr_matrix((coef * sign.astype(float), (rows, s)), shape=(N, N))

def build_H(L, twist):
    h, J, K = couplings(L)
    H = None
    for coef, Xs, Zs in pauli_terms(L, h, J, K, twist):
        M = sparse_pauli(L, coef, Xs, Zs)
        H = M if H is None else H + M
    return H.tocsr()

def diag_op(L, fn):
    """Diagonal operator from a function of the bit array (N,L)."""
    N = 1 << L; s = np.arange(N, dtype=np.int64)
    bits = ((s[:, None] >> np.arange(L)) & 1)          # bits[s, j-1] = bit of site j
    return sp.diags(fn(bits).astype(float))

def eta_c_vals(bits):
    L = bits.shape[1]
    e = np.zeros(bits.shape[0], dtype=np.int64)
    for j in range(L):
        e += bits[:, j] * bits[:, (j + 1) % L]
    return 1 - 2 * (e & 1)

def full_ops(L):
    """eta_o, eta_e, eta_c, Z_1 as full-space sparse matrices."""
    eo = sparse_pauli(L, 1.0, tuple(range(1, L + 1, 2)), ())
    ee = sparse_pauli(L, 1.0, tuple(range(2, L + 1, 2)), ())
    ec = diag_op(L, eta_c_vals)
    z1 = diag_op(L, lambda b: 1 - 2 * b[:, 0])
    return eo, ee, ec, z1

# ----------------------------------------------------------------------------- flip-adapted blocks
def projector(L, eps, q):
    """Sparse P (2^L x 2^{L-2}): columns are |t; eps, q>."""
    N = 1 << L; s = np.arange(N, dtype=np.int64)
    a = s & 1; b = (s >> 1) & 1
    mo = mask(range(1, L + 1, 2)); me_ = mask(range(2, L + 1, 2))
    rep = s ^ (a * mo) ^ (b * me_)             # orbit representative: undo the flips that set bits of sites 1, 2
    assert np.all(rep & 3 == 0)
    t = rep >> 2
    val = 0.5 * (eps ** b) * (q ** a)
    return sp.csr_matrix((val.astype(float), (s, t)), shape=(N, N >> 2))

def block(H, P):
    return (P.T @ H @ P).toarray()

def rep_bits(L):
    T = 1 << (L - 2); t = np.arange(T, dtype=np.int64); s = t << 2
    return ((s[:, None] >> np.arange(L)) & 1)

def block_diag_ops(L, jO):
    """Diagonal arrays over the block label t: eta_c(t), o(t)=Z_jO Z_{jO+2}(t)."""
    b = rep_bits(L)
    ec = eta_c_vals(b)
    o = (1 - 2 * b[:, jO - 1]) * (1 - 2 * b[:, (jO + 2 - 1) % L])
    return ec.astype(float), o.astype(float)

# ----------------------------------------------------------------------------- analysis helpers
def rmean(E, frac=0.5):
    E = np.sort(E); n = len(E); lo, hi = int(n * (1 - frac) / 2), int(n * (1 + frac) / 2)
    s = np.diff(E[lo:hi]); r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return float(r.mean())

def running_mean(E, y, width):
    """Gaussian-kernel smoother of y(E)."""
    w = np.exp(-0.5 * ((E[:, None] - E[None, :]) / width) ** 2)
    return (w @ y) / w.sum(1)

def central(E, frac=0.5):
    n = len(E); lo, hi = int(n * (1 - frac) / 2), int(n * (1 + frac) / 2)
    return slice(lo, hi)

# ----------------------------------------------------------------------------- main
def run(L, jO=None, tol=1e-12, save=True, light=None, driver='evd'):
    import scipy.linalg as sl
    if light is None: light = L >= 16       # light: skip the untwisted ring and eps=-1 vectors, eigvalsh for q=-1
    def eigh(A): return sl.eigh(A, driver=driver, overwrite_a=True, check_finite=False)
    def eigvalsh(A): return sl.eigh(A, eigvals_only=True, driver=driver, overwrite_a=True, check_finite=False)
    t0 = time.time(); log = {}
    if jO is None:
        jO = 2 * (L // 4) + 1                      # odd site near L/2, away from the defect at link (L,1)
    log["L"] = L; log["jO"] = jO; log["dimM"] = 1 << (L - 2); log["light"] = bool(light)
    print(f"[L={L}] building operators ...", flush=True)
    Hu = build_H(L, twist=False); Ht = build_H(L, twist=True)
    eo, ee, ec, z1 = full_ops(L); ectw = ec @ z1
    def nrm(M): return float(abs(M).max()) if M.nnz else 0.0
    # ---- C1: identities (full space, sparse)
    log["C1_comm_Ht_eta_o"] = nrm(Ht @ eo - eo @ Ht)
    log["C1_comm_Ht_eta_e"] = nrm(Ht @ ee - ee @ Ht)
    log["C1_comm_Ht_eta_c_tw"] = nrm(Ht @ ectw - ectw @ Ht)
    log["C1_comm_Ht_eta_c_undressed"] = nrm(Ht @ ec - ec @ Ht)      # must be O(1): the dressing is needed
    log["C1_anticomm_eta_c_tw_eta_o"] = nrm(ectw @ eo + eo @ ectw)
    log["C1_comm_eta_c_tw_eta_e"] = nrm(ectw @ ee - ee @ ectw)
    log["C1_comm_Hu_eta_c"] = nrm(Hu @ ec - ec @ Hu)
    print(f"   identities: [Ht,eta_c^(e)]={log['C1_comm_Ht_eta_c_tw']:.1e}  {{eta_c^(e),eta_o}}={log['C1_anticomm_eta_c_tw_eta_o']:.1e}"
          f"  [Ht,eta_c undressed]={log['C1_comm_Ht_eta_c_undressed']:.2f}", flush=True)
    # ---- block diagonalization
    ecB, oB = block_diag_ops(L, jO)
    # check flip invariance of eta_c on one orbit (all four members equal)
    b = rep_bits(L)[:64]; s = (np.arange(64) << 2)
    for m in (1, 2, 3):
        sm = s ^ (m & 1) * mask(range(1, L + 1, 2)) ^ ((m >> 1) & 1) * mask(range(2, L + 1, 2))
        bm = ((sm[:, None] >> np.arange(L)) & 1)
        assert np.all(eta_c_vals(bm) == eta_c_vals(b)), "eta_c not flip invariant?!"
    spec_u = {}; spec_t = {}; vecs = {}
    for eps in (+1, -1):
        for q in (+1, -1):
            P = projector(L, eps, q)
            if not light:
                print(f"   untwisted block ({eps:+d},{q:+d}) ...", flush=True)
                spec_u[(eps, q)] = eigvalsh(block(Hu, P))
            need_vecs = (not light) or (eps == 1 and q == 1)
            print(f"   twisted   block ({eps:+d},{q:+d}) {'eigh' if need_vecs else 'eigvalsh'} ...", flush=True)
            t1 = time.time()
            if need_vecs:
                E, V = eigh(block(Ht, P)); vecs[(eps, q)] = V
            else:
                E = eigvalsh(block(Ht, P))
            spec_t[(eps, q)] = E
            print(f"      {time.time()-t1:.0f} s", flush=True)
    # ---- C1: spectra
    if spec_u:
        Eu_all = np.sort(np.concatenate(list(spec_u.values())))
        log["C1_untwisted_min_gap_union"] = float(np.diff(Eu_all).min())
        log["C1_untwisted_min_gap_blocks"] = float(min(np.diff(E).min() for E in spec_u.values()))
        log["C1_untwisted_r_blocks_flipresolved"] = {f"{k[0]:+d},{k[1]:+d}": rmean(E) for k, E in spec_u.items()}
    log["C1_twisted_isospectral_maxdiff"] = {f"eps={eps:+d}": float(abs(spec_t[(eps, 1)] - spec_t[(eps, -1)]).max()) for eps in (1, -1)}
    log["C1_twisted_min_gap_within_block"] = float(min(np.diff(E).min() for E in spec_t.values()))
    Et_all = np.sort(np.concatenate(list(spec_t.values())))
    gaps = np.diff(Et_all); nd = int((gaps < 1e-9).sum())
    log["C1_twisted_exact_doublets"] = nd; log["C1_twisted_levels"] = len(Et_all)
    log["C1_twisted_min_gap_between_doublets"] = float(gaps[gaps >= 1e-9].min())
    log["C1_twisted_r_blocks"] = {f"{k[0]:+d},{k[1]:+d}": rmean(E) for k, E in spec_t.items()}
    # tube identification of the partner: W_n = +- diag(eta_c) U_n
    ident = {}
    for eps in (1, -1):
        if (eps, -1) in vecs:
            U = vecs[(eps, 1)]; W = vecs[(eps, -1)]
            ov = np.abs(np.einsum('in,in->n', W, ecB[:, None] * U))
            ident[f"eps={eps:+d}"] = float((1 - ov).max())
    log["C1_partner_identification_maxdev"] = ident
    print(f"   doublets {nd}/{len(Et_all)-1}, isospectral {log['C1_twisted_isospectral_maxdiff']}, "
          f"partner ident {ident}, untwisted min gap {log.get('C1_untwisted_min_gap_union', float('nan')):.2e}", flush=True)
    # ---- C2: frame swap in the eps=+1 sector
    eps = +1; E = spec_t[(eps, 1)]; U = vecs[(eps, 1)]
    V = ecB[:, None] * U                                  # eta_c^(e) U_n  (block -): tube-identified partner
    if (eps, -1) in vecs:
        W = vecs[(eps, -1)]
        sgn = np.sign(np.einsum('in,in->n', W, ecB[:, None] * U)); W = W * sgn
        log["C2_W_equals_ecU_maxdev"] = float(abs(W - V).max())
    else:
        W = V; log["C2_W_equals_ecU_maxdev"] = None
    Onn = np.einsum('in,in->n', U, oB[:, None] * U)       # reduced element diagonal (O_M)_nn
    Onn_minus = np.einsum('in,in->n', W, oB[:, None] * W) # <-,n|O|-,n>, must equal Onn
    log["C2_O_diag_plus_minus_maxdev"] = float(abs(Onn - Onn_minus).max())
    # eta_o frame:  O_z = eta_o O  ->  diag +Onn (block +), -Onn (block -);  O_x = eta_c^(e) O -> partner elements
    Oz_diag_plus = +Onn; Oz_diag_minus = -Onn_minus
    Ox_partner = np.einsum('in,in->n', W, ecB[:, None] * (oB[:, None] * U))     # <-,n| eta_c^(e) O |+,n>
    Oz_partner = np.zeros_like(Onn)                                              # block diagonal operator: exactly 0
    # eta_c frame: |c,n> = (U_n (+) c W_n)/sqrt2 as a two-block vector.  Two-block ops:
    #   O: (x+,x-) -> (o x+, o x-);  eta_c^(e): (x+,x-) -> (ec x-, ec x+);  eta_o: (x+,x-) -> (x+, -x-)
    def Ox_apply(xp, xm): return ecB[:, None] * (oB[:, None] * xm), ecB[:, None] * (oB[:, None] * xp)
    def Oz_apply(xp, xm): return oB[:, None] * xp, -(oB[:, None] * xm)
    cp = (U, W); cm = (U, -W)                             # unnormalized (factor 1/2 applied below)
    def me(bra, ket_applied): return 0.5 * (np.einsum('in,in->n', bra[0], ket_applied[0]) + np.einsum('in,in->n', bra[1], ket_applied[1]))
    Ox_diag_cplus = me(cp, Ox_apply(*cp)); Ox_diag_cminus = me(cm, Ox_apply(*cm))
    Oz_diag_c = me(cp, Oz_apply(*cp))                     # must be 0
    Oz_partner_c = me(cm, Oz_apply(*cp))                  # <c=-,n| O_z |c=+,n>  = Onn
    Ox_partner_c = me(cm, Ox_apply(*cp))                  # must be 0
    log["C2_check_Ox_diag_cframe_eq_Onn"] = float(abs(Ox_diag_cplus - Onn).max())
    log["C2_check_Oz_diag_cframe_zero"] = float(abs(Oz_diag_c).max())
    log["C2_check_Oz_partner_cframe_eq_Onn"] = float(abs(Oz_partner_c - Onn).max())
    log["C2_check_Ox_partner_cframe_zero"] = float(abs(Ox_partner_c).max())
    log["C2_check_Ox_partner_oframe_eq_Onn"] = float(abs(Ox_partner - Onn).max())
    # local charged operator Z_1: partner elements <-,n|Z_1|+,n> (Z_1 = +1 on representatives: coefficient map + -> -)
    Z1_partner = np.einsum('in,in->n', W, U)             # <W_n| Z_1 |U_n>
    ec_diag = np.einsum('in,in->n', U, ecB[:, None] * U) # <+,n| eta_c |+,n>
    log["C2_Z1_partner_equals_etac_diag_maxdev"] = float(abs(Z1_partner - ec_diag).max())
    c = central(E)
    log["C2_etac_diag_mean_central"] = float(ec_diag[c].mean()); log["C2_etac_diag_std_central"] = float(ec_diag[c].std())
    log["C2_etac_trace_prediction_2^(1-L/2)"] = float(2.0 ** (1 - L / 2))
    print(f"   C2 checks: W=ecU {log['C2_W_equals_ecU_maxdev'] if log['C2_W_equals_ecU_maxdev'] is None else format(log['C2_W_equals_ecU_maxdev'], '.1e')}, frame identities "
          f"{max(log['C2_check_Ox_diag_cframe_eq_Onn'], log['C2_check_Oz_diag_cframe_zero'], log['C2_check_Oz_partner_cframe_eq_Onn'], log['C2_check_Ox_partner_cframe_zero']):.1e}, "
          f"Z1 partner = <eta_c> {log['C2_Z1_partner_equals_etac_diag_maxdev']:.1e}; <eta_c>_n mean {log['C2_etac_diag_mean_central']:.4f} "
          f"std {log['C2_etac_diag_std_central']:.4f} vs 2^(1-L/2)={log['C2_etac_trace_prediction_2^(1-L/2)']:.4f}", flush=True)
    # ---- C3: ETH of the reduced element in the (+,+) block (and (-,+) as a second sample)
    c3 = {}
    for eps in (1, -1):
        if (eps, 1) not in vecs: continue
        E = spec_t[(eps, 1)]; U = vecs[(eps, 1)]
        Od = np.einsum('in,in->n', U, oB[:, None] * U)
        c = central(E); Ec, Odc = E[c], Od[c]
        width = (Ec[-1] - Ec[0]) / 20
        mean = running_mean(Ec, Odc, width)
        Sd = float((Odc - mean).std())
        # off-diagonal: full matrix in the central window
        Uc = U[:, c]; Omat = Uc.T @ (oB[:, None] * Uc)
        om = np.abs(Ec[:, None] - Ec[None, :])
        res = {"Sigma_d": Sd, "r": rmean(E), "dimM": len(E), "width": float(width)}
        for w0 in (0.05, 0.2):
            sel = (om > 0) & (om < w0)
            vals = Omat[sel]
            res[f"Sigma_od2_w{w0}"] = float((vals ** 2).mean()); res[f"npairs_w{w0}"] = int(sel.sum())
            res[f"ratio_w{w0}"] = float(Sd ** 2 / (vals ** 2).mean())
            res[f"kurtosis_w{w0}"] = float((vals ** 4).mean() / (vals ** 2).mean() ** 2)
        res["mean_spacing_central"] = float(np.diff(Ec).mean())
        c3[f"eps={eps:+d}"] = res
        print(f"   C3 eps={eps:+d}: Sigma_d={Sd:.4e}  ratio(w=0.05)={res['ratio_w0.05']:.3f} ratio(w=0.2)={res['ratio_w0.2']:.3f} "
              f"kurt={res['kurtosis_w0.05']:.2f}  <r>={res['r']:.4f}  pairs {res['npairs_w0.05']}", flush=True)
    log["C3"] = c3
    # ---- figure 3: what the (eta_e, eta_o) charge frame sees for the sector-changing O_x and for Z_1 (eps=+1)
    eps = +1; E = spec_t[(eps, 1)]; U = vecs[(eps, 1)]; c = central(E); Ec = E[c]; Uc = U[:, c]
    Ox_cross = Uc.T @ (oB[:, None] * U)                  # <-,n|O_x|+,m> = (O_M)_{nm},  n in window, all m
    Z1_cross = Uc.T @ (ecB[:, None] * U)                 # <-,n|Z_1|+,m> = <+,n|eta_c|+,m>
    Nw = len(Ec); idx_c = np.arange(len(E))[c]
    diag_mask = np.zeros_like(Ox_cross, dtype=bool); diag_mask[np.arange(Nw), idx_c] = True
    om = Ec[:, None] - E[None, :]
    rng = np.random.default_rng(1); npair = min(300000, Ox_cross.size - Nw)
    flat = np.flatnonzero(~diag_mask); pick = rng.choice(flat, npair, replace=False)
    sub_omega = om.ravel()[pick]; sub_Ox2 = (Ox_cross.ravel()[pick]) ** 2; sub_Z12 = (Z1_cross.ravel()[pick]) ** 2
    partner_Ox2 = Ox_cross[diag_mask] ** 2; partner_Z12 = Z1_cross[diag_mask] ** 2
    # autocorrelation C(t) = (1/Nw) sum_{n in w} sum_m |O_nm|^2 cos((E_n-E_m)t)   (infinite-temperature window average)
    tgrid = np.concatenate([[0.0], np.logspace(-1, 3.5, 160)])
    def autocorr(A):
        A2 = A ** 2; out = np.empty(len(tgrid))
        for i, t in enumerate(tgrid):
            cn, sn = np.cos(Ec * t), np.sin(Ec * t); cm, sm = np.cos(E * t), np.sin(E * t)
            out[i] = (cn @ (A2 @ cm) + sn @ (A2 @ sm)) / Nw
        return out
    C_Ox = autocorr(Ox_cross); C_Z1 = autocorr(Z1_cross)
    log["F3_plateau_Ox"] = float(partner_Ox2.mean()); log["F3_plateau_Z1"] = float(partner_Z12.mean())
    log["F3_C0_Ox"] = float(C_Ox[0]); log["F3_C0_Z1"] = float(C_Z1[0])
    log["F3_offdiag_mean_Ox2_small_omega"] = float(sub_Ox2[np.abs(sub_omega) < 0.05].mean())
    log["F3_offdiag_mean_Z12_small_omega"] = float(sub_Z12[np.abs(sub_omega) < 0.05].mean())
    print(f"   F3: plateau O_x {log['F3_plateau_Ox']:.3e} (C(0)={C_Ox[0]:.3f}), plateau Z_1 {log['F3_plateau_Z1']:.3e} (C(0)={C_Z1[0]:.3f}); "
          f"off-diag |O_x|^2 at small omega {log['F3_offdiag_mean_Ox2_small_omega']:.2e}, |Z_1|^2 {log['F3_offdiag_mean_Z12_small_omega']:.2e}", flush=True)
    f3 = dict(sub_omega=sub_omega, sub_Ox2=sub_Ox2, sub_Z12=sub_Z12, partner_Ox2=partner_Ox2, partner_Z12=partner_Z12,
              tgrid=tgrid, C_Ox=C_Ox, C_Z1=C_Z1, Ec_window=Ec)
    log["seconds"] = time.time() - t0
    if save:
        eps = 1; E = spec_t[(eps, 1)]
        with open(DATA / f"typeIII_L{L}.json", "w") as f: json.dump(log, f, indent=1)
        np.savez_compressed(DATA / f"typeIII_L{L}.npz",
            E_plus=E, E_minus=spec_t[(eps, -1)], E_eps_minus_plus=spec_t[(-1, 1)], E_eps_minus_minus=spec_t[(-1, -1)],
            Eu=(np.array([spec_u[k] for k in [(1,1),(1,-1),(-1,1),(-1,-1)]]) if spec_u else np.zeros(0)),
            Onn=Onn, Onn_minus=Onn_minus, Ox_partner=Ox_partner, Oz_partner=Oz_partner,
            Ox_diag_cplus=Ox_diag_cplus, Ox_diag_cminus=Ox_diag_cminus, Oz_diag_c=Oz_diag_c,
            Oz_partner_c=Oz_partner_c, Ox_partner_c=Ox_partner_c,
            Z1_partner=Z1_partner, ec_diag=ec_diag, **f3)
        with open(DATA / f"typeIII_L{L}.json", "w") as f: json.dump(log, f, indent=1)
    print(f"[L={L}] done in {log['seconds']:.0f} s", flush=True)
    return log

if __name__ == "__main__":
    for L in [int(a) for a in sys.argv[1:]] or [12]:
        run(L)
