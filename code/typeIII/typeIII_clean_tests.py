"""
Validation tests for the clean type-III pipeline.  Run:  python typeIII_clean_tests.py   (all must pass, ~1 min)

The independent reference is the OLD module typeIII_run.py (imported read-only with bytecode writing disabled, its
couplings replaced by the uniform ones inside this test file only).
"""
import sys, os, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from typeIII_clean import *
from typeIII_clean_analysis import *

OLD = str(HERE)                              # code/typeIII/typeIII_run.py, the earlier disordered chain
sys.path.insert(0, OLD)
import typeIII_run as T3                      # noqa: E402  (reference implementation, read-only)

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (("   " + info) if info else ""), flush=True)


def set_old_couplings(hJK):
    T3.couplings = lambda L, seed=7: tuple(np.full(L, c) for c in hJK)


def nrm(M):
    M = M.tocsr(); M.eliminate_zeros(); return float(abs(M).max()) if M.nnz else 0.0


def blocks_all(L):
    """Every block of the full ring (both eps, q, ALL m, both p at self-conjugate k)."""
    out = []
    for eps in (1, -1):
        for m in range(L // 2):
            for q in (1, -1):
                if selfconj_k(L, eps, m):
                    out += [(eps, q, m, 1), (eps, q, m, -1)]
                else:
                    out.append((eps, q, m, None))
    return out


def test1_basis(L):
    N = 1 << L; S = Sym(L); s = np.arange(N, dtype=np.int64)
    Tt1 = S.Tt1(s); Rx = S.R(s); mo = S.mo; me = S.me
    worst = 0.0; worst_orth = 0.0; ok = True
    for (eps, q, m, p) in blocks_all(L):
        B = Basis(L, eps, q, m, p); Q = B.dense_Q()
        worst_orth = max(worst_orth, abs(Q.conj().T @ Q - np.eye(B.D)).max())
        TtQ = np.zeros_like(Q); TtQ[Tt1] = Q                       # (Tt Q)[Tt x] = Q[x]
        worst = max(worst, abs(TtQ - np.exp(1j * B.k) * Q).max())
        worst = max(worst, abs(Q[s ^ mo] - q * Q).max(), abs(Q[s ^ me] - eps * Q).max())
        if p is not None:
            RQ = np.zeros_like(Q); RQ[Rx] = Q
            worst = max(worst, abs(RQ - p * Q).max())
    check(f"1. L={L}: Q orthonormal, Tt Q = e^ik Q, eta_o Q = q Q, eta_e Q = eps Q, R Q = p Q", worst_orth < 1e-12 and worst < 1e-12,
          f"orth {worst_orth:.1e}, symmetry {worst:.1e}")
    tot = sum(Basis(L, *b).D for b in blocks_all(L))
    check(f"1. L={L}: sum of block dimensions = 2^L", tot == N, f"{tot} vs {N}")


def test2_completeness(L, hJK):
    set_old_couplings(hJK)
    Hfull = T3.build_H(L, twist=True).toarray()
    Eref = np.sort(np.linalg.eigvalsh(Hfull))
    Es = []; dev_full = 0.0; herm = 0.0
    for (eps, q, m, p) in blocks_all(L):
        B = Basis(L, eps, q, m, p)
        Hs = H_block_dense(L, B, hJK); Hf = H_block_dense(L, B, hJK, full_sum=True)
        dev_full = max(dev_full, abs(Hs - Hf).max()); herm = max(herm, abs(Hs - Hs.conj().T).max())
        # also against the dense Q^dag H Q
        Q = B.dense_Q()
        dev_full = max(dev_full, abs(Q.conj().T @ Hfull @ Q - Hs).max())
        Es.append(np.linalg.eigvalsh(Hs))
    Eu = np.sort(np.concatenate(Es))
    check(f"2. L={L}: union of block spectra = full dense spectrum of H_e", len(Eu) == len(Eref) and abs(Eu - Eref).max() < 1e-10,
          f"max dev {abs(Eu - Eref).max():.1e}")
    check(f"2. L={L}: seed-average block H = full-sum block H = Q^dag H Q (dense), Hermitian", dev_full < 1e-11 and herm < 1e-12,
          f"{dev_full:.1e}, herm {herm:.1e}")


def test3_partner(L, hJK):
    set_old_couplings(hJK)
    eo, ee, ec, z1 = T3.full_ops(L); ect = (ec @ z1).toarray()
    worst = 0.0; worst_iso = 0.0; worst_W = 0.0
    for (eps, m, p) in [(1, 0, 1), (1, 0, -1), (-1, (L - 2) // 4, 1)] + [(e, mm, None) for e in (1, -1) for mm in (1,) if not selfconj_k(L, e, mm)]:
        if p is not None and not selfconj_k(L, eps, m):
            continue
        Bp = Basis(L, eps, 1, m, p); Bm = Basis(L, eps, -1, m, p)
        assert np.array_equal(Bp.col, Bm.col)
        Qp = Bp.dense_Q(); Qm = Bm.dense_Q()
        M = Qm.conj().T @ ect @ Qp
        worst = max(worst, abs(M - np.diag(Bp.cr())).max())
        Ep, Up = np.linalg.eigh(H_block_dense(L, Bp, hJK)) if Bp.real else (np.linalg.eigvalsh(H_block_dense(L, Bp, hJK)), None)
        Em, Um = np.linalg.eigh(H_block_dense(L, Bm, hJK)) if Bm.real else (np.linalg.eigvalsh(H_block_dense(L, Bm, hJK)), None)
        worst_iso = max(worst_iso, abs(Ep - Em).max())
        if Up is not None:
            c = Bp.cr(); ov = abs(np.einsum("in,in->n", Um, c[:, None] * Up))
            worst_W = max(worst_W, (1 - ov).max())
    check(f"3. L={L}: Q_-^T eta_c^(e) Q_+ (full-space operator) = diag(c(x0)), c = +-1", worst < 1e-12, f"{worst:.1e}")
    check(f"3. L={L}: isospectrality q=+- ; W_n = +- eta_c^(e) U_n", worst_iso < 1e-11 and worst_W < 1e-9, f"iso {worst_iso:.1e}, W {worst_W:.1e}")


def test4_observables(L, hJK):
    """Every observable block matrix against a full-space computation with full-space eigenvectors, operators built with the OLD code."""
    set_old_couplings(hJK)
    j = jO_of(L)
    X = lambda s: T3.sparse_pauli(L, 1.0, (s,), ()); Z = lambda s: T3.sparse_pauli(L, 1.0, (), (s,))
    eo, ee, ec, z1 = T3.full_ops(L); ect = (ec @ z1).tocsr(); I = sp.identity(1 << L, format="csr")
    Xc = X(j) - Z(j - 1) @ X(j) @ Z(j + 1)
    full = {
        "zz": (Z(j) @ Z(j + 2), (0, 0)),
        "field": (X(j) + Z(j - 1) @ X(j) @ Z(j + 1), (0, 0)),
        "pair": (X(j) @ X(j + 2) + Z(j - 1) @ X(j) @ X(j + 2) @ Z(j + 3), (0, 0)),
        "Q10": (Z(j), (1, 0)), "Q01": (Xc, (0, 1)), "Q11": (Z(j + 2) @ Xc, (1, 1)), "Q10seam": (Z(1), (1, 0)),
    }
    S = seeds(L); worst = {}
    for (eps, m, p, nm) in [(1, 0, 1, "A"), (1, 0, -1, "B")] + ([(-1, (L - 2) // 4, 1, "C")] if (L // 2) % 2 == 1 else []):
        B = Basis(L, eps, 1, m, p)
        E, U = np.linalg.eigh(H_block_dense(L, B, hJK)); Phi = B.embed(U)
        for name, (Wf, q) in full.items():
            g = {(0, 0): I, (1, 0): ect, (0, 1): eo, (1, 1): 1j * (ect @ eo)}[q]
            Mfull = Phi.conj().T @ ((g @ Wf) @ Phi)
            blk = block_matrix(omul(g_of(L, q), S[name][0]), B, B)
            Mblk = U.conj().T @ (blk.todense() @ U)
            worst[(nm, name)] = abs(Mfull - Mblk).max()
        # dressed frame-swap operators: O_z = eta_o zz, O_x = eta_c^(e) zz inside the block (+,+), partner block via W = c U
        Bm = Basis(L, eps, -1, m, p); c = B.cr(); Wv = Bm.embed(c[:, None] * U)
        zzf = full["zz"][0]
        for lbl, Of in (("Oz=eta_o zz", eo @ zzf), ("Ox=ect zz", ect @ zzf)):
            for (b1, b2, tag) in ((Phi, Phi, "++"), (Wv, Phi, "-+"), (Wv, Wv, "--")):
                Mf = b1.conj().T @ (Of @ b2)
                # structural prediction
                zzB = block_matrix(S["zz"][0], B, B).vec
                if lbl.startswith("Oz"):
                    pred = {"++": U.T @ (zzB[:, None] * U), "-+": np.zeros((B.D, B.D)), "--": -(U.T @ (zzB[:, None] * U))}[tag]
                else:
                    pred = {"++": np.zeros((B.D, B.D)), "-+": U.T @ (zzB[:, None] * U), "--": np.zeros((B.D, B.D))}[tag]
                    if tag == "-+":
                        pred = (c[:, None] * U).T @ (c[:, None] * (zzB[:, None] * U))
                worst[(nm, lbl + tag)] = abs(Mf - pred).max()
        # Z_1 partner and eta_c expectation, full space
        Z1f = full["Q10seam"][0]
        Z1p = np.einsum("in,in->n", Wv.conj(), Z1f @ Phi); etacd = np.einsum("in,in->n", Phi.conj(), ec @ Phi)
        worst[(nm, "Z1 partner vs <eta_c>")] = abs(Z1p - etacd).max()
        worst[(nm, "eta_c block diagonal in orbit basis")] = abs(Phi.conj().T @ (ec @ Phi) - U.T @ (block_matrix(ETAC(L), B, B).todense() @ U)).max()
    bad = {k: v for k, v in worst.items() if v > 1e-10}
    check(f"4. L={L}: all observable block matrices (neutral, charged, dressed, Z_1 partner) = full-space matrix elements", not bad,
          f"max {max(worst.values()):.1e} over {len(worst)} comparisons" + (f"; BAD {bad}" if bad else ""))


def test5_identities(L, hJK):
    set_old_couplings(hJK)
    Ht = T3.build_H(L, True).tocsr(); Hu = T3.build_H(L, False).tocsr()
    eo, ee, ec, z1 = T3.full_ops(L); ect = (ec @ z1).tocsr()
    N = 1 << L; s = np.arange(N, dtype=np.int64); S = Sym(L)
    perm = lambda f: sp.csr_matrix((np.ones(N), (f(s), s)), shape=(N, N))
    Tt = perm(S.Tt1); R = perm(S.R); T = perm(S.T); I = sp.identity(N, format="csr")
    P = I
    for _ in range(L // 2):
        P = Tt @ P
    d = {"[H,Tt]": nrm(Ht @ Tt - Tt @ Ht), "Tt^(L/2)-eta_e": nrm(P - ee), "[H,R]": nrm(Ht @ R - R @ Ht), "R Tt R - Tt^-1": nrm(R @ Tt @ R - Tt.T),
         "[Tt,ect]": nrm(Tt @ ect - ect @ Tt), "[R,ect]": nrm(R @ ect - ect @ R), "[H,eo]": nrm(Ht @ eo - eo @ Ht), "[H,ee]": nrm(Ht @ ee - ee @ Ht),
         "[H,ect]": nrm(Ht @ ect - ect @ Ht), "{ect,eo}": nrm(ect @ eo + eo @ ect), "[Tt,eo]": nrm(Tt @ eo - eo @ Tt), "[Tt,ee]": nrm(Tt @ ee - ee @ Tt),
         "[R,eo]": nrm(R @ eo - eo @ R), "[Hu,T]": nrm(Hu @ T - T @ Hu), "T eo T^-1 - ee": nrm(T @ eo @ T.T - ee), "[Hu,eta_c]": nrm(Hu @ ec - ec @ Hu),
         "[Hu,R]": nrm(Hu @ R - R @ Hu)}
    und = nrm(Ht @ ec - ec @ Ht)
    check(f"5. L={L}: spatial/internal identities (sparse, full space)", max(d.values()) < 1e-11 and und > 0.5, f"max {max(d.values()):.1e}, undressed commutator {und:.2f}")
    mf = identities(L, hJK, nvec=2)
    exact = {k: v for k, v in mf.items() if k.startswith("C1") and isinstance(v, float) and "undressed" not in k}
    check(f"5. L={L}: matrix-free identities agree (all exact ones ~ 1e-15, undressed O(1))",
          max(exact.values()) < 1e-11 and mf["C1_comm_He_eta_c_undressed"] > 0.5 and mf["C1u_comm_Hu_T"] < 1e-11 and mf["C1u_comm_Hu_R"] < 1e-11
          and mf["C1u_comm_Hu_eta_c"] < 1e-11 and mf["C1u_T_eta_o_Tinv_eq_eta_e"], f"max {max(exact.values()):.1e}, undressed {mf['C1_comm_He_eta_c_undressed']:.2f}")
    # matrix-free vs sparse equality of the operators themselves
    v = np.random.default_rng(3).standard_normal(N)
    err = max(np.abs(apply_terms(L, H_terms_full(L, hJK, "e"), v) - Ht @ v).max(), np.abs(apply_terms(L, ECT(L), v) - ect @ v).max(),
              np.abs(apply_terms(L, H_terms_full(L, hJK, False), v) - Hu @ v).max(), np.abs(apply_terms(L, ETA_O(L), v) - eo @ v).max(),
              np.abs(apply_terms(L, ETAC(L), v) - ec @ v).max(), np.abs(apply_terms(L, Z1D(L), v) - z1 @ v).max())
    check(f"5. L={L}: matrix-free operators = old-code sparse operators", err < 1e-12, f"{err:.1e}")
    ch = charges_check(L, hJK)
    check(f"5. L={L}: charges of the local seeds (commute/anticommute with eta_o, eta_c^(e); commute with eta_e)", all(c["pass"] for c in ch.values()),
          "; ".join(f"{k}:({c['q_o']},{c['q_c']})" for k, c in ch.items()))


def test5b_Tmap(L, hJK):
    set_old_couplings(hJK)
    He = T3.build_H(L, True).toarray()
    # eta_o-twisted chain
    N = 1 << L
    Ho = sum((sp.csr_matrix((c * psign(np.arange(N) & z), (np.arange(N) ^ x, np.arange(N))), shape=(N, N))
              for (c, x, z) in sum((terms_at(L, j, hJK, "o") for j in range(1, L + 1)), [])), sp.csr_matrix((N, N))).toarray()
    de = abs(np.linalg.eigvalsh(He) - np.linalg.eigvalsh(Ho)).max()
    # T maps the eta_e-twisted chain onto the eta_o-twisted one (defect moved by one link, so equal up to a gauge move): spectra agree
    check(f"5b. L={L}: spectrum(eta_o-twisted) = spectrum(eta_e-twisted)  (T-map)", de < 1e-10, f"max {de:.1e}, dim {N}")
    # untwisted ring: (eps,q) = (+,-) vs (-,+) blocks
    Hu = T3.build_H(L, False).toarray()
    eo = T3.full_ops(L)[0].toarray(); ee = T3.full_ops(L)[1].toarray()
    def sector(eps, q):
        Pm = (np.eye(N) + eps * ee) @ (np.eye(N) + q * eo) / 4
        w, V = np.linalg.eigh(Pm); V = V[:, w > 0.5]
        return np.linalg.eigvalsh(V.T @ Hu @ V)
    a = sector(1, -1); b = sector(-1, 1)
    check(f"5b. L={L}: untwisted (eps,q)=(+,-) spectrum = (-,+) spectrum", len(a) == len(b) and abs(a - b).max() < 1e-10, f"dim {len(a)}, max {abs(a - b).max():.1e}")


def test6_frameswap(L, hJK):
    arr, res, _ = analyze_sample(L, "A", (1, 1, 0, 1), "vec", hJK, nthreads=1, log=lambda *a: None)
    c2 = res["C2"]
    ident = [c2[k] for k in c2 if k.startswith("C2_check") or k in ("partner_map_maxdev", "C2_O_diag_plus_minus_maxdev")]
    check(f"6. L={L}: frame-swap identities and C2_O_diag_plus_minus", max(ident) < 1e-11, f"max {max(ident):.1e}")
    check(f"6. L={L}: Z_1 partner = <eta_c> exactly; Q10 block = Z_1 block; eta_c block diagonal in orbit basis",
          c2["C2_Z1_partner_equals_etac_diag_maxdev"] < 1e-12 and c2["C2_Q10_partner_equals_etac_diag_maxdev"] < 1e-12
          and c2["Q10_block_equals_Z1_block_maxdev"] < 1e-12 and c2["Z1_block_equals_c_etac_maxdev"] < 1e-12 and c2["etac_block_is_diagonal_in_orbit_basis"],
          f"{c2['C2_Z1_partner_equals_etac_diag_maxdev']:.1e}, {c2['Q10_block_equals_Z1_block_maxdev']:.1e}")
    return res


def test7_regression():
    hJK = (1.0, 0.8, 0.45); L = 12
    B = Basis(L, 1, 1, 1)                                    # eps=+1, q=+1, m=1, no reflection
    E = np.linalg.eigvalsh(H_block_dense(L, B, hJK))
    r = rmean(E, 0.5)
    check("7. regression vs probe: L=12, couplings (1,0.8,0.45), eps=+1 q=+1 m=1: dim 170, r = 0.5309", B.D == 170 and abs(r - 0.5309) < 5e-5, f"dim {B.D}, r = {r:.4f}")


def test8_numerics(hJK):
    L = 10
    B = Basis(L, 1, 1, 0, +1); H = H_block_dense(L, B, hJK)
    Ea = sl.eigh(H.copy(order="F"), driver="evd", eigvals_only=True); Eb = sl.eigh(H.copy(order="F"), driver="evr", eigvals_only=True)
    E, U = eigh_dense(H.copy(order="F"), True, driver="evr")
    check("8. evd vs evr drivers agree; evr eigenvectors orthonormal and diagonalize", abs(Ea - Eb).max() < 1e-11 and abs(U.T @ H @ U - np.diag(E)).max() < 1e-10)
    # chunked running mean = dense kernel
    rng = np.random.default_rng(0); En = np.sort(rng.standard_normal(300)); y = rng.standard_normal(300); w = 0.4
    K = np.exp(-0.5 * ((En[:, None] - En[None, :]) / w) ** 2)
    check("8. chunked Gaussian running mean = dense kernel", abs(running_mean(En, y, w, chunk=77) - (K @ y) / K.sum(1)).max() < 1e-13)
    # window_stats vs brute force with a sparse operator
    Bq = Basis(L, 1, 1, 0, +1); blk = block_matrix(seeds(L)["field"][0], Bq, Bq); Eq, Uq = np.linalg.eigh(H)
    Mfull = Uq.T @ (blk.todense() @ Uq)
    ws = [0.3, 1.0, 3.0]
    d, cnt, m2, m4 = window_stats(Eq, Uq, blk, ws, nthreads=2, chunk=13)
    om = np.abs(Eq[:, None] - Eq[None, :]); ok = True
    for i, wv in enumerate(ws):
        sel = (om > 0) & (om < wv); v = Mfull[sel] ** 2
        ok &= (cnt[i] == sel.sum()) and abs(m2[i] - v.mean()) < 1e-12 and abs(m4[i] - (v ** 2).mean()) < 1e-12
    check("8. window_stats (chunked, threaded) = brute-force pair statistics", ok and abs(d - np.diag(Mfull)).max() < 1e-12)
    # the 32-bit LAPACK lwork overflow threshold the driver switch relies on
    import scipy.linalg.lapack as lp
    check("8. eigensolver driver rule: evd for D<30000, evr beyond", lp.dsyevr_lwork(47700)[0] < 2 ** 31, "dsyevr lwork(47700) = %d" % lp.dsyevr_lwork(47700)[0])


if __name__ == "__main__":
    t0 = time.time(); hJK = HJK_DEFAULT
    for L in (8, 10, 12):
        test1_basis(L)
    for L in (8, 10):
        test2_completeness(L, hJK)
    for L in (8, 10):
        test3_partner(L, hJK)
    for L in (10, 14):
        test4_observables(L, hJK)
    for L in (8, 10):
        test5_identities(L, hJK)
    for L in (10, 12):
        test5b_Tmap(L, hJK)
    test6_frameswap(10, hJK); test6_frameswap(12, hJK)
    test7_regression()
    test8_numerics(hJK)
    nfail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - nfail}/{len(RESULTS)} tests passed in {time.time() - t0:.0f} s")
    sys.exit(1 if nfail else 0)
