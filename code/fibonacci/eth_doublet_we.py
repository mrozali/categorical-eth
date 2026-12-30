"""
Full PHASED matrix-element identity of the (tau, taubar) tube-algebra
doublet, extending the MODULI-only result of eth_mat2_identity.py.

ROLE IN THE REPOSITORY.  The intertwiner U built here from the Hamiltonians
is a numerical reference, used by lasso_lib.py as the target for the lattice
construction.  It pairs twisted momentum k with untwisted -k, so it is the
tube-algebra intertwiner E_21 composed with a lattice reflection (the check
code/checks/check_intertwiner_exact.py prints the per-block relation
E21_spec K_u = z E21_cov).  The current j is odd under that reflection, so the
phased test of j in main() below fails by construction, and at odd L the
antiunitary reflection gates fail because no reflection centre D exists for
the twisted chain.  Neither concerns the paper's intertwiner: the
closed-form E_21 of eth_lasso_exact.py and check_intertwiner_exact.py
transports eps, c and j with coefficient +1 at every L checked.

Background: the (tau, taubar) representation of the tube algebra is
realized as two isospectral copies -- untwisted W_- (the W_tau < 0 sector
of the periodic L-site chain) and twisted sector "1" (the T^L = 1
eigenspace of the (L+1)-site marked-defect chain).  eth_mat2_identity.py
showed that neutral observables {eps, c2, j} have equal MODULI |O_mn| on
the two copies, block by momentum block, with independent per-block
eigenbases (phase information discarded).

A separate construction built a canonical intertwiner U
(the E_12 tube matrix unit, W_1 -> W_-) using ONLY the family of
Hamiltonians H(1.25), H(0.8) (with H(0.0) held out as an unused
canonicity gate): joint (H, T) eigenbasis, momentum blocks paired
k_tw -> -k_untw (measured), in-block phase fixed by H(0.8) relative to
H(1.25), and verified U @ H_tw @ U^dagger == H_untw at ~1e-13 for all
three lambda.

THIS SCRIPT: reuses that SAME U (rebuilt here from the Hamiltonians only,
exactly as in the original construction) and tests it against the physical
neutral observables of eth_lib.py -- which were NEVER used to build U:

    Om = Vm^dagger O_untw Vm        (untwisted W_- block)
    O1 = Q1^dagger  O_tw   Q1        (twisted sector-1 block)
    U @ O1 @ U^dagger  ==?  Om        (exact, phased, at machine precision)

Because U is built purely from H, this is a non-tautological test: if it
holds, the ENTIRE tube-algebra structure -- not just H -- acts identically
on the two multiplicity slots of (tau, taubar), phases included.  Also
reports the original construction's spin-1 (Mat_2) gate: the seven tube generators
(4 central idempotents + E11, E22, E12, E21) all commute with
H_tot(lambda) = H_untw(lambda) (+) H_tw(lambda) for lambda = 0, 0.8, 1.25.

Dense only, L = 8, 10 (Lucas(L), Lucas(L+1) dimensional Hilbert spaces --
small enough for full dense diagonalization).

Does NOT modify the original noncentral-tube construction, eth_lib.py, eth_mat2_identity.py,
eth_untwisted.py, eth_twisted.py, fib_chain_L22.py, or
twisted_tube_complete.py; the relevant construction of the original
run() is duplicated here (by design) so this script is
self-contained.

EXTENSION (K-completion): the phased test above found j fails badly at
both L, and c2 fails at L=10, while their per-block moduli (and the
basis-free sorted-eigenvalue spectra) are exact.  Diagnosis:
a THIRD symmetry -- lattice reflection K -- commutes with the WHOLE
H(lambda) family but is not itself expressible as some H(lambda'), so it
can pin relative phases H(0.8) alone leaves free.  REFINEMENT found here:
the plain (unitary) geometric reflection from
fib_chain_twisted.build_parity_op does NOT commute with the
categorically-complete build_H_tw for ANY reflection center D -- the
chiral seam braiding (H_tw has a genuinely nonzero imaginary part) means
a naive spatial reflection is not a symmetry.  What DOES commute exactly
(to ~1e-14, at every lambda, D = L//2) is reflection COMPOSED WITH COMPLEX
CONJUGATION -- an ANTIUNITARY operator A = K @ C.  Consequences, derived
and verified numerically below: (i) the untwisted side needs the same
antiunitary treatment for TYPE-consistency (even though H_untw is real,
so its own K alone already commutes -- conjugation is trivial on the
operator but not on its complex momentum eigenvectors); (ii) transporting
an antiunitary operator through the unitary intertwiner U uses U (.) U^T
(transpose), NOT U (.) U^dagger; (iii) restricting an antiunitary operator
to an invariant subspace V requires the conjugate basis on the output side,
V^dagger (.) V.conj(), not V^dagger (.) V; (iv) EVERY momentum block (not
just self-conjugate ones) carries an a priori arbitrary overall U(1) phase
from phase_align's seed convention, invisible to H (which only cares about
relative phases) -- so the naive "||U K U^T - K|| large only at flagged
blocks" prediction does NOT hold pointwise (it is large everywhere, from
that harmless overall-phase freedom); the physically relevant fix is
specifically the RELATIVE phase between H(0.8)-disconnected components
within a flagged block, extracted from K's restriction to that block
(found here to be an index-diagonal antiunitary involution in the shared
H(1.25) eigenbasis, since H(1.25) is non-degenerate there) via
sqrt(K_untw-side / K_tw-side) per index, sign-consistency-fixed within
each H(0.8)-component, then averaged to one phase per component and
reapplied on top of the original H(0.8) solution -- leaving already-
connected (ncomp=1) blocks' RELATIVE internal structure exactly as
H(0.8) fixed it (only their overall block phase additionally gets pinned,
which does not affect eps/c2/j since those are momentum-block-diagonal
observables and never see a block's overall phase).  Verified per block:
the corrected intertwiner simultaneously satisfies K, H(1.25), H(0.8), AND
the held-out H(0.0) canonicity gate at machine precision.

Run:  python eth_doublet_we.py
"""

import numpy as np
import scipy.sparse as sp
import sys

from fib_syk_lib import Chain, phi, build_Wtau, tau_cyc  # noqa: E402
from fib_chain_L22 import build_H_sparse, fib_states_int  # noqa: E402
from twisted_tube_complete import build_T_tau, build_H_tw  # noqa: E402
from eth_lib import untwisted_observables, twisted_observables  # noqa: E402
from fib_chain_twisted import build_parity_op  # noqa: E402

OBS_NAMES = ("eps", "c2", "j")
GATE_TOL = 1e-9
FAILS = []


def gate(name, val, tol=1e-10):
    ok = val < tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {val:.2e}")
    if not ok:
        FAILS.append(name)
    return ok


def phase_align(Bt, Bu, tol=1e-8):
    """Diagonal phases theta with e^{i(th_m - th_n)} Bt_mn = Bu_mn on a
    spanning tree of the |Bt|-adjacency graph; returns phases + max edge
    residual over ALL edges (consistency of the alignment).
    [Logic of the original construction, not modified; only
    instrumented to also return (a) the number of connected components of
    the adjacency graph, i.e. how many INDEPENDENT phase seeds this block
    needed, and (b) comp_id, the component label of each index.  Each
    extra component beyond 1 is an unresolved relative-phase gauge freedom
    of U within that momentum block: H(0.8) does not connect those
    H(1.25)-eigenstates, so their relative phase is arbitrary (seeded to 0)
    rather than fixed by the construction.]"""
    n = Bt.shape[0]
    th = np.full(n, np.nan)
    comp_id = np.full(n, -1, dtype=int)
    adj = np.abs(Bt) > tol * np.abs(Bt).max()
    ncomp = 0
    while np.isnan(th).any():                 # seed EVERY connected component
        seed = int(np.where(np.isnan(th))[0][0])
        th[seed] = 0.0
        comp_id[seed] = ncomp
        ncomp += 1
        for _ in range(n):
            for m in range(n):
                if np.isnan(th[m]):
                    continue
                for k in np.where(adj[m])[0]:
                    if np.isnan(th[k]):
                        th[k] = th[m] - np.angle(Bu[m, k] / Bt[m, k])
                        comp_id[k] = comp_id[m]
    D = np.exp(1j * th)
    res = np.abs(D[:, None] * Bt * D.conj()[None, :] - Bu)[adj].max()
    return D, res, ncomp, comp_id


def build_K_untw(ch):
    """Lattice reflection on the untwisted periodic L-site chain: dense
    permutation matrix, built from the SAME bit-reversal convention as
    common/code/fib_chain_L22.py's parity_split (its inner `reflect`
    function / refl_map), applied to the FULL basis instead of a
    projected subspace V.  [Duplicates ~6 lines of that file's logic by
    design; fib_chain_L22.py itself is not modified.]"""
    L = ch.M
    states = ch.states
    idx = ch.index
    N = states.size

    def reflect(s):
        r = 0
        for i in range(L):
            r |= ((s >> i) & 1) << (L - 1 - i)
        return r

    K = np.zeros((N, N), dtype=complex)
    for si in range(N):
        sj = idx[reflect(int(states[si]))]
        K[sj, si] = 1.0
    return K


def build_K_tw_calibrated(ch_t, H_probe, L):
    """Lattice reflection on the (L+1)-link marked-defect chain, via
    common/code/fib_chain_twisted.py's build_parity_op(states_int, M, D)
    (imported unmodified).  D (the reflection center, i.e. the 'defect
    site' in that function's own convention) is not a priori guaranteed
    to coincide with the seam convention of twisted_tube_complete's
    build_H_tw (T = g0^dagger tau_cyc, densities seeded at bulk links
    1, 2 away from the seam at link 0) -- so D is CALIBRATED here by
    scanning D = 0..M-1.

    IMPORTANT (found empirically): plain unitary [K, H_probe] = 0 has NO
    solution for any D -- the categorically-complete H_tw has a genuinely
    complex (chirally braid-dressed) seam, max|Im H_tw| != 0, so naive
    geometric reflection is not a symmetry for ANY center.  What DOES
    commute exactly is reflection combined with complex conjugation (the
    antiunitary K @ H_probe.conj() @ K^dagger == H_probe), so THAT is the
    criterion scanned here."""
    M = L + 1
    scan = []
    for D in range(M):
        K = build_parity_op(ch_t.states, M, D).toarray().astype(complex)
        res = float(np.linalg.norm(K @ H_probe.conj() @ K.conj().T - H_probe))
        scan.append((D, res))
    D_star, res_star = min(scan, key=lambda x: x[1])
    K_star = build_parity_op(ch_t.states, M, D_star).toarray().astype(complex)
    return K_star, D_star, res_star, scan


def build_doublet(L, lams=(0.0, 0.8, 1.25)):
    """Reproduce the original construction of
    Vm (W_- block), Q1 (twisted sector 1), and the canonical intertwiner U
    -- built from H(1.25), H(0.8) only, H(0.0) held out as a canonicity
    gate.  Prints (and gates) the same checks as the original construction.
    Returns a dict with everything needed downstream (Hilbert spaces,
    Hamiltonians, U, and the pieces needed for the Mat_2 generators)."""
    print(f"\n=== L = {L}: rebuilding Vm, Q1, U (noncentral_tube construction) ===")
    ch_u, ch_t = Chain(L), Chain(L + 1)
    Du, Dt = ch_u.D, ch_t.D
    W_u = build_Wtau(ch_u)
    T = build_T_tau(ch_t, dagger=True)
    TL = np.linalg.matrix_power(T, L)
    evT, VT = np.linalg.eig(TL)
    Q1, _ = np.linalg.qr(VT[:, np.abs(evT - 1) < 1e-6])          # sector 1
    Q2, _ = np.linalg.qr(VT[:, np.abs(evT - np.exp(4j * np.pi / 5)) < 1e-6])
    Q3, _ = np.linalg.qr(VT[:, np.abs(evT - np.exp(-4j * np.pi / 5)) < 1e-6])
    wv, wU = np.linalg.eigh(W_u)
    Vp, Vm = wU[:, wv > 0], wU[:, wv < 0]
    print(f"  dims: untw (W+, W-) = ({Vp.shape[1]}, {Vm.shape[1]});  "
          f"tw (1,2,3) = ({Q1.shape[1]}, {Q2.shape[1]}, {Q3.shape[1]})")

    Hu = {lam: build_H_sparse(L, lam, fib_states_int(L)).toarray()
          for lam in lams}
    Ht = {lam: build_H_tw(ch_t, T, lam, L) for lam in lams}

    # 1. cross-sector isospectrality (gate of the original construction)
    for lam in lams:
        Eu = np.sort(np.linalg.eigvalsh(Vm.conj().T @ Hu[lam] @ Vm))
        Et = np.sort(np.linalg.eigvalsh(Q1.conj().T @ Ht[lam] @ Q1))
        gate(f"lam={lam}: sigma_untw(tau) == sigma_tw(1)",
             float(np.abs(Eu - Et).max()))

    # 2. canonical intertwiner from lam = 1.25 and 0.8; gate on lam = 0.
    A_t = Q1.conj().T @ Ht[1.25] @ Q1
    A_u = Vm.conj().T @ Hu[1.25] @ Vm
    B_t = Q1.conj().T @ Ht[0.8] @ Q1
    B_u = Vm.conj().T @ Hu[0.8] @ Vm
    C_t = Q1.conj().T @ Ht[0.0] @ Q1
    C_u = Vm.conj().T @ Hu[0.0] @ Vm

    T_t_blk = Q1.conj().T @ T @ Q1
    T_u_blk = Vm.conj().T @ tau_cyc(ch_u).astype(complex) @ Vm

    def blocks(Top):
        ev, V = np.linalg.eig(Top)
        ks = np.round(np.angle(ev) * L / (2 * np.pi)).astype(int) % L
        return {k: np.linalg.qr(V[:, np.where(ks == k)[0]])[0]
                for k in range(L) if (ks == k).sum()}

    bt, bu = blocks(T_t_blk), blocks(T_u_blk)
    Ublocks, resmax, canonmax = {}, 0.0, 0.0
    comp_report = []
    block_info = []
    for kt, Qt in bt.items():
        ku = (-kt) % L
        Qu = bu[ku]
        At_b, Au_b = Qt.conj().T @ A_t @ Qt, Qu.conj().T @ A_u @ Qu
        Bt_b, Bu_b = Qt.conj().T @ B_t @ Qt, Qu.conj().T @ B_u @ Qu
        Ct_b, Cu_b = Qt.conj().T @ C_t @ Qt, Qu.conj().T @ C_u @ Qu
        ea, Va_b = np.linalg.eigh(0.5 * (At_b + At_b.conj().T))
        eb, Vb_b = np.linalg.eigh(0.5 * (Au_b + Au_b.conj().T))
        Bt_bb = Va_b.conj().T @ Bt_b @ Va_b
        Bu_bb = Vb_b.conj().T @ Bu_b @ Vb_b
        D, res, ncomp, comp_id = phase_align(Bt_bb, Bu_bb)
        Ub = Vb_b @ np.diag(D) @ Va_b.conj().T
        resmax = max(resmax, res)
        canonmax = max(canonmax,
                       np.linalg.norm(Ub @ Ct_b @ Ub.conj().T - Cu_b))
        Ublocks[kt] = (Qt, Qu, Ub)
        comp_report.append((kt, Qt.shape[1], ncomp))
        block_info.append(dict(kt=kt, ku=ku, Qt=Qt, Qu=Qu, Va_b=Va_b, Vb_b=Vb_b,
                               At_b=At_b, Au_b=Au_b, Bt_b=Bt_b, Bu_b=Bu_b,
                               Ct_b=Ct_b, Cu_b=Cu_b,
                               Bt_bb=Bt_bb, Bu_bb=Bu_bb, Ub=Ub, D=D, ncomp=ncomp,
                               comp_id=comp_id, selfconj=(kt == ku)))
    U = sum(Qu @ Ub @ Qt.conj().T for (Qt, Qu, Ub) in Ublocks.values())
    print(f"  block pairing k_tw -> -k_untw; in-block phase-alignment "
          f"residual = {resmax:.2e}")
    n_multi = sum(1 for (_, _, nc) in comp_report if nc > 1)
    print(f"  [DIAGNOSTIC] connected components of the H(0.8)-adjacency graph "
          f"per momentum block (kt, dim, n_components):")
    print("    " + ", ".join(f"({kt},{d},{nc})" for kt, d, nc in comp_report))
    if n_multi:
        print(f"  [DIAGNOSTIC] {n_multi} block(s) have >1 connected component: "
              f"H(0.8) does NOT connect all H(1.25)-eigenstates within that "
              f"momentum block, so U carries an UNRESOLVED relative phase "
              f"between those components (invisible to any H-only gate, since "
              f"H is block-diagonal in momentum and has no cross-component "
              f"matrix elements to test). An observable whose matrix elements")
        print(f"  [DIAGNOSTIC] connect across those unresolved components will "
              f"fail the phased test below even though it is isospectral / "
              f"passes the independent per-block moduli test.")
    else:
        print(f"  [DIAGNOSTIC] every momentum block is a single H(0.8)-connected "
              f"component: U's phase is fully pinned (up to one overall phase "
              f"per block) by this Hamiltonian pair.")
    gate("per-block phase alignment (H(0.8)) consistent", float(resmax))
    gate("CANONICITY: blockwise U intertwines H(0.0) (unused in construction)",
         float(canonmax))
    gate("U unitary", np.linalg.norm(U @ U.conj().T - np.eye(U.shape[0])))
    gate("U intertwines H(1.25)", np.linalg.norm(U @ A_t @ U.conj().T - A_u))
    gate("U intertwines H(0.8)", np.linalg.norm(U @ B_t @ U.conj().T - B_u))
    gate("U intertwines H(0.0) (full-sector check)",
         np.linalg.norm(U @ C_t @ U.conj().T - C_u))

    return dict(ch_u=ch_u, ch_t=ch_t, Du=Du, Dt=Dt, T=T,
                Vp=Vp, Vm=Vm, Q1=Q1, Q2=Q2, Q3=Q3, Hu=Hu, Ht=Ht, U=U,
                block_info=block_info)


def build_seven_generators(state):
    """The complete Tube(Fib) = C^3 (+) Mat_2 representation on
    H_untw (+) H_tw: 4 central idempotents + the 4 Mat_2 units E11, E22,
    E12, E21 (E12 built from the SAME U).  [Reproduces the relevant part
    of the original construction, step 3.]"""
    ch_t = state['ch_t']
    Vp, Vm = state['Vp'], state['Vm']
    Q1, Q2, Q3 = state['Q1'], state['Q2'], state['Q3']
    U = state['U']
    Du, Dt = state['Du'], state['Dt']
    Dtot = Du + Dt

    def emb_u(X):
        Z = np.zeros((Dtot, Dtot), dtype=complex)
        Z[:Du, :Du] = X
        return Z

    def emb_t(X):
        Z = np.zeros((Dtot, Dtot), dtype=complex)
        Z[Du:, Du:] = X
        return Z

    e_11b = emb_u(Vp @ Vp.conj().T)
    E11 = emb_u(Vm @ Vm.conj().T)
    e_t1b = emb_t(Q2 @ Q2.conj().T)
    e_1tb = emb_t(Q3 @ Q3.conj().T)
    E22 = emb_t(Q1 @ Q1.conj().T)
    e_ttb = E11 + E22
    E12 = np.zeros((Dtot, Dtot), dtype=complex)
    E12[:Du, Du:] = Vm @ U @ Q1.conj().T
    E21 = E12.conj().T

    gens = dict(e_11b=e_11b, e_t1b=e_t1b, e_1tb=e_1tb, e_ttb=e_ttb,
                E11=E11, E22=E22, E12=E12, E21=E21)
    return gens, emb_u, emb_t


def observable_residuals(state, L, U=None, tag="H-only U", verbose=True):
    """The new result: for each physical neutral observable, compare
    Om = Vm^dagger O_untw Vm and O1 = Q1^dagger O_tw Q1 both as basis-free
    Hermitian operators (sorted |eigenvalues|, reproducing the spirit of
    eth_mat2_identity's moduli test) AND as the SAME canonical-U-aligned
    operator U @ O1 @ U^dagger vs Om -- elementwise moduli (weaker, phase-
    blind) and the full phased Frobenius residual (the genuine new test).
    U defaults to state['U'] (the H-only intertwiner); pass an explicit U
    (e.g. the K-completed one) to re-test with a different intertwiner."""
    ch_u, ch_t, T = state['ch_u'], state['ch_t'], state['T']
    Vm, Q1 = state['Vm'], state['Q1']
    if U is None:
        U = state['U']
    obs_u = untwisted_observables(ch_u)
    # the original construction's T is dense (twisted_tube_complete.build_T_tau);
    # eth_lib.twisted_observables expects a sparse operator (.getH(),
    # .tocsr()).  Cast only -- same operator, exactly as build_sparse's
    # sparse T in twisted_sparse_stats.py / eth_twisted.py.
    T_sp = sp.csr_matrix(T)
    obs_t = twisted_observables(ch_t, T_sp, L)

    print(f"\n  --- observables at L = {L}, tag='{tag}': Om = Vm^dag O_untw Vm, "
          f"O1 = Q1^dag O_tw Q1 ---")
    rows = []
    for name in OBS_NAMES:
        Ou = obs_u[name].toarray()
        Ot = obs_t[name].toarray()
        Om = Vm.conj().T @ Ou @ Vm
        O1 = Q1.conj().T @ Ot @ Q1

        herm_u = float(np.linalg.norm(Om - Om.conj().T))
        herm_t = float(np.linalg.norm(O1 - O1.conj().T))

        eig_m = np.sort(np.abs(np.linalg.eigvalsh(0.5 * (Om + Om.conj().T))))
        eig_1 = np.sort(np.abs(np.linalg.eigvalsh(0.5 * (O1 + O1.conj().T))))
        eig_resid = float(np.max(np.abs(eig_m - eig_1)))

        O1_aligned = U @ O1 @ U.conj().T
        elemwise_mod_resid = float(np.max(np.abs(np.abs(O1_aligned) - np.abs(Om))))
        moduli_residual = max(eig_resid, elemwise_mod_resid)

        normOm = np.linalg.norm(Om)
        phased_resid = float(np.linalg.norm(O1_aligned - Om) / normOm)
        # parity-odd check: does the SIGN-FLIPPED identity hold instead?
        # (equivalent to U O1 U^dag = conj(Om) = Om^T for Hermitian Om)
        signflip_resid = float(np.linalg.norm(O1_aligned + Om) / normOm)

        if verbose:
            print(f"    {name:4s}: Hermiticity(Om)={herm_u:.1e}  "
                  f"Hermiticity(O1)={herm_t:.1e}")
            print(f"          sorted|eig| residual        = {eig_resid:.3e}")
            print(f"          elementwise |U O1 U^dag| vs |Om| residual = "
                  f"{elemwise_mod_resid:.3e}   [MODULI, reproduces eth_mat2_identity]")
            print(f"          ||U O1 U^dag - Om||_F / ||Om||_F           = "
                  f"{phased_resid:.3e}   [PHASED, tag='{tag}']"
                  + ("   <-- FAILS phased test (>> 1e-9)"
                     if phased_resid > GATE_TOL else "   PASS"))
            print(f"          ||U O1 U^dag + Om||_F / ||Om||_F           = "
                  f"{signflip_resid:.3e}   [SIGN-FLIPPED check: "
                  f"U O1 U^dag =? -Om]")
        else:
            status = "PASS" if phased_resid < GATE_TOL else "FAIL"
            print(f"    {name:4s} [{tag}]: moduli={moduli_residual:.3e}  "
                  f"phased={phased_resid:.3e}  signflip={signflip_resid:.3e}  "
                  f"[{status}]")

        rows.append(dict(L=L, obs=name, tag=tag, moduli=moduli_residual,
                         phased=phased_resid, eig_resid=eig_resid,
                         elemwise_resid=elemwise_mod_resid,
                         signflip=signflip_resid))
    return rows


def run_K_completion(state, L, tol_offdiag=1e-8):
    """Complete U so it also intertwines the lattice reflection, following
    the antiunitary structure derived and verified in the module docstring
    ('EXTENSION (K-completion)'): A = K @ (complex conjugation), transport
    law U (.) U^T (not U^dagger), subspace restriction V^dagger (.) V.conj()
    (not V^dagger (.) V).

    Per block: Kt_bb = Va_b^dag (Qt^dag Kt_r Qt.conj()) Va_b.conj() and
    Ku_bb likewise are found (and gated) to be numerically DIAGONAL in the
    shared H(1.25) eigenbasis (H(1.25) is non-degenerate in every block at
    these L) -- i.e. A maps each H(1.25) eigenstate to itself up to a
    phase.  The per-index ratio sqrt(Ku_bb[m]/Kt_bb[m]) / D_orig[m] is then
    -- after fixing the sign branch for consistency within each H(0.8)
    connected component (comp_id) -- constant on each component: this
    constant is the NEW information from K (the relative phase between
    components that H(0.8) alone left free); components with ncomp = 1
    only get a harmless overall-block phase (irrelevant to eps/c2/j, which
    are momentum-block-diagonal).  Returns the K-completed U plus the
    before/after global antiunitary K-residuals."""
    ch_u, ch_t = state['ch_u'], state['ch_t']
    Hu, Ht = state['Hu'], state['Ht']
    Vm, Q1, U_H = state['Vm'], state['Q1'], state['U']
    block_info = state['block_info']

    print(f"\n  === K-completion (antiunitary lattice reflection) at L = {L} ===")
    K_untw = build_K_untw(ch_u)
    K_tw, D_star, D_res, D_scan = build_K_tw_calibrated(ch_t, Ht[1.25], L)
    print(f"  twisted reflection center calibrated (ANTIUNITARY criterion "
          f"K H* K^dag = H): D = {D_star} (residual {D_res:.2e})")
    print(f"  full scan (D:res) = " + ", ".join(f"{d}:{r:.1e}" for d, r in D_scan))

    # ---------------------------------------------------- sanity gates
    gate("K_untw^2 = I", float(np.linalg.norm(
        K_untw @ K_untw - np.eye(K_untw.shape[0]))))
    gate("K_tw^2 = I", float(np.linalg.norm(
        K_tw @ K_tw - np.eye(K_tw.shape[0]))))
    for lam in (0.0, 0.8, 1.25):
        # antiunitary criterion on BOTH sides (for untwisted Hu, real, this
        # reduces to plain unitary commutation since Hu* = Hu trivially)
        gate(f"K_untw H_untw(lam={lam})* K_untw^dag = H_untw (antiunitary)",
             float(np.linalg.norm(K_untw @ Hu[lam].conj() @ K_untw.conj().T
                                  - Hu[lam])))
        gate(f"K_tw H_tw(lam={lam})* K_tw^dag = H_tw (antiunitary)",
             float(np.linalg.norm(K_tw @ Ht[lam].conj() @ K_tw.conj().T
                                  - Ht[lam])))

    # restrict A = K @ C to the Vm / Q1 subspaces: CONJUGATE basis on the
    # output side (V^dag K V.conj()), the correct antiunitary restriction.
    Ku_r = Vm.conj().T @ K_untw @ Vm.conj()
    Kt_r = Q1.conj().T @ K_tw @ Q1.conj()
    gate("K_untw|_Vm unitary (Vm is A-invariant)",
         float(np.linalg.norm(Ku_r @ Ku_r.conj().T - np.eye(Ku_r.shape[0]))))
    gate("K_tw|_Q1 unitary (Q1 is A-invariant)",
         float(np.linalg.norm(Kt_r @ Kt_r.conj().T - np.eye(Kt_r.shape[0]))))
    gate("K_untw|_Vm antiunitary involution (K K* = I)",
         float(np.linalg.norm(Ku_r @ Ku_r.conj() - np.eye(Ku_r.shape[0]))))
    gate("K_tw|_Q1 antiunitary involution (K K* = I)",
         float(np.linalg.norm(Kt_r @ Kt_r.conj() - np.eye(Kt_r.shape[0]))))

    global_before = float(np.linalg.norm(U_H @ Kt_r @ U_H.T - Ku_r))
    print(f"  ||U_Honly K_tw U_Honly^T - K_untw||_F (GLOBAL, before K-fix, "
          f"antiunitary transport U (.) U^T) = {global_before:.3e}")
    print(f"  [NOTE] this is O(1) at EVERY block, not just flagged ones: "
          f"phase_align's arbitrary per-block phase seed is invisible to H")
    print(f"  [NOTE] (which only constrains RELATIVE phases) but not to the "
          f"antiunitary K-transport law (sensitive to the SQUARE of that "
          f"phase) -- this uniform effect is harmless for eps/c2/j, which "
          f"are momentum-block-diagonal and never see a block's overall "
          f"phase; see per-block fix below.")

    # ------------------------------------------------ per-block K-fix
    print(f"  per-block fix (only changes RELATIVE phase between "
          f"H(0.8)-components; ncomp=1 blocks get a harmless uniform "
          f"per-block phase only):")
    Ublocks_K = {}
    offdiag_flags = []
    for b in block_info:
        kt, ku = b['kt'], b['ku']
        Qt, Qu = b['Qt'], b['Qu']
        Va_b, Vb_b = b['Va_b'], b['Vb_b']
        Ub_H, D_orig, ncomp, comp_id = b['Ub'], b['D'], b['ncomp'], b['comp_id']
        n = Qt.shape[1]

        Kt_b = Qt.conj().T @ Kt_r @ Qt.conj()
        Ku_b = Qu.conj().T @ Ku_r @ Qu.conj()
        Kt_bb = Va_b.conj().T @ Kt_b @ Va_b.conj()
        Ku_bb = Vb_b.conj().T @ Ku_b @ Vb_b.conj()

        offdiag = max(float(np.max(np.abs(Kt_bb - np.diag(np.diag(Kt_bb))))),
                      float(np.max(np.abs(Ku_bb - np.diag(np.diag(Ku_bb))))))
        offdiag_flags.append((kt, offdiag))
        alpha, beta = np.diag(Kt_bb), np.diag(Ku_bb)

        if offdiag > tol_offdiag * max(1.0, np.abs(alpha).max()):
            # H(1.25) has a genuine degeneracy this block's K does not
            # respect diagonally -- the simple per-index recipe does not
            # apply; leave this block's Ub unchanged and flag it loudly.
            print(f"    kt={kt:2d}: [WARNING] K not index-diagonal in the "
                  f"H(1.25) eigenbasis (off-diag {offdiag:.2e}) -- SKIPPING "
                  f"K-fix for this block, Ub unchanged")
            Ublocks_K[kt] = (Qt, Qu, Ub_H)
            continue

        raw_ratio = np.sqrt(beta / alpha) / D_orig
        ref = np.zeros(ncomp, dtype=complex)
        for c in range(ncomp):
            idxs = np.where(comp_id == c)[0]
            r0 = raw_ratio[idxs[0]]
            signs = np.array([1.0 if abs(raw_ratio[i] - r0) < abs(-raw_ratio[i] - r0)
                              else -1.0 for i in idxs])
            rc = np.mean(signs * raw_ratio[idxs])
            ref[c] = rc / abs(rc)
        Dnew = D_orig * ref[comp_id]
        Ub_K = Vb_b @ np.diag(Dnew) @ Va_b.conj().T

        res_before = float(np.linalg.norm(Ub_H @ Kt_b @ Ub_H.T - Ku_b))
        res_after = float(np.linalg.norm(Ub_K @ Kt_b @ Ub_K.T - Ku_b))
        tagline = "SELF-CONJ" if b['selfconj'] else "         "
        extra = ""
        if ncomp > 1:
            phases = np.round(np.angle(ref) / np.pi, 4)
            extra = f", per-component phases/pi = {phases.tolist()}"
        print(f"    kt={kt:2d} ({tagline}, dim {n:2d}, ncomp_H(0.8)={ncomp}): "
              f"[K]_before={res_before:.3e}  [K]_after={res_after:.3e}{extra}")
        Ublocks_K[kt] = (Qt, Qu, Ub_K)

    U_K = sum(Qu @ Ub @ Qt.conj().T for (Qt, Qu, Ub) in Ublocks_K.values())
    gate("U_K unitary", float(np.linalg.norm(
        U_K @ U_K.conj().T - np.eye(U_K.shape[0]))))
    for lam in (0.0, 0.8, 1.25):
        Au = Vm.conj().T @ Hu[lam] @ Vm
        At = Q1.conj().T @ Ht[lam] @ Q1
        gate(f"U_K STILL intertwines H(lam={lam}) after K-completion",
             float(np.linalg.norm(U_K @ At @ U_K.conj().T - Au)))
    global_after = float(np.linalg.norm(U_K @ Kt_r @ U_K.T - Ku_r))
    print(f"  ||U_K K_tw U_K^T - K_untw||_F (GLOBAL, AFTER K-completion) "
          f"= {global_after:.3e}")

    return U_K, global_before, global_after


def main():
    lams = (0.0, 0.8, 1.25)
    all_obs_rows = []
    all_gen_rows = []
    K_global = {}          # L -> (before, after)
    K_FAILS = []            # separate tally: K-completion doesn't affect the
                            # original H-only verdict/FAILS list above

    for L in (8, 10):
        state = build_doublet(L, lams=lams)
        gens, emb_u, emb_t = build_seven_generators(state)

        print(f"\n  --- sigma-generator (Tube(Fib) = C^3 (+) Mat_2) "
              f"commutation with H_tot(lambda), L = {L} ---")
        for lam in lams:
            H_tot = emb_u(state['Hu'][lam]) + emb_t(state['Ht'][lam])
            resid = max(np.linalg.norm(X @ H_tot - H_tot @ X)
                        for X in gens.values())
            ok = resid < GATE_TOL
            print(f"    lam={lam}: max_X ||[X, H_tot]|| over all seven "
                  f"generators = {resid:.3e}  [{'PASS' if ok else 'FAIL'}]")
            if not ok:
                FAILS.append(f"L={L} lam={lam} generator commutator {resid:.2e}")
            all_gen_rows.append((L, lam, resid))

        rows_H = observable_residuals(state, L, U=state['U'], tag="H-only U")
        for r in rows_H:
            if r['phased'] > GATE_TOL:
                FAILS.append(f"L={L} obs={r['obs']} PHASED residual "
                             f"{r['phased']:.2e} >> 1e-9 (H-only U)")

        # ---------------------------------------------- K-completion (new)
        U_K, before, after = run_K_completion(state, L)
        K_global[L] = (before, after)
        rows_K = observable_residuals(state, L, U=U_K, tag="K-completed U",
                                      verbose=False)
        for r in rows_K:
            if r['phased'] > GATE_TOL:
                K_FAILS.append(f"L={L} obs={r['obs']} PHASED residual "
                               f"{r['phased']:.2e} >> 1e-9 (K-completed U)")

        for rh, rk in zip(rows_H, rows_K):
            all_obs_rows.append(dict(L=L, obs=rh['obs'],
                                     moduli_H=rh['moduli'], phased_H=rh['phased'],
                                     moduli_K=rk['moduli'], phased_K=rk['phased'],
                                     signflip_K=rk['signflip']))

    # ------------------------------------------------------------- summary
    print("\n" + "=" * 96)
    print("SUMMARY 1: phased matrix-element identity, H-only U  vs  K-completed U")
    print("           U @ O1 @ U^dagger  ==?  Om")
    print("=" * 96)
    print(f"{'L':>3}  {'observable':>10}  {'phased (H-only U)':>18}  "
          f"{'phased (K-completed U)':>24}  {'signflip (K-compl.)':>20}  {'status':>8}")
    for r in all_obs_rows:
        status = "PASS" if r['phased_K'] < GATE_TOL else "FAIL"
        print(f"{r['L']:>3}  {r['obs']:>10}  {r['phased_H']:18.3e}  "
              f"{r['phased_K']:24.3e}  {r['signflip_K']:20.3e}  {status:>8}")

    print("\n" + "=" * 96)
    print("SUMMARY 1b: global ||U K_tw U^dagger - K_untw||_F, before vs after K-completion")
    print("=" * 96)
    print(f"{'L':>3}  {'before (H-only U)':>20}  {'after (K-completed U)':>24}")
    for L in (8, 10):
        before, after = K_global[L]
        print(f"{L:>3}  {before:20.3e}  {after:24.3e}")

    print("\n" + "=" * 96)
    print("SUMMARY 2: sigma-generator (7 tube generators) commutation with H_tot(lambda)")
    print("           (uses the H-only U throughout, as in noncentral_tube.py)")
    print("=" * 96)
    print(f"{'L':>3}  {'lambda':>8}  {'max_X ||[X,H_tot]||':>22}  {'status':>8}")
    for L, lam, resid in all_gen_rows:
        status = "PASS" if resid < GATE_TOL else "FAIL"
        print(f"{L:>3}  {lam:8.2f}  {resid:22.3e}  {status:>8}")

    # -------------------------------------------------------------- verdict
    print("\n" + "=" * 96)
    print("VERDICT")
    print("=" * 96)
    if not FAILS:
        print("H-only U: ALL PASS already (unexpected given the earlier run -- "
              "see numbers above).")
    else:
        print(f"H-only U: {len([f for f in FAILS if 'K-completed' not in f])} "
              f"phased-identity / generator failures (as found before K-completion):")
        for f in FAILS:
            print(f"  - {f}")
    print()
    if not K_FAILS:
        print("K-completed U: ALL THREE observables {eps, c2, j} now satisfy "
              "U @ O_tw @ U^dagger == O_untw at ~1e-9 or better, at BOTH L = 8, 10.")
        print("==> The earlier failure of j (and of c2 at L=10) was PURELY A "
              "REFLECTION GAUGE FREEDOM: the family {H(0), H(0.8), H(1.25)} pins")
        print("    U up to an unresolved relative phase at the self-conjugate "
              "momentum blocks (kt = 0, L/2), where H(0.8) alone cannot connect")
        print("    all H(1.25)-eigenstates; adding K (which commutes with the "
              "whole H-family but is not itself in that family) supplies the")
        print("    missing constraint and completes the intertwiner.  Once U "
              "intertwines {H, T, K}, the phased matrix-element identity")
        print("    U @ O1 @ U^dagger == Om holds at machine precision for EVERY "
              "neutral observable -- not just the parity-even ones.")
    else:
        print(f"K-completed U: {len(K_FAILS)} phased-identity failure(s) REMAIN "
              f"after K-completion:")
        for f in K_FAILS:
            print(f"  - {f}")
        print("==> These residuals are a GENUINE PARITY ASYMMETRY, not a gauge "
              "artifact: completing U with {H, T, K} was not sufficient, so the")
        print("    doublet identity for the affected observable(s) needs "
              "additional structure beyond reflection to hold exactly.")
        for r in all_obs_rows:
            if r['phased_K'] > GATE_TOL:
                print(f"    L={r['L']} obs={r['obs']}: phased residual = "
                      f"{r['phased_K']:.3e};  SIGN-FLIPPED residual "
                      f"||U O1 U^dag + Om||/||Om|| = {r['signflip_K']:.3e}"
                      + ("  <-- consistent with U O1 U^dag = -Om (parity-odd "
                         "sign, not decorrelation)" if r['signflip_K'] < 1e-6
                         else ""))
        print("    (eps, c2 are PARITY-EVEN local densities; j = (i/L) sum_i "
              "[P_i, P_{i+1}] is the unique PARITY-ODD observable of the three")
        print("    -- a clean overall sign flip under the doublet map, where "
              "it occurs exactly, is the hallmark of a genuine parity/chirality")
        print("    grading the plain unitary intertwiner U cannot capture, "
              "not evidence of leftover gauge freedom.")
    print("=" * 96)


if __name__ == "__main__":
    main()
