"""Validation tests for s3clean_disorder.py.  python s3clean_disorder_tests.py [test numbers...]

 1 covariance identity, momentum transfer k' = k - q_b (no leakage to other momenta), U(g) transformation, theta_b, T_x^L = U(x)
 2 selection rules: forbidden channels vanish, expected channels are nonzero (L = 6, 7)
 3 completeness at L = 6 (all source blocks x all target blocks vs ||P_b D(q_b)||_F^2, two independent constructions)
 4 dense unresolved diagonalization (L = 6) vs block channel statistics (binned sum |M|^2, full spectra)
 5 sources/targets bookkeeping: derived (-k) blocks, conjugation relation e2 -> cxi  vs  e2b -> cxi2
"""
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3clean as lib  # noqa: E402
import s3clean_disorder as D  # noqa: E402
from s3clean import ELEMS, XI, EDGES, NBIN, build_block  # noqa: E402

RESULTS = {}
CEN = {'T': ['e', 'T'], 'C': ['e', 'C', 'C2']}


def report(name, ok, msg=''):
    RESULTS[name] = bool(ok)
    print('%s  %s  %s' % ('PASS' if ok else 'FAIL', name, msg), flush=True)


def mx(M):
    M = sp.csr_matrix(M)
    return float(abs(M.data).max()) if M.nnz else 0.0


def lib_blocks(st, ctxname, sector):
    ctx = st.ctx[ctxname]
    return {n: build_block(ctx, sector, n)[0] for n in range(st.L)}


def fro_norm(M):
    M = sp.csr_matrix(M)
    return float(np.sqrt((abs(M.data) ** 2).sum())) if M.nnz else 0.0


def full_table(st):
    """norm of B_b(n'')^dag D(q_b) B_a(m) for all op, b, a, m, n'' (library bases, no parity split)."""
    L = st.L
    src = {a: lib_blocks(st, 'e', a) for a in D.ESRC}
    tab = {}
    for op, (tw, o) in D.OPS.items():
        for b in D.TARGETS[tw]:
            tb = lib_blocks(st, tw, b)
            Dm = st.D(op, D.q_of(b, L))
            for a in D.ESRC:
                for m in range(L):
                    OB = (Dm @ src[a][m]).tocsc()
                    for n in range(L):
                        tab[(op, b, a, m, n)] = fro_norm(tb[n].conj().T @ OB)
    return tab


def pred_n(sector, m, L):
    """Target block index n at k' = k - q_b for source momentum k = 2 pi m / L."""
    kp = (2 * np.pi * m / L - D.q_of(sector, L)) % (2 * np.pi)
    for n in range(L):
        if abs(((lib.momentum(sector, n, L) - kp + np.pi) % (2 * np.pi)) - np.pi) < 1e-9:
            return n
    raise RuntimeError('no target block at k-q')


TABS = {}


def table(L):
    if L not in TABS:
        st = D.Setup(L)
        TABS[L] = (st, full_table(st))
    return TABS[L]


# ------------------------------------------------------------------------------------------------
def test1():
    out = []
    worst_cov, worst_proj, worst_theta, worst_U, leak = 0.0, 0.0, 0.0, 0.0, 0.0
    neg = np.inf
    for L in (5, 6, 7):
        st = D.Setup(L)
        S = st.S
        for tw in 'TC':
            ctx = st.ctx[tw]
            Ux = st.Umat(tw)
            assert np.array_equal(ctx.tpow(L), S.perm(ELEMS[tw]))            # T_x^L = U(x)
            Tx = ctx.pmat(ctx.tm)
            Te = st.ctx['e'].pmat(st.ctx['e'].tm)
            Tei = Te.conj().T
            for b in D.TARGETS[tw]:
                B = build_block(ctx, b, 1)[0]
                r = (B.conj().T @ (Ux @ B)).toarray()
                th = np.trace(r) / r.shape[0]
                worst_theta = max(worst_theta, abs(r - th * np.eye(len(r))).max(), abs(th - D.THETA[b]))
                if L == 6:
                    out.append('%s theta=%s q*L=%+.4f' % (b, np.round(th, 6), -D.THETA_ARG[b]))
            for op, (tw2, o) in D.OPS.items():
                if tw2 != tw:
                    continue
                o0 = D.site0_operator(st, o)
                for b in D.TARGETS[tw]:
                    q = D.q_of(b, L)
                    Dm = st.D(op, q)
                    # exact covariance identity  T_x D T_e^-1 = e^{-iq} [D + (e^{iqL}U(x) - 1) o_0 / L]
                    lhs = Tx @ Dm @ Tei
                    rhs = np.exp(-1j * q) * (Dm + (np.exp(1j * q * L) * Ux - sp.identity(S.N)) @ o0 / L)
                    worst_cov = max(worst_cov, mx(lhs - rhs))
                    # projected: P_b (T_x D T_e^-1 - e^{-iq} D) = 0
                    Pb = D.sector_projector(st, b)
                    worst_proj = max(worst_proj, mx(Pb @ (lhs - np.exp(-1j * q) * Dm)))
                    # negative control: a q violating e^{iqL} theta_b = 1 (shifted by pi/L) must break projected covariance
                    qw = q + np.pi / L
                    Dw = st.D(op, qw)
                    neg = min(neg, mx(Pb @ (Tx @ Dw @ Tei - np.exp(-1j * qw) * Dw)))
                    # U(g) transformation for g in the centralizer of x
                    for g in CEN[tw]:
                        Ug = st.Umat(g)
                        if o == 'one':
                            f = 1.0
                        elif o == 'A':
                            f = SIGNX[g]
                        else:
                            f = XI ** {'e': 0, 'C': 1, 'C2': 2}[g]
                        worst_U = max(worst_U, mx(Ug @ Dm @ Ug.conj().T - f * Dm))
        # momentum transfer from the library-basis table
        st, tab = table(L)
        for (op, b, a, m, n), v in tab.items():
            if n == pred_n(b, m, L):
                continue
            leak = max(leak, v)
    report('1a theta_b numerical (U(x) on tp tm c1 cxi cxi2), T_x^L = U(x) (L=5,6,7)', worst_theta < 1e-12,
           'dev %.1e ; %s' % (worst_theta, '; '.join(out)))
    report('1b exact covariance identity and projected covariance P_b T_x D(q_b) T_e^-1 = e^{-iq_b} P_b D (L=5,6,7)',
           worst_cov < 1e-13 and worst_proj < 1e-13, 'identity dev %.1e, projected dev %.1e' % (worst_cov, worst_proj))
    report('1e negative control: wrong q (e^{iqL} theta_b != 1) breaks projected covariance (L=5,6,7)', neg > 1e-3, 'min violation %.2e' % neg)
    nz = max(v for (op, b, a, m, n), v in table(6)[1].items() if n == pred_n(b, m, 6))
    report('1c momentum transfer: (a,k) -> (b, k-q_b) only, leakage to all other momenta (L=5,6,7)', leak < 1e-13,
           'max leakage norm %.1e (largest allowed block norm %.2f; rule k\'=k-q_b, i.e. tm: n\'=n, cxi: n\'=n, cxi2: n\'=n-1)' % (leak, nz))
    report('1d U(g) D[o] U(g)^dag = D[g o g^-1], g in centralizer of x (I_T,I_C even; I_T A odd; I_C Z^dag -> xi^m) (L=5,6,7)',
           worst_U < 1e-13, 'dev %.1e' % worst_U)


SIGNX = {'e': 1, 'T': -1, 'C': 1, 'C2': 1}


def test2():
    zero_max, nz_min, mismatch = 0.0, np.inf, []
    for L in (6, 7):
        st, tab = table(L)
        found = {}
        for (op, b, a, m, n), v in tab.items():
            if n != pred_n(b, m, L):
                continue
            key = (op, a, b)
            found.setdefault(key, []).append(v)
        for op in D.OPS:
            for b in D.TARGETS[D.OPS[op][0]]:
                for a in D.ESRC:
                    vals = found[(op, a, b)]
                    if (a, b) in D.EXPECTED[op]:
                        nz_min = min(nz_min, min(vals))
                    else:
                        zero_max = max(zero_max, max(vals))
        nzset = {op: sorted('%s>%s' % (a, b) for (o2, a, b), v in found.items() if o2 == op and max(v) > 1e-9) for op in D.OPS}
        for op in D.OPS:
            if set(nzset[op]) != set('%s>%s' % ab for ab in D.EXPECTED[op]):
                mismatch.append((L, op, nzset[op]))
        if L == 7:
            msg = '; '.join('%s: %s' % (D.OPNAME[op], ','.join(nzset[op])) for op in D.OPS)
    report('2 selection rules: forbidden channels vanish, expected channels nonzero for every momentum (L=6,7)',
           zero_max < 1e-13 and nz_min > 1e-3 and not mismatch,
           'forbidden max %.1e, expected min block norm %.2e, mismatches %s | %s' % (zero_max, nz_min, mismatch, msg))


def full_run(L, frac):
    st = D.Setup(L)
    srcs = D.Sources(st, frac)
    parts = [D.process_target(st, srcs, s, n, frac) for (s, n) in D.target_tasks(L)]
    return st, srcs, parts


RUN6 = {}


def run6():
    if not RUN6:
        RUN6['st'], RUN6['srcs'], RUN6['parts'] = full_run(6, 0.0)
    return RUN6['st'], RUN6['srcs'], RUN6['parts']


def test3():
    L = 6
    st = D.Setup(L)
    S = st.S
    # (i) independent construction: library bases for sources (direct, incl. e2b) and targets (library parity split), ALL momenta
    src = {a: lib_blocks(st, 'e', a) for a in D.ESRC}
    dims_e = sum(B.shape[1] for a in D.ESRC for B in src[a].values())
    worst_i, msgs = 0.0, []
    dims_ok = dims_e == S.N
    for op, (tw, o) in D.OPS.items():
        ctx = st.ctx[tw]
        for b in D.TARGETS[tw]:
            ctxb = st.ctx[tw]
            tb = []
            for n in range(L):
                B, k, err = build_block(ctxb, b, n)
                Hb = lib._clean(B.conj().T @ ctxb.H @ B)
                tb += [lib.to_real_if_possible(x['B']).tocsc() for x in lib.parity_split(ctxb, B, Hb) if x['B'].shape[1]]
            dims_ok &= sum(B.shape[1] for B in tb) == sum(B.shape[1] for B in lib_blocks(st, tw, b).values())
            Dm = st.D(op, D.q_of(b, L))
            tot = 0.0
            for a in D.ESRC:
                for m in range(L):
                    OB = (Dm @ src[a][m]).tocsc()
                    for B in tb:
                        tot += fro_norm(B.conj().T @ OB) ** 2
            ref = fro_norm(D.sector_projector(st, b) @ Dm) ** 2
            worst_i = max(worst_i, abs(tot - ref) / ref)
            msgs.append('%s>%s %.5f' % (op, b, ref))
    # target dims over sectors add up to N
    for tw in 'TC':
        dims_ok &= sum(B.shape[1] for b in D.TARGETS[tw] for B in lib_blocks(st, tw, b).values()) == S.N
    report('3a completeness (library bases, all momenta, parity split): sum_blocks ||B_b^dag D(q_b) B_a||^2 = ||P_b D(q_b)||_F^2 (L=6)',
           worst_i < 1e-12 and dims_ok, 'dims ok %s, rel err %.1e | %s' % (dims_ok, worst_i, ' '.join(msgs)))
    # (ii) production path (derived -k blocks, momentum rule): merged completeness
    st2, srcs, parts = run6()
    Sm, _ = D.summarize(L, parts, st2)
    worst_ii = max(v['rel_err'] for v in Sm['completeness'].values())
    report('3b completeness through the production path (Sources/derived conjugate blocks, k\'=k-q_b only) (L=6)',
           worst_ii < 1e-12, 'rel err %.1e over %d (op,b)' % (worst_ii, len(Sm['completeness'])))
    # selection rules in the production path
    report('3c production path: forbidden max entry, nonzero channel list',
           Sm['max_entry_forbidden'] < 1e-13 and all(set(Sm['nonzero_channels'][op]) == set('%s>%s' % ab for ab in D.EXPECTED[op]) for op in D.OPS),
           'forbidden max %.1e; source checks %s' % (Sm['max_entry_forbidden'], {k: float('%.1e' % v) for k, v in srcs.checks.items()}))


def test4():
    msgs, ok = [], True
    for L in (6, 7):
        st, srcs, parts = run6() if L == 6 else full_run(7, 0.0)          # frac = 0: full spectra
        pooled = D.pool(parts)
        He, Hx = st.ctx['e'].H.toarray(), {tw: st.ctx[tw].H.toarray() for tw in 'TC'}
        Ee, Ve = np.linalg.eigh(He)
        EV = {tw: np.linalg.eigh(Hx[tw]) for tw in 'TC'}
        worst, worst_tot, n = 0.0, 0.0, 0
        for op, (tw, o) in D.OPS.items():
            Ex, Vx = EV[tw]
            for b in D.TARGETS[tw]:
                Dm = st.D(op, D.q_of(b, L))
                Pb = D.sector_projector(st, b)
                for a in D.ESRC:
                    Pa = D.sector_projector(st, a)
                    M = (Pb @ Dm @ Pa).toarray()
                    Om = Vx.conj().T @ M @ Ve
                    om = np.abs(Ex[:, None] - Ee[None, :])
                    ib = np.digitize(om, EDGES) - 1
                    okb = (ib >= 0) & (ib < NBIN)
                    s2 = np.bincount(ib[okb], weights=np.abs(Om[okb]) ** 2, minlength=NBIN)
                    name = '%s|%s>%s/' % (op, a, b)
                    blk = pooled[name + 's2'] if name + 's2' in pooled else np.zeros(NBIN)
                    fro_blk = pooled[name + 'pairs'][:, 2].sum() if name + 's2' in pooled else 0.0
                    tot = (abs(Om) ** 2).sum()
                    worst = max(worst, abs(s2 - blk).max() / s2.max() if s2.max() > 1e-9 else abs(blk).max())
                    worst_tot = max(worst_tot, abs(fro_blk - tot) / tot if tot > 1e-9 else fro_blk)
                    n += 1
        ok &= worst < 1e-9 and worst_tot < 1e-9
        msgs.append('L=%d: binned sum|M|^2 dev %.1e, Frobenius dev %.1e (%d channels incl. forbidden)' % (L, worst, worst_tot, n))
    report('4 dense unresolved eigenbases (no symmetry resolution) vs block statistics, all channels, full spectra', ok, '; '.join(msgs))


def test5():
    st, srcs, parts = run6()
    pooled = D.pool(parts)
    a = pooled['IC|e2>cxi/s2']
    b = pooled['IC|e2b>cxi2/s2']
    c1 = pooled['IC|e2>cxi/cnt']
    c2 = pooled['IC|e2b>cxi2/cnt']
    dev = abs(a - b).max() / a.max()
    dev_cnt = abs(c1 - c2).max()
    ck = srcs.checks
    bad = {k: v for k, v in ck.items() if k.startswith(('T_eig', 'eig_resid', 'UC_eig', 'herm')) and v > 1e-11}
    cm = max(max(m['checks'].values()) for _, m in parts)
    report('5 conjugation relation (IC e2->cxi = conj of e2b->cxi2), derived-block checks (L=6)',
           dev < 1e-10 and dev_cnt == 0 and not bad and cm < 1e-11,
           'binned s2 dev %.1e, count dev %d, source check violations %s, target block checks max %.1e' % (dev, dev_cnt, bad, cm))


def test6():
    """Production path at L=7 (odd) and L=8 (even), central windows: completeness, selection rules, derived-block checks."""
    msg, ok = [], True
    for L in (5, 7, 8):
        st, srcs, parts = full_run(L, D.FRAC)
        Sm, _ = D.summarize(L, parts, st)
        c = max(v['rel_err'] for v in Sm['completeness'].values())
        cm = max(max(m['checks'].values()) for _, m in parts)
        bad = {k: v for k, v in srcs.checks.items() if k.startswith(('T_eig', 'eig_resid', 'UC_eig', 'herm')) and v > 1e-11}
        ok &= c < 1e-12 and Sm['max_entry_forbidden'] < 1e-13 and cm < 1e-11 and not bad and all(
            set(Sm['nonzero_channels'][op]) == set('%s>%s' % ab for ab in D.EXPECTED[op]) for op in D.OPS)
        msg.append('L=%d completeness %.1e, forbidden %.1e, block checks %.1e' % (L, c, Sm['max_entry_forbidden'], cm))
    report('6 production path at L=5,7,8: completeness vs ||P_b D||^2, forbidden channels, derived-block checks', ok, '; '.join(msg))


if __name__ == '__main__':
    tests = {1: test1, 2: test2, 3: test3, 4: test4, 5: test5, 6: test6}
    sel = [int(a) for a in sys.argv[1:]] or list(tests)
    for i in sel:
        t = time.time()
        tests[i]()
        print('   (%.0fs)' % (time.time() - t), flush=True)
    print('ALL PASS' if all(RESULTS.values()) else 'SOME FAILED')
