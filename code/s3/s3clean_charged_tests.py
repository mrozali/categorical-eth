"""Validation tests for s3clean_charged.py.  python s3clean_charged_tests.py [test numbers...]"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3clean as lib  # noqa: E402
import s3clean_charged as C  # noqa: E402
from s3clean import Ctx, ELEMS, XI  # noqa: E402

RESULTS = {}
# fusion table: channels (a -> b) that must be nonzero, per operator (everything else must vanish)
EXPECT = {
    'Zbar': {('e2', 'e1'), ('e2', 'esgn'), ('e1', 'e2b'), ('esgn', 'e2b'), ('e2b', 'e2')},
    'Zbardag': {('e1', 'e2'), ('esgn', 'e2'), ('e2', 'e2b'), ('e2b', 'e1'), ('e2b', 'esgn')},
    'iA': {('e1', 'esgn'), ('esgn', 'e1'), ('e2', 'e2'), ('e2b', 'e2b')},
    'Obond': {('e1', 'e1'), ('esgn', 'esgn'), ('e2', 'e2'), ('e2b', 'e2b')},
    'DT': {('e1', 'e1'), ('esgn', 'esgn'), ('e2', 'e2b'), ('e2b', 'e2')},
}
# P O P = f * O'  (P = U(T))
PCONJ = {'Zbar': ('Zbardag', 1), 'Zbardag': ('Zbar', 1), 'iA': ('iA', -1), 'Obond': ('Obond', 1), 'DT': ('DT', 1)}


def report(name, ok, msg=''):
    RESULTS[name] = bool(ok)
    print('%s  %s  %s' % ('PASS' if ok else 'FAIL', name, msg), flush=True)


def mx(M):
    M = sp.csr_matrix(M)
    return float(abs(M.data).max()) if M.nnz else 0.0


def test1():
    """Operators commute with T and R, have the stated U(C), U(T) charges, equal the orbit average."""
    worst = {}
    for L in (6, 7):
        ctx = Ctx(L, 'e')
        ops = C.operators(ctx)
        S = ctx.S
        T = ctx.pmat(ctx.tm)
        Rm = ctx.parity_unitaries()['e']
        UC = ctx.pmat(S.perm(ELEMS['C']))
        UCd = UC.conj().T
        P = ops['P']

        def upd(k, v):
            worst[k] = max(worst.get(k, 0.0), v)
        for name in ('Zbar', 'Zbardag', 'iA', 'Obond', 'DT'):
            O = ops[name]
            upd('[T,O]', mx(T @ O - O @ T))
            upd('[R,O]', mx(Rm @ O - O @ Rm))
        upd('iA hermitian', mx(ops['iA'] - ops['iA'].conj().T))
        upd('Zbardag = Zbar^dag', mx(ops['Zbardag'] - ops['Zbar'].conj().T))
        upd('Obond P-even, DT hermitian', max(mx(P @ ops['Obond'] - ops['Obond'] @ P), mx(ops['DT'] - ops['DT'].conj().T)))
        upd('U(C) Zbar U(C)^dag = xi^2 Zbar', mx(UC @ ops['Zbar'] @ UCd - XI ** 2 * ops['Zbar']))
        upd('U(C) Zbar^dag U(C)^dag = xi Zbar^dag', mx(UC @ ops['Zbardag'] @ UCd - XI * ops['Zbardag']))
        upd('U(C) iA U(C)^dag = iA', mx(UC @ ops['iA'] @ UCd - ops['iA']))
        upd('U(T) iA U(T)^dag = -iA', mx(P @ ops['iA'] @ P + ops['iA']))
        upd('U(T) Zbar U(T)^dag = Zbar^dag', mx(P @ ops['Zbar'] @ P - ops['Zbardag']))
        upd('U(T) DT U(T) = DT', mx(P @ ops['DT'] @ P - ops['DT']))
        oa = C.orbit_average_from_site0(ctx)
        upd('site sum = orbit average (Zbar, iA)', max(mx(oa['Zbar'] - ops['Zbar']), mx(oa['iA'] - ops['iA'])))
        # reflection unitaries used for parity: those commuting with H, acting on the operators with the right U(g) charge
        Ms = ctx.parity_unitaries()
        for g, M in Ms.items():
            if mx(M @ ctx.H - ctx.H @ M) < 1e-12:
                Ug = ctx.pmat(S.perm(ELEMS[g]))
                upd('M=U(g)R: M Zbar M^dag = U(g)Zbar U(g)^dag', mx(M @ ops['Zbar'] @ M.conj().T - Ug @ ops['Zbar'] @ Ug.conj().T))
    ok = max(worst.values()) < 1e-13
    report('1 operators: [T,O]=0, [R,O]=0, U(C)/U(T) charges, orbit average (L=6,7)', ok,
           'max err %.1e (%s)' % (max(worst.values()), max(worst, key=worst.get)))


def dense_channel(O, secs, a, b):
    M = (secs[b]['B'].conj().T @ O @ secs[a]['B']).toarray()
    return secs[b]['V'].conj().T @ M @ secs[a]['V']


def test2():
    """Selection rules, Wigner-Eckart relations, dressed factorization with full spectra (dense, independent path)."""
    zero_max, nz_min = 0.0, np.inf
    rel_max, dress_max, dres_zero = 0.0, 0.0, 0.0
    nchan = 0
    chan_maxdev = 0.0
    for L in (6, 7):
        ctx = Ctx(L, 'e')
        ops = C.operators(ctx)
        for n in range(L // 2 + 1):
            groups = C.sector_blocks(ctx, n, ops)
            for key, secs in groups.items():
                C.diagonalize(secs, keep_full=True)
                Om = {}
                for op in EXPECT:
                    for a in C.SECT:
                        for b in C.SECT:
                            if a in secs and b in secs:
                                Om[(op, a, b)] = dense_channel(ops[op], secs, a, b)
                # (a) selection rules
                for (op, a, b), M in Om.items():
                    if (a, b) in EXPECT[op]:
                        nz_min = min(nz_min, np.linalg.norm(M) / np.sqrt(max(M.size, 1)))
                    else:
                        zero_max = max(zero_max, abs(M).max() if M.size else 0.0)
                    nchan += 1
                # (b) Wigner-Eckart via P for every operator and channel
                for (op, a, b), M in Om.items():
                    pa, sa = C.PIMG[a]
                    pb, sb = C.PIMG[b]
                    opp, f = PCONJ[op]
                    # <m,b|O|n,a> = s_a s_b <m,Pb|P O P|n,Pa> = s_a s_b f <m,Pb|O'|n,Pa>
                    # Omega[b<-a] has rows b, cols a, so the partner element is Omega_{O'}[Pb<-Pa], keyed (op', Pa, Pb)
                    N2 = Om.get((opp, pa, pb))
                    if N2 is not None and M.size:
                        rel_max = max(rel_max, abs(M - sa * sb * f * N2).max())
                # (c) dressed observable
                if 'e2' in secs:
                    dress_max = max(dress_max, abs(Om[('DT', 'e2', 'e2b')] - Om[('Obond', 'e2', 'e2')]).max(),
                                    abs(Om[('DT', 'e2b', 'e2')] - Om[('Obond', 'e2', 'e2')]).max())
                    dres_zero = max(dres_zero, abs(Om[('DT', 'e2', 'e2')]).max(), abs(Om[('DT', 'e2b', 'e2b')]).max())
                # windowed production channel() reproduces the dense matrix
                for (op, a, b) in ((('Zbar', 'e2', 'e1')), ('iA', 'e2', 'e2'), ('DT', 'e2', 'e2b')):
                    if a in secs and b in secs and secs[a]['Vw'].shape[1] and secs[b]['Vw'].shape[1]:
                        fro2, mxe, W = C.channel(ops[op], secs[a]['B'], secs[b]['B'], secs[a]['Vw'], secs[b]['Vw'], chunk=17)
                        full = Om[(op, a, b)]
                        sub = full[secs[b]['lo']:secs[b]['hi'], secs[a]['lo']:secs[a]['hi']]
                        chan_maxdev = max(chan_maxdev, abs(W - sub).max(),
                                          abs(fro2 - np.linalg.norm(full) ** 2) / max(fro2, 1e-30))
    ok = zero_max < 1e-13 and nz_min > 1e-3 and rel_max < 1e-12 and dress_max < 1e-12 and dres_zero < 1e-13 and chan_maxdev < 1e-12
    report('2 selection rules, Wigner-Eckart (all channels, 5 ops), dressed factorization (L=6,7, full spectra)', ok,
           'forbidden max %.1e (n=%d channels), nonzero min rms %.1e, WE dev %.1e, DT=Obond dev %.1e, DT e2e2 zero %.1e, windowed vs dense %.1e' % (
               zero_max, nchan, nz_min, rel_max, dress_max, dres_zero, chan_maxdev))


def test3():
    """Completeness at L=6: sum over all blocks (all n incl. -k, both parities) and channels = ||O||_F^2."""
    L = 6
    ctx = Ctx(L, 'e')
    ops = C.operators(ctx)
    tot = {op: 0.0 for op in C.FROB_OPS}
    dims = 0
    worst = 0.0
    for n in range(L):
        groups = C.sector_blocks(ctx, n, ops)
        dims += sum(v['B'].shape[1] for g in groups.values() for s, v in g.items() if s in ('e1', 'esgn', 'e2', 'e2b'))
        for r in C.frobenius_table(ops, groups, n):
            tot[r['op']] += r['fro2']
    msgs = []
    for op in C.FROB_OPS:
        ref = float((np.abs(ops[op].data) ** 2).sum())
        worst = max(worst, abs(tot[op] - ref) / ref)
        msgs.append('%s %.6f/%.6f' % (op, tot[op], ref))
    report('3 completeness: sum of channel Frobenius^2 over all blocks = ||O||_F^2 (L=6)', worst < 1e-12 and dims == 3 ** L,
           'dims %d/%d, rel err %.1e | %s' % (dims, 3 ** L, worst, ' '.join(msgs)))


def test4():
    """e2b = P e2 spans the library e2b block; production process_task kinematics at L=6,7."""
    worst_span = 0.0
    dev = 0.0
    nz_ok = True
    for L in (6, 7):
        ctx = Ctx(L, 'e')
        ops = C.operators(ctx)
        for n in range(L):
            B2, k, err = lib.build_block(ctx, 'e2', n)
            B2b, k2, err2 = lib.build_block(ctx, 'e2b', n)
            PB = (ops['P'] @ B2).tocsc()
            res = PB - B2b @ (B2b.conj().T @ PB)
            worst_span = max(worst_span, mx(res), abs(B2.shape[1] - B2b.shape[1]), err2['U(C)'], err2['T'])
            worst_span = max(worst_span, mx(ctx.pmat(ctx.S.perm(ELEMS['C'])) @ PB - XI ** 2 * PB))
        infos, arrays = [], {}
        for n, mult in C.task_list(L):
            r = C.process_task(ctx, n, mult, ops)
            arrays.update(r['arrays'])
            infos.append(json.loads(json.dumps(dict(metas=r['metas'], frob=r['frob'], n=n, mult=mult, t_total=r['t_total'], t_frob=r['t_frob']), default=float)))
        s = C.summarize(L, infos, arrays)
        dev = max(dev, max(s['relation_max_dev'].values()), max(s['block_checks_max'].values()))
        for op in EXPECT:
            nz_ok &= set(tuple(c.split('>')) for c in s['nonzero_channels'][op]) == EXPECT[op]
        dev = max(dev, max(s['max_entry_forbidden_channels'].values()))
    report('4 e2b = U(T) e2 spans library e2b, production process_task kinematics, channel table = fusion table (L=6,7)',
           worst_span < 1e-12 and dev < 1e-12 and nz_ok, 'span err %.1e, max kinematic dev %.1e, table match %s' % (worst_span, dev, nz_ok))


if __name__ == '__main__':
    tests = {1: test1, 2: test2, 3: test3, 4: test4}
    sel = [int(a) for a in sys.argv[1:]] or list(tests)
    for i in sel:
        t = time.time()
        tests[i]()
        print('   (%.0fs)' % (time.time() - t), flush=True)
    print('ALL PASS' if all(RESULTS.values()) else 'SOME FAILED')
