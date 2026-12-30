"""Validation tests for the production pipeline.  python s3clean_tests.py [test numbers...]"""
import sys
import os
import time
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3clean as lib  # noqa: E402
from s3clean import Ctx, ELEMS, process_task, SECTORS_OF, CENTRALIZER, GNAMES  # noqa: E402

RESULTS = {}


def report(name, ok, msg=''):
    RESULTS[name] = ok
    print('%s  %s  %s' % ('PASS' if ok else 'FAIL', name, msg), flush=True)


def mx(M):
    M = sp.csr_matrix(M)
    return abs(M.data).max() if M.nnz else 0.0


def all_blocks(ctx, do_obs=False, split=True):
    """All blocks of H_x: every n, every sector of this twist (incl. e2b, cxi2 partners), all parities."""
    L = ctx.L
    out = []
    for s in SECTORS_OF[ctx.x]:
        for n in range(L):
            for bid, meta, res in process_task(ctx, s, n, 1, do_obs=do_obs, split=split):
                out.append((s, n, meta, res))
    return out


def test1():
    worst = 0
    for L in (5, 6, 7):
        S = lib.Space(L)
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            H = ctx.H
            e_sym = mx(H - H.T) + (abs(H.imag).max() if np.iscomplexobj(H.data) else 0)
            Tm = ctx.pmat(ctx.tm)
            e_T = mx(H @ Tm - Tm @ H)
            tl = np.array_equal(ctx.tpow(L), S.perm(ELEMS[x]))
            e_U = max(mx(H @ ctx.pmat(S.perm(ELEMS[g])) - ctx.pmat(S.perm(ELEMS[g])) @ H) for g in CENTRALIZER[x])
            worst = max(worst, e_sym, e_T, e_U)
            if not tl:
                report('1 T^L=U(x) L=%d x=%s' % (L, x), False)
                return
    report('1 [H,T_x]=0, T_x^L=U(x), [H,U(g)]=0, H real symmetric (L=5,6,7; x=e,T,C)', worst < 1e-12, 'max err %.1e' % worst)


def test2():
    ok = True
    msgs = []
    for L in (5, 6, 7, 8):
        S = lib.Space(L)
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            bl = all_blocks(ctx)
            tot = sum(m['dim'] for _, _, m, _ in bl)
            nb = len(bl)
            ok &= (tot == 3 ** L)
            msgs.append('L%d%s:%d/%d(%d blocks)' % (L, x, tot, 3 ** L, nb))
    report('2 block dimensions (all k, copies, parities) sum to 3^L', ok, ' '.join(msgs))


def test3():
    ok = True
    msgs = []
    for L in (6, 7):
        S = lib.Space(L)
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            bl = all_blocks(ctx)
            ev = np.sort(np.concatenate([r['evals'] for _, _, _, r in bl]))
            ref = np.linalg.eigvalsh(ctx.H.toarray())
            err = abs(ev - ref).max() if len(ev) == len(ref) else np.inf
            ok &= err < 1e-10
            msgs.append('L%d%s %.1e' % (L, x, err))
    report('3 union of block spectra = eigvalsh(dense H_x)', ok, ' '.join(msgs))


def spec(blocks, s, n):
    return np.sort(np.concatenate([r['evals'] for (ss, nn, m, r) in blocks if ss == s and nn == n]))


def test4():
    ok = True
    msgs = []
    for L in (6, 7):
        S = lib.Space(L)
        pairs = []
        worst = {}
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            bl = all_blocks(ctx)
            for n in range(L):
                nm = (L - n) % L
                nmt = (-n - 1) % L
                nmc = (L - n - 1) % L
                rel = []
                if x == 'e':
                    for s in ('e1', 'esgn'):
                        rel.append((s, n, s, nm))
                    rel += [('e2', n, 'e2', nm), ('e2', n, 'e2b', n), ('e2', n, 'e2b', nm)]
                elif x == 'T':
                    rel += [('tp', n, 'tp', nm), ('tm', n, 'tm', nmt)]
                else:
                    rel += [('c1', n, 'c1', nm), ('cxi', n, 'cxi2', nmc)]
                for (s1, n1, s2, n2) in rel:
                    a, b = spec(bl, s1, n1), spec(bl, s2, n2)
                    e = abs(a - b).max() if len(a) == len(b) else np.inf
                    key = '%s(n)~%s(%s)' % (s1, s2, 'n' if (s1 == 'e2' and s2 == 'e2b' and n2 == n) else '-n')
                    worst[key] = max(worst.get(key, 0), e)
        ok &= all(v < 1e-10 for v in worst.values())
        msgs.append('L%d: %s' % (L, ' '.join('%s %.0e' % (k, v) for k, v in worst.items())))
    report('4 copy relations (conjugate k<->-k, e2 partner, cxi<->cxi2)', ok, ' | '.join(msgs))


def test5():
    L = 6
    S = lib.Space(L)
    ctx = Ctx(L, 'e', S)
    from s3chain import sector_basis
    B = sector_basis(S, 'e2')
    old = np.linalg.eigvalsh((B.conj().T @ ctx.H @ B).toarray() if sp.issparse(B) else B.T @ ctx.H @ B)
    bl = all_blocks(ctx)
    new = np.sort(np.concatenate([r['evals'] for s, n, m, r in bl if s == 'e2']))
    err = abs(old - new).max() if len(old) == len(new) else np.inf
    report('5 e2 (xi charge, all k) spectrum = old sector_basis e2', err < 1e-10, 'dim %d vs %d, err %.1e' % (len(new), len(old), err))


def test6():
    ok = True
    msgs = []
    for L in (8, 9):
        S = lib.Space(L)
        ndeg = 0
        nblk = 0
        mingap = np.inf
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            for (s, n, mult) in lib.task_list(L):
                if lib.SECTORS[s][0] != x:
                    continue
                for bid, meta, res in process_task(ctx, s, n, mult, do_obs=False):
                    g = np.diff(res['evals'])
                    nblk += 1
                    mingap = min(mingap, g.min())
                    c = int((g < 1e-9).sum())
                    if c:
                        ndeg += c
                        print('   degeneracies in', bid, c)
        ok &= ndeg == 0
        msgs.append('L%d: %d blocks, %d near-degenerate gaps, min gap %.1e' % (L, nblk, ndeg, mingap))
    report('6 no exact degeneracies inside final blocks', ok, ' | '.join(msgs))
    if not ok:
        print('STOP: unresolved symmetry')


def test7():
    worst = 0
    msg = []
    for L in (6, 7):
        S = lib.Space(L)
        for x in 'eTC':
            ctx = Ctx(L, x, S)
            Tm = ctx.pmat(ctx.tm)
            Ms = ctx.parity_unitaries()
            for name, O in ctx.observables().items():
                assert mx(O - O.T) < 1e-13
                e = mx(O @ Tm - Tm @ O)
                for g in CENTRALIZER[x]:
                    U = ctx.pmat(S.perm(ELEMS[g]))
                    e = max(e, mx(O @ U - U @ O))
                for g, M in Ms.items():
                    if mx(M @ ctx.H - ctx.H @ M) < 1e-12:    # the M used for parity splitting
                        e = max(e, mx(O @ M - M @ O))
                worst = max(worst, e)
    # and block diagonality in final blocks: O B in range(B) for every final block at L=7
    S = lib.Space(7)
    blkerr = 0
    for x in 'eTC':
        ctx = Ctx(7, x, S)
        obs = ctx.observables()
        for s in SECTORS_OF[x]:
            for n in range(0, 7):
                B, k, err = lib.build_block(ctx, s, n)
                Hb = lib._clean(B.conj().T @ ctx.H @ B)
                for blk in lib.parity_split(ctx, B, Hb):
                    Bk = blk['B']
                    for O in obs.values():
                        Ob = O @ Bk
                        res = Ob - Bk @ (Bk.conj().T @ Ob)
                        blkerr = max(blkerr, mx(res))
    report('7 observables commute with T_x, U(g in centralizer), parity unitaries; block diagonal in final blocks',
           worst < 1e-12 and blkerr < 1e-12, 'full-space max %.1e, block leakage %.1e' % (worst, blkerr))


def test8(L=10):
    quick = {'e1': 0.533, 'esgn': 0.533, 'tp': 0.533, 'tm': 0.528, 'c1': 0.530, 'cxi': 0.529}
    S = lib.Space(L)
    acc = {}
    for x in 'eTC':
        ctx = Ctx(L, x, S)
        for (s, n, mult) in lib.task_list(L):
            if lib.SECTORS[s][0] != x:
                continue
            for bid, meta, res in process_task(ctx, s, n, mult, do_obs=False):
                a = acc.setdefault(s, dict(all=[0., 0.], ns=[0., 0.]))
                w = meta['n_ratios'] * mult
                a['all'][0] += w * meta['mean_r']
                a['all'][1] += w
                if not meta['self_conj']:
                    a['ns'][0] += w * meta['mean_r']
                    a['ns'][1] += w
    ok = True
    msgs = []
    for s, a in acc.items():
        rns = a['ns'][0] / a['ns'][1]
        rall = a['all'][0] / a['all'][1]
        q = quick.get(s)
        if q is not None:
            ok &= abs(rns - q) < 0.0006
        msgs.append('%s %.4f(quick %s) incl.selfconj %.4f' % (s, rns, q, rall))
    report('8 L=%d <r> reproduces quick test (k != -k blocks)' % L, ok, ' | '.join(msgs))


if __name__ == '__main__':
    tests = {1: test1, 2: test2, 3: test3, 4: test4, 5: test5, 6: test6, 7: test7, 8: test8}
    sel = [int(a) for a in sys.argv[1:]] or list(tests)
    for i in sel:
        t = time.time()
        tests[i]()
        print('   (%.0fs)' % (time.time() - t), flush=True)
    print('ALL PASS' if all(RESULTS.values()) else 'SOME FAILED')
