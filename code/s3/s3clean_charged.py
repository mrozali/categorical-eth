"""Charged operators and dressed observable in the UNTWISTED space of the clean S3 qutrit chain.

Operators (zero-momentum site averages, (1/L) sum_j o_j, identical to the orbit average (1/L) sum_j T^j o_0 T^-j):
  Zbar     = (1/L) sum_j Z_j,  Z = diag(1, xi, xi^2) in the colour basis  (U(C) Zbar U(C)^dag = xi^2 Zbar)
  Zbardag  = Zbar^dag                                                        (charge xi)
  iA       = (i/L) sum_j (X_j - X_j^T),  X|a> = |a+1>                        (S3 sign rep: U(C)-even, U(T)-odd)
  Obond    = (1/L) sum_j delta(s_j,s_{j+1})   (library)
  DT       = U(T) Obond   (dressed bond observable)
Sectors e1, esgn, e2 are diagonalized with the library blocks (momentum n, reflection parity at k = 0, pi).
e2b = U(T) e2 (same energies, basis P B and eigenvectors P V).  P = U(T) is a symmetric permutation matrix.

   python s3clean_charged.py L [--task-id n] [--merge-only] [--partdir DIR] [--count]
Tasks = independent momentum groups n = 0..floor(L/2) (each carries both parities at k = 0, pi).
Output (under WORK_DIR/s3_regen/): data_charged/L{L}.npz, results/charged_L{L}.json, logs/charged_L{L}[_task*].log.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s3clean as lib  # noqa: E402
from s3clean import (Ctx, ELEMS, XI, EDGES, NBIN, build_block, parity_split, _clean,  # noqa: E402
                     to_real_if_possible, maxrss_gb, is_selfconj, momentum)

import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = str(WORK_DIR / 's3_regen')
SECT = ['e1', 'esgn', 'e2', 'e2b']
# P = U(T): sector -> (image sector, s) with P|n,sector> = s |n,image>.  Hence |n,a> = s_a P |n,P(a)>.
PIMG = {'e1': ('e1', 1), 'esgn': ('esgn', -1), 'e2': ('e2b', 1), 'e2b': ('e2', 1)}
# channels (a -> b) expected nonzero (fusion / charge selection rules, confirmed numerically in the tests)
NONZERO = {
    'Zbar': [('e2', 'e1'), ('e2', 'esgn'), ('e1', 'e2b'), ('esgn', 'e2b'), ('e2b', 'e2')],
    'iA': [('e1', 'esgn'), ('esgn', 'e1'), ('e2', 'e2'), ('e2b', 'e2b')],
    'Obond': [('e2', 'e2')],
    'DT': [('e2', 'e2b'), ('e2b', 'e2')],
}
FROB_OPS = ['Zbar', 'Zbardag', 'iA', 'Obond', 'DT']
REFCHAN = {'Zbar': ('e2', 'e1'), 'iA': ('e2', 'e2')}
KEYNAME = {'+': 'Rp', '-': 'Rm', '': 'k'}
FRAC = 0.25            # central 50%: indices [0.25 d, 0.75 d)
CHUNK = 768


# ------------------------------------------------------------------------------------------------
def operators(ctx):
    """All operators as sparse matrices on the full 3^L space, plus the permutation matrix P = U(T)."""
    S, L = ctx.S, ctx.L
    c = S.confs
    ph = np.array([1, XI, XI ** 2])
    z = np.zeros(S.N, complex)
    for j in range(L):
        z += ph[c[:, j]]
    z /= L
    Zbar = sp.diags(z).tocsr()
    Zbardag = sp.diags(z.conj()).tocsr()
    R, C, V = [], [], []
    for i in range(L):
        s = c[:, i].astype(np.int64)
        for d, sgn in ((1, 1.0), (2, -1.0)):
            R.append(S.idx + (((s + d) % 3) - s) * S.pw[i])
            C.append(S.idx)
            V.append(np.full(S.N, 1j * sgn / L))
    iA = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(S.N, S.N))
    Obond = ctx.observables()['bond'].tocsr()
    P = ctx.pmat(S.perm(ELEMS['T'])).tocsr()
    DT = (P @ Obond).tocsr()
    return dict(Zbar=Zbar, Zbardag=Zbardag, iA=iA, Obond=Obond, DT=DT, P=P)


def orbit_average_from_site0(ctx):
    """Independent construction of Zbar and iA as (1/L) sum_j T^j o_0 T^-j with the library translation (for tests)."""
    S, L = ctx.S, ctx.L
    c = S.confs
    s0 = c[:, 0].astype(np.int64)
    ph = np.array([1, XI, XI ** 2])
    out = {}
    specs = {'Zbar': ((S.idx,), (S.idx,), (ph[s0],)),
             'iA': (tuple(S.idx + (((s0 + d) % 3) - s0) * S.pw[0] for d in (1, 2)),
                    (S.idx, S.idx), (1j * np.ones(S.N), -1j * np.ones(S.N)))}
    for name, (rr, cc, vv) in specs.items():
        R, C, V = [], [], []
        for r, cl, v in zip(rr, cc, vv):
            r, cl = r.copy(), cl.copy()
            for _ in range(L):
                R.append(r)
                C.append(cl)
                V.append(v / L)
                r, cl = ctx.tm[r], ctx.tm[cl]
        out[name] = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(S.N, S.N))
    return out


# ------------------------------------------------------------------------------------------------
def _hermitize(Hb):
    Hd = Hb.toarray()
    ierr = abs(Hd - Hd.conj().T).max()
    Hd = (Hd + Hd.conj().T) / 2
    if abs(Hd.imag).max() == 0:
        Hd = Hd.real
    return Hd, ierr


def parity_key(ctx, Bk, k):
    """'+'/'-' = eigenvalue of the reflection R on the block (self-conjugate momentum), '' otherwise."""
    if not is_selfconj(k):
        return ''
    R = ctx.parity_unitaries()['e']
    Mb = (Bk.conj().T @ (R @ Bk)).toarray()
    lam = np.trace(Mb) / Mb.shape[0]
    if abs(Mb - lam * np.eye(Mb.shape[0])).max() > 1e-8 or abs(abs(lam) - 1) > 1e-8:
        raise RuntimeError('reflection parity not definite in block')
    return '+' if lam.real > 0 else '-'


def sector_blocks(ctx, n, ops=None):
    """Bases only: dict key -> dict sector -> dict(B, Hb) for sectors e1, esgn, e2 and e2b = P e2."""
    P = (ops['P'] if ops is not None else ctx.pmat(ctx.S.perm(ELEMS['T']))).tocsr()
    groups = {}
    k = momentum('e1', n, ctx.L)
    for sec in ('e1', 'esgn', 'e2'):
        B, k, err = build_block(ctx, sec, n)
        if B.shape[1] == 0:
            continue
        Hb = _clean(B.conj().T @ ctx.H @ B)
        for blk in parity_split(ctx, B, Hb):
            Bk = to_real_if_possible(blk['B']).tocsc()
            Hk = to_real_if_possible(blk['Hb'])
            if Bk.shape[1] == 0:
                continue
            key = parity_key(ctx, Bk, k)
            groups.setdefault(key, {})[sec] = dict(B=Bk, Hb=Hk, k=k)
    for key, secs in groups.items():
        if 'e2' in secs:
            B2b = (P @ secs['e2']['B']).tocsc()
            secs['e2b'] = dict(B=B2b, Hb=secs['e2']['Hb'], k=k)
    return groups


def diagonalize(secs, keep_full=False):
    """eigh of e1, esgn, e2 (e2b shares ev and V).  Stores window columns Vw (or all if keep_full)."""
    for sec in ('e1', 'esgn', 'e2'):
        if sec not in secs:
            continue
        b = secs[sec]
        Hd, ierr = _hermitize(b['Hb'])
        t0 = time.time()
        ev, V = sla.eigh(Hd, driver='evd', overwrite_a=True)
        d = len(ev)
        lo, hi = int(d * FRAC), int(d * (1 - FRAC))
        b.update(ev=ev, d=d, lo=lo, hi=hi, herm_err=ierr, t_eigh=time.time() - t0,
                 Vw=np.ascontiguousarray(V[:, lo:hi]))
        if keep_full:
            b['V'] = V
        del V
    if 'e2b' in secs:
        secs['e2b'].update({k: secs['e2'][k] for k in ('ev', 'd', 'lo', 'hi', 'Vw')})
        if keep_full:
            secs['e2b']['V'] = secs['e2']['V']
    return secs


def channel(O, Ba, Bb, Vaw=None, Vbw=None, chunk=CHUNK):
    """M = Bb^dag O Ba in column chunks.  Returns fro2, maxabs, and Omega = Vbw^dag M Vaw (Wb x Wa) if Vaw/Vbw given."""
    Bbh = Bb.conj().T.tocsr()
    OBa = (O @ Ba).tocsc()
    da = Ba.shape[1]
    fro2, mx = 0.0, 0.0
    X = None
    if Vaw is not None:
        X = np.zeros((Bb.shape[1], Vaw.shape[1]), dtype=np.result_type(OBa.dtype, Bb.dtype, Vaw.dtype))
    for c0 in range(0, da, chunk):
        c1 = min(da, c0 + chunk)
        Mc = (Bbh @ OBa[:, c0:c1]).tocsr()
        if Mc.nnz:
            a = np.abs(Mc.data)
            fro2 += float((a ** 2).sum())
            mx = max(mx, float(a.max()))
        if X is not None:
            X += Mc @ Vaw[c0:c1, :]
    Om = None
    if X is not None:
        Om = Vbw.conj().T @ X
    return fro2, mx, Om


def window_stats(Om, Eb, Ea, cutoff, excl_diag):
    """Binned |Om| statistics in |omega| = |Eb[m]-Ea[n]| (rows m in b, columns n in a), library bins."""
    Wb, Wa = Om.shape
    cnt = np.zeros(NBIN, np.int64)
    s1 = np.zeros(NBIN)
    s2 = np.zeros(NBIN)
    nbelow = nabove = 0
    sn, ss1, ss2 = 0, 0.0, 0.0
    chunk = max(1, int(2.5e7 // max(Wa, 1)))
    for a0 in range(0, Wb, chunk):
        b0 = min(Wb, a0 + chunk)
        om = np.abs(Eb[a0:b0, None] - Ea[None, :])
        ao = np.abs(Om[a0:b0, :])
        if excl_diag:
            idx = np.arange(a0, b0)
            om[idx - a0, idx] = -1.0
        ib = np.digitize(om, EDGES) - 1
        ok = (ib >= 0) & (ib < NBIN) & (om >= 0)
        nbelow += int(((ib < 0) & (om >= 0)).sum())
        nabove += int((ib >= NBIN).sum())
        ibk = ib[ok]
        cnt += np.bincount(ibk, minlength=NBIN)
        s1 += np.bincount(ibk, weights=ao[ok], minlength=NBIN)
        s2 += np.bincount(ibk, weights=ao[ok] ** 2, minlength=NBIN)
        sel = (om >= 0) & (om < cutoff)
        sn += int(sel.sum())
        ss1 += float(ao[sel].sum())
        ss2 += float((ao[sel] ** 2).sum())
    return dict(cnt=cnt, s1=s1, s2=s2, out=np.array([nbelow, nabove]), small=np.array([sn, ss1, ss2]))


def aligned(a, b):
    """Channels whose window rows/columns carry the same energies (index-diagonal = same state or its P-partner)."""
    return a == b or {a, b} == {'e2', 'e2b'}


def rel_dev(X, Y, f):
    return float(abs(X - f * Y).max()) if X.size else 0.0


def process_group(ctx, ops, secs, bid, mult, do_stats=True, log=None):
    """All channels of one (momentum, parity) group.  Returns (arrays, meta)."""
    t0 = time.time()
    arr = {}
    meta = dict(id=bid, mult=int(mult))
    for s in SECT:
        if s in secs:
            meta['d_' + s] = int(secs[s]['B'].shape[1])
    # eigen-checks of e2b = P e2
    chk = {}
    if 'e2b' in secs:
        b2, b = secs['e2b'], secs['e2']
        d = b['d']
        chk['e2b_orthonormality'] = float(abs((b2['B'].conj().T @ b2['B'] - sp.identity(d)).data).max()) if d else 0.0
        X = (b2['B'].conj().T @ ctx.H @ b2['B']) - b['Hb']
        chk['e2b_H_block_minus_e2'] = float(abs(X.data).max()) if X.nnz else 0.0
        cross = b2['B'].conj().T @ b['B']
        chk['e2b_orth_to_e2'] = float(abs(cross.data).max()) if cross.nnz else 0.0
        nsamp = min(6, b['Vw'].shape[1])
        cols = np.unique(np.linspace(0, b['Vw'].shape[1] - 1, nsamp).astype(int))
        v = b2['B'] @ b['Vw'][:, cols]
        E = b['ev'][b['lo']:b['hi']][cols]
        chk['e2b_eigen_residual'] = float(abs(ctx.H @ v - v * E[None, :]).max())
        b0 = b['B'] @ b['Vw'][:, cols]
        chk['e2_eigen_residual'] = float(abs(ctx.H @ b0 - b0 * E[None, :]).max())
    meta['checks'] = chk
    for s in ('e1', 'esgn', 'e2'):
        if s in secs:
            meta['t_eigh_' + s] = secs[s]['t_eigh']
            meta['herm_err_' + s] = float(secs[s]['herm_err'])
    # window quantities
    win = {s: secs[s]['ev'][secs[s]['lo']:secs[s]['hi']] for s in secs}
    dbar = {s: (w[-1] - w[0]) / (len(w) - 1) if len(w) > 1 else float('nan') for s, w in win.items()}
    meta['dbar'] = {s: float(v) for s, v in dbar.items()}
    meta['window'] = {s: [int(secs[s]['lo']), int(secs[s]['hi'])] for s in secs}
    for s in secs:
        arr['%s/ev_win_%s' % (bid, s)] = win[s]
    t_chan = time.time()
    omegas = {}
    for op in NONZERO if do_stats else {}:
        O = ops[op]
        for (a, b) in NONZERO[op]:
            if a not in secs or b not in secs:
                continue
            fro2, mx, Om = channel(O, secs[a]['B'], secs[b]['B'], secs[a]['Vw'], secs[b]['Vw'])
            if Om.shape[0] < 2 or Om.shape[1] < 2:
                omegas[(op, a, b)] = Om
                continue
            omegas[(op, a, b)] = Om
            db_ab = 0.5 * (dbar[a] + dbar[b])
            st = window_stats(Om, win[b], win[a], 6 * db_ab, aligned(a, b))
            pre = '%s/%s|%s>%s/' % (bid, op, a, b)
            for k_, v_ in st.items():
                arr[pre + k_] = v_
            arr[pre + 'cutoff'] = np.array(6 * db_ab)
            if aligned(a, b):
                arr[pre + 'diag'] = np.diagonal(Om).copy()
    # relations (exact kinematics)
    rel = {}

    def get(op, a, b):
        return omegas.get((op, a, b))

    for (a, b) in NONZERO['Zbar']:
        pa, sa = PIMG[a]
        pb, sb = PIMG[b]
        X, Y = get('Zbar', a, b), get('Zbar', pb, pa)
        if X is not None and Y is not None:
            rel['Zbar[%s>%s] = s_a s_b Zbar[%s>%s]^H' % (a, b, pb, pa)] = rel_dev(X, Y.conj().T, sa * sb)
    for (a, b) in NONZERO['iA']:
        pa, sa = PIMG[a]
        pb, sb = PIMG[b]
        X, Y = get('iA', a, b), get('iA', pa, pb)
        if X is not None and Y is not None and not ((a, b) == (pa, pb) and -sa * sb == 1):
            rel['iA[%s>%s] = -s_a s_b iA[%s>%s]' % (a, b, pa, pb)] = rel_dev(X, Y, -sa * sb)
        Yh = get('iA', b, a)
        if X is not None and Yh is not None and (a, b) <= (b, a):
            rel['iA[%s>%s] = iA[%s>%s]^H' % (a, b, b, a)] = rel_dev(X, Yh.conj().T, 1)
    Xo, Xd1, Xd2 = get('Obond', 'e2', 'e2'), get('DT', 'e2', 'e2b'), get('DT', 'e2b', 'e2')
    if Xo is not None and Xd1 is not None:
        rel['DT[e2>e2b] = Obond[e2>e2]'] = rel_dev(Xd1, Xo, 1)
        rel['DT[e2b>e2] = Obond[e2>e2]'] = rel_dev(Xd2, Xo, 1)
        meta['dressed_scale'] = float(abs(Xo).max())
        dd = np.diagonal(Xd1)
        arr['%s/DT_partner_diag' % bid] = dd.copy()
        arr['%s/Obond_diag_e2' % bid] = np.diagonal(Xo).copy()
        rel['partner = bond diagonal (<n,e2b|DT|n,e2> = <n,e2|Obond|n,e2>)'] = float(abs(dd - np.diagonal(Xo)).max())
    meta['rel_dev'] = rel
    omegas.clear()
    meta['t_channels'] = time.time() - t_chan
    # Frobenius table: all 16 channels for every operator, all parity key pairs handled by the caller
    meta['t_total'] = time.time() - t0
    return arr, meta


def frobenius_table(ops, groups, n):
    """fro2 and max entry of Bb^dag O Ba for every operator, every (a,key_a) -> (b,key_b), exact zeros included."""
    rows = []
    for op in FROB_OPS:
        O = ops[op]
        for ka, sa in groups.items():
            for a in SECT:
                if a not in sa:
                    continue
                OBa = (O @ sa[a]['B']).tocsc()
                da = sa[a]['B'].shape[1]
                for kb, sb in groups.items():
                    for b in SECT:
                        if b not in sb:
                            continue
                        Bbh = sb[b]['B'].conj().T.tocsr()
                        fro2, mx = 0.0, 0.0
                        for c0 in range(0, da, CHUNK):
                            Mc = (Bbh @ OBa[:, c0:c0 + CHUNK]).tocsr()
                            if Mc.nnz:
                                aa = np.abs(Mc.data)
                                fro2 += float((aa ** 2).sum())
                                mx = max(mx, float(aa.max()))
                        rows.append(dict(op=op, a=a, b=b, ka=ka, kb=kb, fro2=fro2, maxabs=mx,
                                         da=int(da), db=int(sb[b]['B'].shape[1])))
    return rows


def process_task(ctx, n, mult, ops=None, do_stats=True, log=None):
    """One momentum group n: diagonalize, Frobenius table (all channels), window stats and relations."""
    t0 = time.time()
    ops = ops or operators(ctx)
    groups = sector_blocks(ctx, n, ops)
    t_basis = time.time() - t0
    if log:
        log('n=%d: basis %.1fs, keys %s, dims %s' % (n, t_basis, list(groups), {k: {s: v['B'].shape[1] for s, v in g.items()} for k, g in groups.items()}))
    t1 = time.time()
    frob = frobenius_table(ops, groups, n)
    t_frob = time.time() - t1
    arrs, metas = {}, []
    for key, secs in groups.items():
        diagonalize(secs)
        bid = 'n%d_%s' % (n, KEYNAME[key])
        arr, meta = process_group(ctx, ops, secs, bid, mult, do_stats, log)
        meta.update(n=n, key=key, k=float(momentum('e1', n, ctx.L)), rss_gb=maxrss_gb())
        arrs.update(arr)
        metas.append(meta)
        if log:
            log('  group %s dims %s eigh %s chan %.1fs rss %.2fGB maxrel %.1e' % (
                bid, {s: meta.get('d_' + s) for s in SECT}, {s: round(meta.get('t_eigh_' + s, 0), 1) for s in ('e1', 'esgn', 'e2')},
                meta['t_channels'], meta['rss_gb'], max(meta['rel_dev'].values()) if meta['rel_dev'] else float('nan')))
        for s in secs:
            secs[s].pop('Vw', None)
    return dict(arrays=arrs, metas=metas, frob=frob, n=n, mult=int(mult), t_basis=t_basis, t_frob=t_frob,
                t_total=time.time() - t0)


# ------------------------------------------------------------------------------------------------
def task_list(L):
    return [(n, 1 if (n == 0 or 2 * n == L) else 2) for n in range(L // 2 + 1)]


def part_path(partdir, L, n):
    return os.path.join(partdir, 'L%d' % L, 'charged_n%d.npz' % n)


def save_part(path, res):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = dict(res['arrays'])
    info = dict(metas=res['metas'], frob=res['frob'], n=res['n'], mult=res['mult'], t_basis=res['t_basis'],
                t_frob=res['t_frob'], t_total=res['t_total'])
    arr['__info'] = np.array(json.dumps(info, default=float))
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, path)


def chan_name(op, a, b):
    return '%s|%s>%s' % (op, a, b)


def summarize(L, infos, arrays):
    """Pool over momentum groups with multiplicity weights (-k copies)."""
    out = dict(L=L, n_groups=len(infos), model='H = sum d(s_i,s_i+1)+d(s_i,s_i+2)+X+X^T, untwisted, periodic')
    mw = {}
    for inf in infos:
        mw[inf['n']] = inf['mult']
    # (a) selection rules from the Frobenius table
    fr = {}
    for inf in infos:
        for r in inf['frob']:
            key = (r['op'], r['a'], r['b'], 'same' if r['ka'] == r['kb'] else 'cross')
            d = fr.setdefault(key, dict(fro2=0.0, dd=0.0, mx=0.0))
            d['fro2'] += inf['mult'] * r['fro2']
            d['dd'] += inf['mult'] * r['da'] * r['db']
            d['mx'] = max(d['mx'], r['maxabs'])
    tab = {}
    for (op, a, b, kind), d in fr.items():
        tab.setdefault(op, {}).setdefault('%s>%s' % (a, b), {})[kind] = dict(
            kappa=d['fro2'] / d['dd'] if d['dd'] else 0.0, fro2=d['fro2'], max_entry=d['mx'])
    out['frobenius'] = tab
    nonzero, maxzero = {}, {}
    for op, ch in tab.items():
        kmax = max(v['same']['kappa'] for v in ch.values())
        nonzero[op] = sorted(c for c, v in ch.items() if v['same']['kappa'] > 1e-12 * kmax)
        zs = [v['same']['max_entry'] for c, v in ch.items() if c not in nonzero[op]]
        zs += [v['cross']['max_entry'] for v in ch.values() if 'cross' in v]
        maxzero[op] = max(zs) if zs else 0.0
    out['nonzero_channels'] = nonzero
    out['max_entry_forbidden_channels'] = maxzero
    # (b),(c) relation deviations and block checks
    rel, chk = {}, {}
    for inf in infos:
        for m in inf['metas']:
            for k, v in m['rel_dev'].items():
                rel[k] = max(rel.get(k, 0.0), v)
            for k, v in m['checks'].items():
                chk[k] = max(chk.get(k, 0.0), v)
    out['relation_max_dev'] = rel
    out['block_checks_max'] = chk
    # (2) channel statistics
    ch = {}
    for op, lst in NONZERO.items():
        for (a, b) in lst:
            name = chan_name(op, a, b)
            cnt = np.zeros(NBIN)
            s1 = np.zeros(NBIN)
            s2 = np.zeros(NBIN)
            small = np.zeros(3)
            tot_pairs = 0.0
            for inf in infos:
                for m in inf['metas']:
                    pre = '%s/%s/' % (m['id'], name)
                    if pre + 'cnt' not in arrays:
                        continue
                    w = m['mult']
                    cnt += w * arrays[pre + 'cnt']
                    s1 += w * arrays[pre + 's1']
                    s2 += w * arrays[pre + 's2']
                    small += w * arrays[pre + 'small']
            if small[0] == 0:
                continue
            e = dict(small_n=small[0], mean_abs=small[1] / small[0], mean_sq=small[2] / small[0],
                     rms=float(np.sqrt(small[2] / small[0])))
            e['Gamma'] = e['mean_sq'] / e['mean_abs'] ** 2
            kap = tab[op]['%s>%s' % (a, b)]['same']['kappa']
            e['kappa'] = kap
            e['msq_over_kappa'] = e['mean_sq'] / kap if kap > 0 else None
            e['bins_cnt'] = cnt.tolist()
            e['bins_s1'] = s1.tolist()
            e['bins_s2'] = s2.tolist()
            ch[name] = e
    for op, (a, b) in REFCHAN.items():
        ref = ch.get(chan_name(op, a, b))
        for (aa, bb) in NONZERO[op]:
            e = ch.get(chan_name(op, aa, bb))
            if e and ref and e['msq_over_kappa'] and ref['msq_over_kappa']:
                e['Q'] = e['msq_over_kappa'] / ref['msq_over_kappa']
                e['Q_ref'] = '%s %s>%s' % (op, a, b)
    out['channels'] = ch
    # (3),(4) diagonal terms
    dg = {}
    for name in ('iA|e2>e2', 'iA|e2b>e2b', 'Zbar|e2b>e2', 'DT|e2>e2b', 'DT|e2b>e2', 'Obond|e2>e2'):
        W, sm, sa2, sd2, wd = 0.0, 0.0, 0.0, 0.0, 0.0
        sm_im, sm_re = 0.0, 0.0
        for inf in infos:
            for m in inf['metas']:
                key = '%s/%s/diag' % (m['id'], name)
                if key not in arrays:
                    continue
                d = arrays[key]
                w = m['mult']
                W += w * len(d)
                sm_re += w * d.real.sum()
                sm_im += w * d.imag.sum()
                sa2 += w * (np.abs(d) ** 2).sum()
                if len(d) > 1:
                    sd2 += w * len(d) * np.mean(np.abs(np.diff(d)) ** 2) / 2
                    wd += w * len(d)
        if W == 0:
            continue
        e = dict(count=W, mean_re=sm_re / W, mean_im=sm_im / W, rms=float(np.sqrt(sa2 / W)),
                 sigma_d=float(np.sqrt(sd2 / wd)) if wd else None)
        c = ch.get(name)
        if name == 'DT|e2>e2b':
            c = ch.get('DT|e2>e2b')
        if c:
            e['offdiag_rms_small'] = c['rms']
            e['diag_rms_over_offdiag_rms'] = e['rms'] / c['rms']
            e['mean_abs_over_offdiag_rms'] = float(np.hypot(e['mean_re'], e['mean_im']) / c['rms'])
        dg[name] = e
    out['diagonal_terms'] = dg
    out['wall_s'] = dict(total=sum(i['t_total'] for i in infos), frob=sum(i['t_frob'] for i in infos),
                         eigh=sum(m.get('t_eigh_e1', 0) + m.get('t_eigh_esgn', 0) + m.get('t_eigh_e2', 0)
                                  for i in infos for m in i['metas']))
    out['peak_rss_gb'] = max(m['rss_gb'] for i in infos for m in i['metas'])
    out['dims'] = {m['id']: {s: m.get('d_' + s) for s in SECT} for i in infos for m in i['metas']}
    out['mean_level_spacing'] = {m['id']: m['dbar'] for i in infos for m in i['metas']}
    return out


def merge(L, partdir):
    infos, arrays = [], {}
    for (n, mult) in task_list(L):
        p = part_path(partdir, L, n)
        if not os.path.exists(p):
            print('missing part', p)
            continue
        z = np.load(p)
        for k in z.files:
            if k == '__info':
                infos.append(json.loads(str(z[k])))
            else:
                arrays[k] = z[k]
    arrays_out = dict(arrays)
    arrays_out['__edges'] = EDGES
    arrays_out['__info'] = np.array(json.dumps(infos, default=float))
    os.makedirs(os.path.join(ROOT, 'data_charged'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'data_charged', 'L%d.npz' % L), **arrays_out)
    summ = summarize(L, infos, arrays)
    with open(os.path.join(ROOT, 'results', 'charged_L%d.json' % L), 'w') as f:
        json.dump(summ, f, indent=1, default=float)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('L', type=int)
    ap.add_argument('--task-id', type=int, default=None)
    ap.add_argument('--count', action='store_true')
    ap.add_argument('--merge-only', action='store_true')
    ap.add_argument('--partdir', default=os.path.join(ROOT, 'parts_charged'))
    a = ap.parse_args()
    L = a.L
    tl = task_list(L)
    if a.count:
        print(len(tl))
        return
    if a.merge_only:
        merge(L, a.partdir)
        return
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    logf = open(os.path.join(ROOT, 'logs', 'charged_L%d%s.log' % (L, '' if a.task_id is None else '_task%d' % a.task_id)), 'a')

    def log(msg):
        line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    if a.task_id is not None:
        tl = [tl[a.task_id]]
    log('start charged L=%d tasks=%s' % (L, [t[0] for t in tl]))
    t0 = time.time()
    ctx = Ctx(L, 'e')
    ops = operators(ctx)
    for (n, mult) in tl:
        p = part_path(a.partdir, L, n)
        if os.path.exists(p):
            log('skip existing n=%d' % n)
            continue
        res = process_task(ctx, n, mult, ops, log=log)
        save_part(p, res)
        log('saved %s (task %.0fs, elapsed %.0fs, rss %.2f GB)' % (p, res['t_total'], time.time() - t0, maxrss_gb()))
    if a.task_id is None:
        summ = merge(L, a.partdir)
        log('merged; total %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
