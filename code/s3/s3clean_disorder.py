"""Disorder operators H_e -> H_T, H_C for the clean S3 qutrit chain (sector-changing operators).

All three Hamiltonians act on the same 3^L space.  The translation-covariant orbit sum (twist inserted at every bond)

   D_x[o](q) = (1/L) sum_{j=0}^{L-1} e^{i q j} T_x^j o_0 T_e^{-j},     o_0 in {1, A_0 = X_0 - X_0^T, Z_0^dag}

obeys  T_x D T_e^{-1} = e^{-iq} [ D + (e^{iqL} U(x) - 1) o_0 / L ],  so  P_b T_x D T_e^{-1} = e^{-iq} P_b D  on a target
sector b with U(x) = theta_b exactly when e^{iqL} theta_b = 1.  We use q_b = -arg(theta_b)/L (principal arg in (-pi, pi]).
Then D(q_b) maps (a, k) of H_e into (b, k') of H_x with  k' = k - q_b  (T_x D = e^{-iq} D T_e, derived and verified numerically).

Operators:  IT = D_T[1]  ITA = D_T[A_0]  IC = D_C[1]  ICZ = D_C[Z_0^dag].
Channels (a -> b), a in {e1, esgn, e2, e2b}, b in {tp, tm} (twist T) or {c1, cxi, cxi2} (twist C).

   python s3clean_disorder.py L [--task-id n | --group g] [--count] [--count-groups] [--merge-only] [--partdir DIR]
Output (under WORK_DIR/s3_regen/): data_disorder/L{L}.npz, results/disorder_L{L}.json, logs/disorder_L{L}.log.  Parts (one npz per target block)
live in parts_disorder/L{L}/ of that folder and a finished part is skipped on restart.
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
import s3clean_charged as CH  # noqa: E402
from s3clean import (Ctx, ELEMS, XI, EDGES, NBIN, GNAMES, SIGN, build_block, parity_split, _clean,  # noqa: E402
                     to_real_if_possible, maxrss_gb, momentum, is_selfconj)

import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
ROOT = str(WORK_DIR / 's3_regen')
ESRC = ['e1', 'esgn', 'e2', 'e2b']
TWIST_OF = {'tp': 'T', 'tm': 'T', 'c1': 'C', 'cxi': 'C', 'cxi2': 'C'}
TARGETS = {'T': ['tp', 'tm'], 'C': ['c1', 'cxi', 'cxi2']}
THETA = {'tp': 1.0 + 0j, 'tm': -1.0 + 0j, 'c1': 1.0 + 0j, 'cxi': XI, 'cxi2': XI ** 2}   # U(x) on the sector (tested)
THETA_ARG = {'tp': 0.0, 'tm': np.pi, 'c1': 0.0, 'cxi': 2 * np.pi / 3, 'cxi2': -2 * np.pi / 3}   # principal arguments
OPS = {'IT': ('T', 'one'), 'ITA': ('T', 'A'), 'IC': ('C', 'one'), 'ICZ': ('C', 'Zd')}
OPNAME = {'IT': 'I_T', 'ITA': 'I_T A', 'IC': 'I_C', 'ICZ': 'I_C Z^dag'}
# channels (a, b) expected nonzero: fusion / U(g) charge rules (confirmed numerically in the tests)
EXPECTED = {
    'IT': [('e1', 'tp'), ('esgn', 'tm'), ('e2', 'tp'), ('e2', 'tm'), ('e2b', 'tp'), ('e2b', 'tm')],
    'ITA': [('e1', 'tm'), ('esgn', 'tp'), ('e2', 'tp'), ('e2', 'tm'), ('e2b', 'tp'), ('e2b', 'tm')],
    'IC': [('e1', 'c1'), ('esgn', 'c1'), ('e2', 'cxi'), ('e2b', 'cxi2')],
    'ICZ': [('e1', 'cxi'), ('esgn', 'cxi'), ('e2', 'cxi2'), ('e2b', 'c1')],
}
REFCHAN = {'IT': ('e1', 'tp'), 'ITA': ('e1', 'tm'), 'IC': ('e1', 'c1'), 'ICZ': ('e1', 'cxi')}
FRAC = 0.25
CHUNK = 768
THR = 1e-9            # a sub-block pair with max |entry| below this is an exact zero (selection rule)
OMEGAS = [0.005, 0.02, 0.1, 0.5, 2.0]
KEYTAG = {'+': 'Rp', '-': 'Rm', '': 'k'}


def q_of(sector, L):
    return -THETA_ARG[sector] / L


def partner(sector, n, L):
    """Block (sector', n') whose basis is the complex conjugate of that of (sector, n): momentum -k."""
    if sector in ('tp', 'c1'):
        return sector, (L - n) % L
    if sector == 'tm':
        return 'tm', (L - 1 - n) % L
    return ('cxi2' if sector == 'cxi' else 'cxi'), (L - 1 - n) % L


def target_tasks(L):
    out = []
    out += [('tp', n) for n in range(L // 2 + 1)]
    out += [('tm', n) for n in range((L - 1) // 2 + 1)]
    out += [('c1', n) for n in range(L // 2 + 1)]
    out += [('cxi', n) for n in range(L)]
    return out


# ------------------------------------------------------------------------------------------------
class Setup:
    """Space, the three Hamiltonians / translations, U(T), and cached disorder operators."""

    def __init__(self, L):
        self.L = L
        e = Ctx(L, 'e')
        self.S = e.S
        self.ctx = {'e': e, 'T': Ctx(L, 'T', e.S), 'C': Ctx(L, 'C', e.S)}
        self.P = e.pmat(e.S.perm(ELEMS['T'])).tocsr()
        self._D = {}
        self._inv = {}
        self._U = {}

    def inv_tpow(self, j):
        """Index map of T_e^{-j}:  T_e^{-j}|n> = |inv[n]>."""
        if j not in self._inv:
            fwd = self.ctx['e'].tpow(j)
            inv = np.empty_like(fwd)
            inv[fwd] = np.arange(len(fwd))
            self._inv[j] = inv
        return self._inv[j]

    def Umat(self, g):
        if g not in self._U:
            self._U[g] = self.ctx['e'].pmat(self.S.perm(ELEMS[g])).tocsr()
        return self._U[g]

    def D(self, op, q):
        key = (op, round(float(q), 12))
        if key not in self._D:
            self._D[key] = build_D(self, OPS[op][0], OPS[op][1], q)
        return self._D[key]


def build_D(setup, tw, o, q):
    """D_tw[o](q) = (1/L) sum_j e^{iqj} T_tw^j o_0 T_e^{-j} as a sparse N x N matrix (columns = source configurations)."""
    S, L, N = setup.S, setup.L, setup.S.N
    cx = setup.ctx[tw]
    c = S.confs
    R, C, V = [], [], []
    for j in range(L):
        m = setup.inv_tpow(j)                  # T_e^{-j}|n> = |m[n]>
        txj = cx.tpow(j)
        ph = np.exp(1j * q * j) / L
        s0 = c[m, 0].astype(np.int64)
        terms = []
        if o == 'one':
            terms.append((m, np.ones(N)))
        elif o == 'A':
            for d, sg in ((1, 1.0), (2, -1.0)):   # X|a> = |a+1>, X^T|a> = |a-1>
                terms.append((m + (((s0 + d) % 3) - s0) * S.pw[0], np.full(N, sg)))
        elif o == 'Zd':                          # Z^dag = diag(1, xi^2, xi) = xi^{-s}
            terms.append((m, np.exp(-2j * np.pi * s0 / 3)))
        else:
            raise ValueError(o)
        for r, cf in terms:
            R.append(txj[r])
            C.append(S.idx)
            V.append(ph * cf)
    return sp.csr_matrix((np.concatenate(V).astype(complex), (np.concatenate(R), np.concatenate(C))), shape=(N, N))


def site0_operator(setup, o):
    """o_0 as a sparse matrix on 3^L."""
    S, N = setup.S, setup.S.N
    c = S.confs
    s0 = c[:, 0].astype(np.int64)
    if o == 'one':
        return sp.identity(N, format='csr', dtype=complex)
    if o == 'A':
        R = [S.idx + (((s0 + d) % 3) - s0) * S.pw[0] for d in (1, 2)]
        return sp.csr_matrix((np.concatenate([np.ones(N), -np.ones(N)]).astype(complex),
                              (np.concatenate(R), np.concatenate([S.idx, S.idx]))), shape=(N, N))
    return sp.diags(np.exp(-2j * np.pi * s0 / 3)).tocsr()


def sector_projector(setup, name):
    """Projector onto a sector of H_e (e1 esgn e2 e2b) or of H_T/H_C (tp tm c1 cxi cxi2), as a sparse matrix."""
    N = setup.S.N
    if name in ('e1', 'esgn'):
        P = sum((1 if name == 'e1' else SIGN[g]) * setup.Umat(g) for g in GNAMES) / 6.0
    elif name in ('e2', 'e2b', 'c1', 'cxi', 'cxi2'):
        s = {'e2': 1, 'e2b': 2, 'c1': 0, 'cxi': 1, 'cxi2': 2}[name]
        UC = setup.Umat('C')
        P = (sum(XI ** (-s * m) * (UC ** m if m else sp.identity(N, format='csr')) for m in range(3))) / 3.0
    elif name in ('tp', 'tm'):
        P = (sp.identity(N, format='csr') + (1 if name == 'tp' else -1) * setup.Umat('T')) / 2.0
    else:
        raise ValueError(name)
    return sp.csr_matrix(P)


# ------------------------------------------------------------------------------------------------
class Blk:
    """One orthonormal (sub-)block: basis B (N x d), spectrum, central window of eigenvectors (conj = stored for -k)."""

    def __init__(self, sector, n, key, B, ev, lo, hi, Vw, conj=False, t_eigh=0.0):
        self.sector, self.n, self.key = sector, n, key
        self.B, self.ev, self.lo, self.hi, self.Vw, self.conj = B, ev, lo, hi, Vw, conj
        self.d = B.shape[1]
        self.t_eigh = t_eigh

    def Vwin(self):
        return np.conj(self.Vw) if self.conj else self.Vw

    def Ewin(self):
        return self.ev[self.lo:self.hi]

    def dbar(self):
        w = self.Ewin()
        return float((w[-1] - w[0]) / (len(w) - 1)) if len(w) > 1 else float('nan')


def eig_sub(Hb, frac):
    Hd, ierr = CH._hermitize(Hb)
    t0 = time.time()
    ev, V = sla.eigh(Hd, driver='evd', overwrite_a=True)
    d = len(ev)
    lo, hi = int(d * frac), int(d * (1 - frac))
    return dict(ev=ev, lo=lo, hi=hi, Vw=np.ascontiguousarray(V[:, lo:hi]), herm_err=float(ierr), t_eigh=time.time() - t0)


def _eigcheck(setup, tw, B, k):
    ctx = setup.ctx[tw]
    return float(abs(ctx.pmat(ctx.tm) @ B - np.exp(1j * k) * B).max()) if B.shape[1] else 0.0


def _same(A, Bm):
    X = (A - Bm).tocsr()
    return float(abs(X.data).max()) if X.nnz else 0.0


class Sources:
    """Blocks of H_e (e1, esgn, e2, e2b) at momenta m = 0..L-1 (k = 2 pi m / L), sub-blocks by reflection parity at k = 0, pi.
    Master momenta n = 0..L//2 are diagonalized, m > L/2 are derived from L-m by complex conjugation:
    e1, esgn: conj(B).  e2(-k) = U(T) conj(B_e2(k)), e2b(-k) = conj(B_e2(k)), eigenvectors conj(V).
    masters=None builds everything, otherwise only the listed master momenta (and their derived partners)."""

    def __init__(self, setup, frac=FRAC, masters=None, log=None):
        self.setup, self.frac, self.log = setup, frac, log
        L = setup.L
        self.by_m = {m: {s: [] for s in ESRC} for m in range(L)}
        self.checks = {}
        self.t_eigh = 0.0
        self.built = set()
        self.full = masters is None
        self.ensure(range(L // 2 + 1) if masters is None else masters)
        if self.full:
            tot = sum(b.d for m in range(L) for s in ESRC for b in self.by_m[m][s])
            assert tot == setup.S.N, 'source dims %d != %d' % (tot, setup.S.N)
            self.checks['total_dim'] = tot

    def ensure(self, masters):
        for n in masters:
            if n not in self.built:
                self._build(n)

    def drop(self, keep):
        L = self.setup.L
        for n in list(self.built):
            if n not in keep:
                for m in {n, (L - n) % L}:
                    self.by_m[m] = {s: [] for s in ESRC}
                self.built.discard(n)

    def _build(self, n):
        setup, frac = self.setup, self.frac
        L = setup.L
        ctx = setup.ctx['e']
        ck = self.checks
        UC = setup.Umat('C')
        groups = CH.sector_blocks(ctx, n, {'P': setup.P})
        k = momentum('e1', n, L)
        for key, secs in groups.items():
            for s in ('e1', 'esgn', 'e2'):
                if s not in secs:
                    continue
                b = secs[s]
                e = eig_sub(b['Hb'], frac)
                self.t_eigh += e['t_eigh']
                blk = Blk(s, n, key, b['B'], e['ev'], e['lo'], e['hi'], e['Vw'], t_eigh=e['t_eigh'])
                self.by_m[n][s].append(blk)
                ck['herm'] = max(ck.get('herm', 0.0), e['herm_err'])
                ck['T_eig'] = max(ck.get('T_eig', 0.0), _eigcheck(setup, 'e', b['B'], k))
                if s == 'e2':
                    B2b = (setup.P @ b['B']).tocsc()
                    self.by_m[n]['e2b'].append(Blk('e2b', n, key, B2b, e['ev'], e['lo'], e['hi'], e['Vw']))
                    ck['T_eig'] = max(ck.get('T_eig', 0.0), _eigcheck(setup, 'e', B2b, k))
                    ck['UC_eig'] = max(ck.get('UC_eig', 0.0), float(abs(UC @ b['B'] - XI * b['B']).max()),
                                       float(abs(UC @ B2b - XI ** 2 * B2b).max()))
        n2 = (L - n) % L
        if n2 != n:
            k2 = 2 * np.pi * n2 / L
            for blk in list(self.by_m[n]['e1']) + list(self.by_m[n]['esgn']) + list(self.by_m[n]['e2']):
                s = blk.sector
                if s in ('e1', 'esgn'):
                    new = [(s, blk.B.conj().tocsc())]
                else:
                    new = [('e2', (setup.P @ blk.B.conj()).tocsc()), ('e2b', blk.B.conj().tocsc())]
                for sec2, B2 in new:
                    nb = Blk(sec2, n2, blk.key, B2, blk.ev, blk.lo, blk.hi, blk.Vw, conj=True)
                    self.by_m[n2][sec2].append(nb)
                    ck['T_eig_derived'] = max(ck.get('T_eig_derived', 0.0), _eigcheck(setup, 'e', B2, k2))
                    if sec2 in ('e2', 'e2b'):
                        ph = XI if sec2 == 'e2' else XI ** 2
                        ck['UC_eig'] = max(ck.get('UC_eig', 0.0), float(abs(UC @ B2 - ph * B2).max()))
                    V = nb.Vwin()[:, :2]
                    if V.shape[1]:
                        v = B2 @ V
                        r = ctx.H @ v - v * nb.Ewin()[:V.shape[1]][None, :]
                        ck['eig_resid_derived'] = max(ck.get('eig_resid_derived', 0.0), float(abs(r).max()))
        self.built.add(n)

    def dim(self, m, s):
        return sum(b.d for b in self.by_m[m][s])


def needed_masters(L, sector, n):
    """Master source momenta needed by the target block (sector, n) and its conjugate partner."""
    ms = set()
    psec, pn = partner(sector, n, L)
    for (s, nn) in ((sector, n), (psec, pn)):
        kp = lib.momentum(s, nn, L)
        mf = ((kp + q_of(s, L)) % (2 * np.pi)) * L / (2 * np.pi)
        m = int(round(mf)) % L
        ms.add(min(m, (L - m) % L))
    return ms


def group_of(L, sector, n):
    s, nn = sector, n
    kp = lib.momentum(s, nn, L)
    m = int(round(((kp + q_of(s, L)) % (2 * np.pi)) * L / (2 * np.pi))) % L
    return min(m, (L - m) % L)


def target_blocks(setup, sector, n, frac):
    """Master target block: library basis + parity split + eigh.  Returns (list of Blk, checks)."""
    ctx = setup.ctx[TWIST_OF[sector]]
    B, k, err = build_block(ctx, sector, n)
    Hb = _clean(B.conj().T @ ctx.H @ B)
    out = []
    for sub in parity_split(ctx, B, Hb):
        Bk = to_real_if_possible(sub['B']).tocsc()
        Hk = to_real_if_possible(sub['Hb'])
        if Bk.shape[1] == 0:
            continue
        e = eig_sub(Hk, frac)
        out.append(Blk(sector, n, '_'.join(sub['labels']), Bk, e['ev'], e['lo'], e['hi'], e['Vw'], t_eigh=e['t_eigh']))
    return out, dict(basis_err=err, k=float(k))


def derive_target(setup, blks, sector2, n2):
    """Block at momentum -k by complex conjugation (H_x real)."""
    return [Blk(sector2, n2, b.key, b.B.conj().tocsc(), b.ev, b.lo, b.hi, b.Vw, conj=True) for b in blks]


# ------------------------------------------------------------------------------------------------
class Acc:
    def __init__(self):
        self.cnt = np.zeros(NBIN, np.int64)
        self.s1 = np.zeros(NBIN)
        self.s2 = np.zeros(NBIN)
        self.out = np.zeros(2, np.int64)
        self.small = np.zeros(3)
        self.pairs = []        # rows: m, n_target, fro2, d_a, d_b, sum_d_a_d_b over nonzero sub-pairs, maxentry(zero sub-pairs)
        self.maxzero = 0.0
        self.nstat = 0

    def arrays(self, pre):
        P = np.array(self.pairs, dtype=float).reshape(-1, 7)
        return {pre + 'cnt': self.cnt, pre + 's1': self.s1, pre + 's2': self.s2, pre + 'out': self.out,
                pre + 'small': self.small, pre + 'pairs': P, pre + 'maxzero': np.array(self.maxzero),
                pre + 'nstat': np.array(self.nstat)}


def pair_matrix(OBa, Bb, da):
    """Sparse chunks of M = Bb^dag OBa; returns chunks, fro2, max |entry|."""
    Bbh = Bb.conj().T.tocsr()
    chunks, fro2, mx = [], 0.0, 0.0
    for c0 in range(0, da, CHUNK):
        Mc = (Bbh @ OBa[:, c0:c0 + CHUNK]).tocsr()
        if Mc.nnz:
            a = np.abs(Mc.data)
            fro2 += float((a ** 2).sum())
            mx = max(mx, float(a.max()))
        chunks.append((c0, Mc))
    return chunks, fro2, mx


def omega_matrix(chunks, Va, Vb, db):
    X = np.zeros((db, Va.shape[1]), dtype=np.result_type(Va.dtype, Vb.dtype, np.complex128))
    for c0, Mc in chunks:
        if Mc.nnz:
            X += Mc @ Va[c0:c0 + Mc.shape[1]]
    return Vb.conj().T @ X


def run_target(setup, srcs, tblks, sector, n, acc, ops=None, stats=True, expected=EXPECTED, mats=None):
    """All (op, a) channels into the target block list tblks (sub-blocks of (sector, n)) from the sources at k = k' + q_b."""
    L = setup.L
    kp = lib.momentum(sector, n, L)
    q = q_of(sector, L)
    ksrc = (kp + q) % (2 * np.pi)
    mf = ksrc * L / (2 * np.pi)
    m = int(round(mf)) % L
    assert abs(mf - round(mf)) < 1e-9, 'source momentum not on the grid'
    tw = TWIST_OF[sector]
    db_full = sum(b.d for b in tblks)
    for op in (ops or OPS):
        if OPS[op][0] != tw:
            continue
        D = setup.D(op, q)
        for a in ESRC:
            sblks = srcs.by_m[m][a]
            if not sblks:
                continue
            da_full = srcs.dim(m, a)
            ch = acc.setdefault((op, a, sector), Acc())
            fro2_tot, mx_zero, ddnz = 0.0, 0.0, 0.0
            expect = (a, sector) in expected[op]
            for sb in sblks:
                OBa = (D @ sb.B).tocsc()
                for tb in tblks:
                    chunks, fro2, mx = pair_matrix(OBa, tb.B, sb.d)
                    if mx < THR:
                        mx_zero = max(mx_zero, mx)
                        continue
                    fro2_tot += fro2
                    ddnz += sb.d * tb.d
                    if expect and stats:
                        Om = omega_matrix(chunks, sb.Vwin(), tb.Vwin(), tb.d)
                        dbs = 0.5 * (sb.dbar() + tb.dbar())
                        st = CH.window_stats(Om, tb.Ewin(), sb.Ewin(), 6 * dbs, False)
                        ch.cnt += st['cnt']
                        ch.s1 += st['s1']
                        ch.s2 += st['s2']
                        ch.out += st['out']
                        ch.small += st['small']
                        ch.nstat += 1
                        del Om
                    elif not expect:
                        mx_zero = max(mx_zero, mx)    # an unexpected nonzero channel: recorded as such
            ch.pairs.append([m, n, fro2_tot, da_full, db_full, ddnz, mx_zero])
            ch.maxzero = max(ch.maxzero, mx_zero)


def process_target(setup, srcs, sector, n, frac=FRAC, stats=True, log=None, expected=EXPECTED):
    """One master target block (+ its complex-conjugate partner): diagonalize, then all channels of all operators."""
    L = setup.L
    t0 = time.time()
    tblks, info = target_blocks(setup, sector, n, frac)
    psec, pn = partner(sector, n, L)
    kp = lib.momentum(sector, n, L)
    t_eigh = sum(b.t_eigh for b in tblks)
    acc = {}
    run_target(setup, srcs, tblks, sector, n, acc, stats=stats, expected=expected)
    chk = dict(T_eig=_eigcheck(setup, TWIST_OF[sector], tblks[0].B if len(tblks) == 1 else sp.hstack([b.B for b in tblks]).tocsc(), kp))
    dims = {'%s_n%d' % (sector, n): int(sum(b.d for b in tblks))}
    if (psec, pn) != (sector, n):
        pb = derive_target(setup, tblks, psec, pn)
        kpp = lib.momentum(psec, pn, L)
        Bp = pb[0].B if len(pb) == 1 else sp.hstack([b.B for b in pb]).tocsc()
        chk['T_eig_partner'] = _eigcheck(setup, TWIST_OF[sector], Bp, kpp)
        assert abs(((kpp + kp + np.pi) % (2 * np.pi)) - np.pi) < 1e-9, 'partner momentum is not -k'
        ctx = setup.ctx[TWIST_OF[sector]]
        if stats and pb[0].Vwin().shape[1]:
            nv = min(2, pb[0].Vwin().shape[1])
            v = pb[0].B @ pb[0].Vwin()[:, :nv]
            chk['eig_resid_partner'] = float(abs(ctx.H @ v - v * pb[0].Ewin()[:nv][None, :]).max())
        run_target(setup, srcs, pb, psec, pn, acc, stats=stats, expected=expected)
        dims['%s_n%d' % (psec, pn)] = int(sum(b.d for b in pb))
    arrs = {}
    for (op, a, b), ch in acc.items():
        arrs.update(ch.arrays('%s|%s>%s/' % (op, a, b)))
    meta = dict(sector=sector, n=n, partner=[psec, pn], dims=dims, nsub=len(tblks), t_eigh=t_eigh,
                t_total=time.time() - t0, rss_gb=maxrss_gb(), checks=chk, basis_err=info['basis_err'])
    if log:
        log('target %s n=%d (partner %s n=%d): dims %s, subblocks %d, eigh %.1fs, total %.1fs, rss %.2f GB' % (
            sector, n, psec, pn, dims, len(tblks), t_eigh, meta['t_total'], meta['rss_gb']))
    return arrs, meta


# ------------------------------------------------------------------------------------------------
def part_path(partdir, L, sector, n):
    return os.path.join(partdir, 'L%d' % L, 'disorder_%s_n%d.npz' % (sector, n))


def save_part(path, arrs, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = dict(arrs)
    d['__info'] = np.array(json.dumps(meta, default=float))
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)


def pool(parts):
    """Sum channel accumulators over parts.  parts = list of (arrays, meta)."""
    pooled = {}
    for arrs, _ in parts:
        for k, v in arrs.items():
            if k.endswith('/pairs'):
                pooled[k] = np.concatenate([pooled[k], v]) if k in pooled else v
            elif k.endswith('/maxzero'):
                pooled[k] = np.maximum(pooled[k], v) if k in pooled else v
            else:
                pooled[k] = pooled[k] + v if k in pooled else v.copy()
    return pooled


def proj_norms(setup, L):
    """||P_b D(q_b)||_F^2 for every operator and target sector (independent of any block construction)."""
    out = {}
    for op, (tw, o) in OPS.items():
        for b in TARGETS[tw]:
            D = setup.D(op, q_of(b, L))
            X = (sector_projector(setup, b) @ D).tocsr()
            out['%s|%s' % (op, b)] = float((np.abs(X.data) ** 2).sum())
    return out


def summarize(L, parts, setup=None):
    pooled = pool(parts)
    metas = [m for _, m in parts]
    S = dict(L=L, model='H = sum d(s_i,s_i+1)+d(s_i,s_i+2)+X+X^T, three seams (e, T, C)')
    S['theta_b'] = {b: [float(THETA[b].real), float(THETA[b].imag)] for b in THETA}
    S['q_b_times_L'] = {b: float(-THETA_ARG[b]) for b in THETA}
    S['momentum_rule'] = "k' = k - q_b"
    names = sorted(set(k.split('/')[0] for k in pooled))
    chans, forbidden, nonzero = {}, {}, {}
    fro_sum = {}
    for nm in names:
        op, ab = nm.split('|')
        a, b = ab.split('>')
        pr = pooled[nm + '/pairs']
        fro2 = float(pr[:, 2].sum())
        dd = float((pr[:, 3] * pr[:, 4]).sum())
        ddnz = float(pr[:, 5].sum())
        fro_sum['%s|%s' % (op, b)] = fro_sum.get('%s|%s' % (op, b), 0.0) + fro2
        kap = fro2 / dd if dd else 0.0
        if (a, b) not in EXPECTED[op]:
            forbidden[nm] = dict(fro2=fro2, max_entry=float(pooled[nm + '/maxzero']))
            continue
        e = dict(fro2=fro2, kappa=kap, kappa_nz=fro2 / ddnz if ddnz else None, n_blockpairs=int(len(pr)),
                 n_subpairs_nonzero=int(pooled[nm + '/nstat']))
        sm = pooled[nm + '/small']
        if sm[0] > 0:
            e.update(small_n=float(sm[0]), mean_abs=float(sm[1] / sm[0]), mean_sq=float(sm[2] / sm[0]))
            e['Gamma'] = e['mean_sq'] / e['mean_abs'] ** 2
            e['msq_over_kappa'] = e['mean_sq'] / kap if kap > 0 else None
            e['msq_over_kappa_nz'] = e['mean_sq'] / e['kappa_nz'] if e['kappa_nz'] else None
        # per momentum pair kappa
        e['kappa_by_k'] = {str(int(r[0])): float(r[2] / (r[3] * r[4])) for r in pr}
        chans[nm] = e
        if kap > 1e-12:
            nonzero.setdefault(op, []).append('%s>%s' % (a, b))
    S['nonzero_channels'] = nonzero
    S['forbidden_channels'] = forbidden
    S['max_entry_forbidden'] = max([v['max_entry'] for v in forbidden.values()] + [0.0])
    # reference normalisation
    for op, (ra, rb) in REFCHAN.items():
        ref = chans.get('%s|%s>%s' % (op, ra, rb))
        for (a, b) in EXPECTED[op]:
            e = chans.get('%s|%s>%s' % (op, a, b))
            if e and ref and e.get('msq_over_kappa_nz') and ref.get('msq_over_kappa_nz'):
                e['Q'] = e['msq_over_kappa_nz'] / ref['msq_over_kappa_nz']
                e['Q_brief_kappa'] = e['msq_over_kappa'] / ref['msq_over_kappa']
                e['Q_ref'] = '%s %s>%s' % (op, ra, rb)
    # matched-omega comparison: binned mean|M|^2 / kappa_nz, ratio to the reference channel
    ibins = [int(np.digitize(w, EDGES) - 1) for w in OMEGAS]
    S['omega_bins'] = [[float(EDGES[i]), float(EDGES[i + 1])] for i in ibins]
    for nm, e in chans.items():
        op = nm.split('|')[0]
        ra, rb = REFCHAN[op]
        cnt, s2 = pooled[nm + '/cnt'], pooled[nm + '/s2']
        kn = e['kappa_nz']
        e['bin_cnt'] = [int(cnt[i]) for i in ibins]
        e['bin_msq_over_kappa_nz'] = [float(s2[i] / cnt[i] / kn) if cnt[i] else None for i in ibins]
        rn = '%s|%s>%s' % (op, ra, rb)
        if rn in chans and rn != nm:
            rc, rs = pooled[rn + '/cnt'], pooled[rn + '/s2']
            rk = chans[rn]['kappa_nz']
            e['ratio_to_ref_by_omega'] = [float((s2[i] / cnt[i] / kn) / (rs[i] / rc[i] / rk)) if cnt[i] and rc[i] else None for i in ibins]
    S['channels'] = chans
    S['dims'] = {k: v for m in metas for k, v in m['dims'].items()}
    S['block_checks_max'] = {}
    for m in metas:
        for k, v in m['checks'].items():
            S['block_checks_max'][k] = max(S['block_checks_max'].get(k, 0.0), v)
        S['block_checks_max']['basis_err'] = max(S['block_checks_max'].get('basis_err', 0.0),
                                                 max(m['basis_err'].values()) if m['basis_err'] else 0.0)
    S['wall_s'] = dict(sum_tasks=sum(m['t_total'] for m in metas), eigh_targets=sum(m['t_eigh'] for m in metas))
    S['peak_rss_gb'] = max(m['rss_gb'] for m in metas)
    if setup is not None:
        pn = proj_norms(setup, L)
        S['completeness'] = {k: dict(sum_blocks=fro_sum.get(k, 0.0), proj_norm2=pn[k],
                                     rel_err=abs(fro_sum.get(k, 0.0) - pn[k]) / pn[k]) for k in pn}
    return S, pooled


def merge(L, partdir, setup=None, extra=None):
    parts = []
    for (s, n) in target_tasks(L):
        p = part_path(partdir, L, s, n)
        if not os.path.exists(p):
            print('missing part', p)
            continue
        z = np.load(p)
        meta = json.loads(str(z['__info']))
        parts.append(({k: z[k] for k in z.files if k != '__info'}, meta))
    setup = setup or Setup(L)
    S, pooled = summarize(L, parts, setup)
    if extra:
        S.update(extra)
    out = dict(pooled)
    out['__edges'] = EDGES
    out['__info'] = np.array(json.dumps([m for _, m in parts], default=float))
    os.makedirs(os.path.join(ROOT, 'data_disorder'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'data_disorder', 'L%d.npz' % L), **out)
    with open(os.path.join(ROOT, 'results', 'disorder_L%d.json' % L), 'w') as f:
        json.dump(S, f, indent=1, default=float)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('L', type=int)
    ap.add_argument('--task-id', type=int, default=None)
    ap.add_argument('--group', type=int, default=None, help='all tasks whose primary source momentum master is this n (parallel job)')
    ap.add_argument('--count', action='store_true')
    ap.add_argument('--count-groups', action='store_true')
    ap.add_argument('--merge-only', action='store_true')
    ap.add_argument('--partdir', default=os.path.join(ROOT, 'parts_disorder'))
    a = ap.parse_args()
    L = a.L
    tl = target_tasks(L)
    if a.count:
        print(len(tl))
        return
    if a.count_groups:
        print(' '.join(str(g) for g in sorted(set(group_of(L, *t) for t in tl))))
        return
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    logf = open(os.path.join(ROOT, 'logs', 'disorder_L%d%s.log' % (L, '' if a.task_id is None else '_task%d' % a.task_id)), 'a')

    def log(msg):
        line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    t0 = time.time()
    setup = Setup(L)
    if a.merge_only:
        S = merge(L, a.partdir, setup)
        log('merged')
        return
    if a.task_id is not None:
        tl = [tl[a.task_id]]
    if a.group is not None:
        tl = [t for t in tl if group_of(L, *t) == a.group]
    partial = a.task_id is not None or a.group is not None
    log('start disorder L=%d tasks=%s' % (L, tl))
    todo = [t for t in tl if not os.path.exists(part_path(a.partdir, L, *t))]
    srcs = None
    if todo and not partial:
        srcs = Sources(setup, FRAC, None, log)
        log('sources built: eigh %.1fs, checks %s, elapsed %.0fs, rss %.2f GB' % (srcs.t_eigh, srcs.checks, time.time() - t0, maxrss_gb()))
    elif todo:
        srcs = Sources(setup, FRAC, set(), log)
    for i, (s, n) in enumerate(tl):
        p = part_path(a.partdir, L, s, n)
        if os.path.exists(p):
            log('skip existing %s n=%d' % (s, n))
            continue
        if partial:
            need = needed_masters(L, s, n)
            keep = set(need)
            for (s2, n2) in tl[i + 1:]:
                keep |= needed_masters(L, s2, n2)
            srcs.drop(keep)
            t1 = time.time()
            srcs.ensure(need)
            log('sources for masters %s ready (%.0fs), rss %.2f GB' % (sorted(need), time.time() - t1, maxrss_gb()))
        arrs, meta = process_target(setup, srcs, s, n, FRAC, log=log)
        save_part(p, arrs, meta)
        log('saved %s (elapsed %.0fs)' % (p, time.time() - t0))
    if not partial:
        extra = dict(source_checks=srcs.checks if srcs else None, wall_total_s=time.time() - t0)
        S = merge(L, a.partdir, setup, extra)
        log('merged; total %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
