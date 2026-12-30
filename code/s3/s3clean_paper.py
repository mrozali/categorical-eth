"""Analysis, tables and figures for the S3 section of the categorical-ETH paper.

One command regenerates everything from the stored ED data (no diagonalization):

    python s3clean_paper.py [--nboot 400] [--no-figs]

Inputs : DATA_DIR/s3/blocks/L{8..12}/{sector}.npz, DATA_DIR/s3/results/L{L}_summary.json, DATA_DIR/s3/results/charged_L{L}.json
Outputs: OUT_DIR/s3c_*.pdf, OUT_DIR/s3c_tables/tab_*.tex (rows only), OUT_DIR/s3_paper_numbers.json

Conventions
 * Entropy S = ln rho(E_c) of the FULL symmetry sector (all momenta and parities, eigenvalues weighted by the
   k <-> -k multiplicity), Gaussian fit to the pooled spectrum evaluated at the weighted median E_c (primary),
   cross-checked with a binned estimate.  Block-entropy version: S_blk = S - ln L (one of L momentum blocks).
 * Gamma = mean|O|^2 / (mean|O|)^2 in NARROW windows: central 10% of each block by index, pairs with
   |omega| < 6 x (local mean spacing of that window), |O| normalised by the block's own rms before pooling.
   Errors: bootstrap over batches of 8 consecutive levels, pooled over the blocks of a sector.
 * Sigma_d: detrended diagonal fluctuation sqrt(mean (O_{n+1,n+1}-O_{nn})^2 / 2), central 20% of each block
   (variance ratio Sigma_d^2/Sigma_od^2 in the narrow 10% windows).
 * Entropy exponent p: ln RMS(O_mn) = c - p S at fixed |omega| windows of the stored log bins (central 50% pairs).
 * Names: e1 -> (e,1), esgn -> (e,sgn), e2 -> (e,2), tp -> (t,+), tm -> (t,-), c1 -> (c,1), cxi -> (c,xi).
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR  # noqa: E402
FIGDIR = str(OUT_DIR)
TABDIR = os.path.join(str(OUT_DIR), 's3c_tables')
RESDIR = os.path.join(str(DATA_DIR), 's3', 'results')   # stored results (read)
NUMDIR = str(OUT_DIR)                                                  # the regenerated s3_paper_numbers.json goes here

SECTORS = ['e1', 'esgn', 'e2', 'tp', 'tm', 'c1', 'cxi']
SNAME = {'e1': r'$(e,1)$', 'esgn': r'$(e,\mathrm{sgn})$', 'e2': r'$(e,2)$', 'tp': r'$(t,+)$',
         'tm': r'$(t,-)$', 'c1': r'$(c,1)$', 'cxi': r'$(c,\xi)$'}
SLAB = {'e1': r'$(e,1)$', 'esgn': r'$(e,\mathrm{sgn})$', 'e2': r'$(e,2)$', 'tp': r'$(t,+)$',
        'tm': r'$(t,-)$', 'c1': r'$(c,1)$', 'cxi': r'$(c,\xi)$'}
COLORS = {'e1': '#0072B2', 'esgn': '#56B4E9', 'e2': '#009E73', 'tp': '#D55E00', 'tm': '#E69F00',
          'c1': '#CC79A7', 'cxi': '#6A3D9A'}
MARK = {'e1': 'o', 'esgn': 's', 'e2': '^', 'tp': 'v', 'tm': 'D', 'c1': 'P', 'cxi': 'X'}
OBS = ['bond', 'field', 'three']
OLAB = {'bond': r'$O_{\rm bond}$', 'field': r'$O_{\rm field}$', 'three': r'$O_{\rm three}$'}
LS = list(range(8, 13))
GOE_R = 0.5307
PI2 = np.pi / 2
NBIN = 40
EDGES = np.logspace(-3, np.log10(20.0), NBIN + 1)
CEN = np.sqrt(EDGES[1:] * EDGES[:-1])
# omega windows (bin index ranges [a,b)) for the entropy exponent
OMWIN = {'primary': (18, 22), 'low': (14, 18), 'high': (24, 28)}
BATCH = 8


# ---------------------------------------------------------------------------------------------- helpers
def fmt_pm(v, e, nd_default=None):
    """value(err) in physics notation, e.g. 0.497(8)."""
    if v is None or not np.isfinite(v):
        return '--'
    if e is None or not np.isfinite(e) or e <= 0:
        return '$%.3f$' % v
    ex = int(np.floor(np.log10(e)))
    lead = int(round(e / 10 ** ex))
    nd = -ex + (1 if lead < 3 else 0)
    nd = max(nd, 0)
    err_int = int(round(e * 10 ** nd))
    return '$%.*f(%d)$' % (nd, v, err_int)


def fmt_sci(v, nd=2):
    if v is None or not np.isfinite(v):
        return '--'
    if v == 0:
        return '$0$'
    ex = int(np.floor(np.log10(abs(v))))
    man = v / 10 ** ex
    if -2 <= ex <= 2:
        return '$%.*g$' % (nd + 1, v) if abs(v) >= 1 else '$%.*f$' % (max(nd - ex, 0), v)
    return r'$%.*f\times10^{%d}$' % (nd, man, ex)


def fmt_f(v, nd=3):
    if v is None or not np.isfinite(v):
        return '--'
    return '$%.*f$' % (nd, v)


def write_table(name, header_comment, rows):
    os.makedirs(TABDIR, exist_ok=True)
    with open(os.path.join(TABDIR, name + '.tex'), 'w') as f:
        for c in header_comment:
            f.write('%% %s\n' % c)
        for r in rows:
            f.write(' & '.join(r) + r' \\' + '\n')


def ols(x, y):
    """OLS slope, intercept, residual-based slope error (None if fewer than 3 points)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    xm = x.mean()
    sxx = ((x - xm) ** 2).sum()
    sl = ((x - xm) * (y - y.mean())).sum() / sxx
    ic = y.mean() - sl * xm
    err = None
    if n > 2:
        res = ((y - (sl * x + ic)) ** 2).sum()
        err = float(np.sqrt(res / (n - 2) / sxx))
    return float(sl), float(ic), err


def slope_fit(x, y, sy):
    """OLS slope with error = max(residual error, propagated statistical error)."""
    x = np.asarray(x, float)
    sy = np.asarray(sy, float)
    sl, ic, e_res = ols(x, y)
    xm = x.mean()
    sxx = ((x - xm) ** 2).sum()
    e_stat = float(np.sqrt((((x - xm) / sxx) ** 2 * sy ** 2).sum()))
    err = max(e_stat, e_res if e_res is not None else 0.0)
    return dict(slope=sl, err=err, err_stat=e_stat, err_resid=e_res)


# ---------------------------------------------------------------------------------------------- loading
def load_neutral(L):
    out = {}
    for s in SECTORS:
        z = np.load(os.path.join(DATA_DIR, 's3', 'blocks', 'L%d' % L, '%s.npz' % s))
        metas = json.loads(str(z['__meta']))
        blks = []
        for m in metas:
            i = m['id']
            b = dict(id=i, d=int(m['dim']), mult=int(m['mult']), k=m['k'], n=m['n'], parity=m['parity'],
                     ev=z[i + '__evals'], r=m['mean_r'], n_ratios=m['n_ratios'])
            if i + '__win_lo' in z.files:
                b['lo'] = int(z[i + '__win_lo'])
                b['hi'] = int(z[i + '__win_hi'])
            b['diag'] = {o: z[i + '__diag_' + o] for o in OBS if i + '__diag_' + o in z.files}
            b['off'] = {o: z[i + '__off_' + o] for o in OBS if i + '__off_' + o in z.files}
            if i + '__bins_cnt' in z.files:
                b['cnt'] = z[i + '__bins_cnt']
                b['s2'] = {o: z[i + '__bins_s2_' + o] for o in OBS}
                b['s1'] = {o: z[i + '__bins_s1_' + o] for o in OBS}
                b['sd2'] = {o: float(z[i + '__sigma_d2_' + o]) for o in OBS}
                b['sod2'] = {o: float(z[i + '__sigma_od2_' + o]) for o in OBS}
            blks.append(b)
        out[s] = blks
    return out


# ---------------------------------------------------------------------------------------------- entropy
def sector_entropy(blks, L):
    E = np.concatenate([b['ev'] for b in blks])
    w = np.concatenate([np.full(b['d'], float(b['mult'])) for b in blks])
    D = w.sum()
    mu = (w * E).sum() / D
    sg = np.sqrt((w * (E - mu) ** 2).sum() / D)
    o = np.argsort(E)
    cw = np.cumsum(w[o])
    Ec = float(E[o][np.searchsorted(cw, D / 2)])
    rho_g = D / (np.sqrt(2 * np.pi) * sg) * np.exp(-(Ec - mu) ** 2 / (2 * sg ** 2))
    h = 0.2 * sg
    rho_b = w[np.abs(E - Ec) < h].sum() / (2 * h)
    # one generic momentum block (k != 0, pi), Gaussian estimate from its own spectrum
    bb = max(blks, key=lambda b: b['d'])      # largest block = a generic momentum block
    e = bb['ev']
    rho_blk = len(e) / (np.sqrt(2 * np.pi) * e.std()) * np.exp(-(np.median(e) - e.mean()) ** 2 / (2 * e.var()))
    return dict(D=float(D), mu=float(mu), sigma=float(sg), Ec=Ec, S=float(np.log(rho_g)),
                S_binned=float(np.log(rho_b)), S_blk=float(np.log(rho_g) - np.log(L)),
                S_largest_block_gauss=float(np.log(rho_blk)), d_largest_generic=int(bb['d']))


# ---------------------------------------------------------------------------------------------- r statistics
def ratios(ev, frac=0.8):
    ev = np.sort(ev)
    n = len(ev)
    ev = ev[int(n * (1 - frac) / 2): int(n * (1 + frac) / 2)]
    g = np.diff(ev)
    if len(g) < 2:
        return np.array([])
    return np.minimum(g[1:], g[:-1]) / np.maximum(g[1:], g[:-1])


def r_stats(blks):
    num, den, num2 = 0.0, 0.0, 0.0
    allr, allw = [], []
    for b in blks:
        r = ratios(b['ev'])
        if len(r) == 0:
            continue
        num += b['mult'] * r.sum()
        num2 += b['mult'] * (r ** 2).sum()
        den += b['mult'] * len(r)
        allr.append(r)
        allw.append(np.full(len(r), float(b['mult'])))
    r = np.concatenate(allr)
    w = np.concatenate(allw)
    m = num / den
    var = num2 / den - m * m
    n_ind = sum(len(x) for x in allr)       # independent (unweighted) ratios
    return dict(r=float(m), err=float(np.sqrt(var / n_ind)), n_weighted=float(den), n_indep=int(n_ind)), r, w


# ---------------------------------------------------------------------------------------------- diagonal stats
def diag_units(b, o, frac):
    """Per-batch sums for the central `frac` window of block b: [count, sum, sum diff^2, count diffs]."""
    d = b['d']
    a = int(d * (0.5 - frac / 2))
    e = int(d * (0.5 + frac / 2))
    if e - a < 3 or o not in b['diag']:
        return np.zeros((0, 4))
    dg = b['diag'][o][a:e]
    df = (dg[1:] - dg[:-1]) ** 2
    nb = int(np.ceil(len(dg) / BATCH))
    U = np.zeros((nb, 4))
    for k in range(nb):
        s = dg[k * BATCH:(k + 1) * BATCH]
        t = df[k * BATCH:(k + 1) * BATCH]
        U[k] = [len(s), s.sum(), t.sum(), len(t)]
    return U * b['mult']


def diag_sector(blks, o, frac, nboot, rng):
    U = np.concatenate([diag_units(b, o, frac) for b in blks])
    t = U.sum(0)
    mean = t[1] / t[0]
    sd2 = t[2] / (2 * t[3])
    sigma = np.sqrt(sd2)
    # bootstrap over batches
    n = len(U)
    lnb = np.empty(nboot)
    for i in range(nboot):
        tb = U[rng.integers(0, n, n)].sum(0)
        lnb[i] = 0.5 * np.log(tb[2] / (2 * tb[3]))
    return dict(mean=float(mean), sigma_d=float(sigma), ln_sigma_err=float(lnb.std()), n_states=float(t[0]))


# ---------------------------------------------------------------------------------------------- narrow-window stats
def narrow_units(b, o, frac=0.10, cut=6.0):
    """Batch sums for block b in the central `frac` window.  Columns:
    0 C pairs (omega<cut*dbar), 1 S1 norm, 2 S2 norm, 3 S2 raw, 4 Cd diffs, 5 Sd (sum diff^2),
    6 C d=1, 7 S2n d=1, 8 C d=4..6, 9 S2n d=4..6.  Returns (U, rms_b) with normalisation already applied."""
    if 'off' not in b or o not in b['off']:
        return None
    d = b['d']
    a = int(d * (0.5 - frac / 2))
    e = int(d * (0.5 + frac / 2))
    W = e - a
    if W < 4:
        return None
    ev = b['ev']
    dbar = (ev[e - 1] - ev[a]) / (W - 1)
    off = b['off'][o]
    lo = b['lo']
    nb = int(np.ceil(W / BATCH))
    raw = np.zeros((nb, 10))
    n = np.arange(a, e)
    for dd in range(1, 21):
        nn = n[n + dd < e]
        if len(nn) == 0:
            break
        om = ev[nn + dd] - ev[nn]
        val = off[nn - lo, dd - 1].astype(float)
        bi = (nn - a) // BATCH
        sel = om < cut * dbar
        np.add.at(raw[:, 0], bi[sel], 1.0)
        np.add.at(raw[:, 1], bi[sel], val[sel])
        np.add.at(raw[:, 2], bi[sel], val[sel] ** 2)
        if dd == 1:
            np.add.at(raw[:, 6], bi, 1.0)
            np.add.at(raw[:, 7], bi, val ** 2)
        if 4 <= dd <= 6:
            np.add.at(raw[:, 8], bi, 1.0)
            np.add.at(raw[:, 9], bi, val ** 2)
    raw[:, 3] = raw[:, 2]
    dg = b['diag'][o][a:e]
    df = (dg[1:] - dg[:-1]) ** 2
    ni = (n[:-1] - a) // BATCH
    np.add.at(raw[:, 4], ni, 1.0)
    np.add.at(raw[:, 5], ni, df)
    tot = raw[:, 0].sum()
    if tot < 5:
        return None
    rms = np.sqrt(raw[:, 2].sum() / tot)
    U = raw.copy()
    U[:, 1] /= rms
    U[:, 2] /= rms ** 2
    U[:, 7] /= rms ** 2
    U[:, 9] /= rms ** 2
    return U * b['mult']


def narrow_values(t):
    C, S1n, S2n, S2r, Cd, Sd, C1, S21, C46, S246 = t
    gamma = (S2n / C) / (S1n / C) ** 2
    sd2 = Sd / (2 * Cd)
    sod2 = S2r / C
    return gamma, sd2 / sod2, (S21 / C1) / (S246 / C46) if C46 > 0 and C1 > 0 else np.nan, np.sqrt(sd2), np.sqrt(sod2)


def narrow_sector(blks, o, nboot, rng):
    Us = [narrow_units(b, o) for b in blks]
    Us = [u for u in Us if u is not None]
    if not Us:
        return None
    U = np.concatenate(Us)
    t = U.sum(0)
    g, rat, d1, sd, sod = narrow_values(t)
    n = len(U)
    boot = np.empty((nboot, 3))
    for i in range(nboot):
        boot[i] = narrow_values(U[rng.integers(0, n, n)].sum(0))[:3]
    return dict(gamma=float(g), gamma_err=float(boot[:, 0].std()), ratio=float(rat), ratio_err=float(boot[:, 1].std()),
                d1_over_d46=float(d1), d1_err=float(np.nanstd(boot[:, 2])), sigma_d=float(sd), sigma_od=float(sod),
                n_pairs=float(t[0]), n_units=int(n))


# ---------------------------------------------------------------------------------------------- binned
def binned_sector(blks, o):
    cnt = np.zeros(NBIN)
    cnt_u = np.zeros(NBIN)
    s2 = np.zeros(NBIN)
    for b in blks:
        if 'cnt' not in b:
            continue
        cnt += b['mult'] * b['cnt']
        cnt_u += b['cnt']
        s2 += b['mult'] * b['s2'][o]
    return cnt, cnt_u, s2


# ---------------------------------------------------------------------------------------------- charged
def load_charged(L):
    with open(os.path.join(RESDIR, 'charged_L%d.json' % L)) as f:
        return json.load(f)


def merged_msq(e, kap, i0, i1):
    c = np.array(e['bins_cnt'])
    s2 = np.array(e['bins_s2'])
    return s2[i0:i1].sum() / c[i0:i1].sum() / kap, c[i0:i1].sum()


def nearest_bin(om):
    return int(np.argmin(np.abs(np.log(CEN / om))))


# ---------------------------------------------------------------------------------------------- main analysis
def analyse(nboot):
    rng = np.random.default_rng(20261112)
    R = dict(info=dict(date=time.strftime('%Y-%m-%d'), nboot=nboot, batch=BATCH, omega_windows={
        k: [float(EDGES[a]), float(EDGES[b])] for k, (a, b) in OMWIN.items()},
        primary_window_note='bins 18..21 of the 40 log bins 1e-3..20, i.e. 0.086 <= |omega| < 0.232'))
    data = {}
    rdist = {}
    for L in LS:
        t0 = time.time()
        data[L] = load_neutral(L)
        print('loaded L=%d (%.1fs)' % (L, time.time() - t0), flush=True)
    summ = {L: json.load(open(os.path.join(RESDIR, 'L%d_summary.json' % L))) for L in LS}
    S = {}
    out = dict(dims={}, r={}, S={}, diag={}, narrow={}, exponent={}, sigmad_fit={}, exponent_fit={}, compensated={})
    for L in LS:
        for s in SECTORS:
            blks = data[L][s]
            sm = summ[L]['sectors'][s]
            key = '%d|%s' % (L, s)
            D = sum(b['mult'] * b['d'] for b in blks)
            assert D == sm['sector_dim'], (L, s, D, sm['sector_dim'])
            out['dims'][key] = dict(D=int(D), n_blocks=len(blks), largest=max(b['d'] for b in blks),
                                    n_blocks_summary=sm['n_final_blocks'], largest_summary=sm['largest_block'])
            rs, rr, rw = r_stats(blks)
            rs['r_summary'] = sm['r_all']
            out['r'][key] = rs
            if L == 12:
                rdist[s] = (rr, rw)
            S[(L, s)] = sector_entropy(blks, L)
            out['S'][key] = S[(L, s)]
        print('  stats L=%d' % L, flush=True)
    # diagonal, narrow window, binned
    for L in LS:
        for s in SECTORS:
            blks = data[L][s]
            key = '%d|%s' % (L, s)
            out['diag'][key] = {}
            out['narrow'][key] = {}
            out['exponent'][key] = {}
            for o in OBS:
                dd = diag_sector(blks, o, 0.20, nboot, rng)
                # stored sigma_d (central 50%) pooled
                num = sum(b['mult'] * (b['hi'] - b['lo']) * b['sd2'][o] for b in blks if 'sd2' in b)
                den = sum(b['mult'] * (b['hi'] - b['lo']) for b in blks if 'sd2' in b)
                dd['sigma_d_central50_stored'] = float(np.sqrt(num / den))
                out['diag'][key][o] = dd
                out['narrow'][key][o] = narrow_sector(blks, o, nboot, rng)
                cnt, cnt_u, s2 = binned_sector(blks, o)
                ex = {}
                for wn, (a, b_) in OMWIN.items():
                    c = cnt[a:b_].sum()
                    ex[wn] = dict(rms=float(np.sqrt(s2[a:b_].sum() / c)), n_pairs=float(c), n_indep=float(cnt_u[a:b_].sum()))
                out['exponent'][key][o] = ex
        print('  diag/narrow/binned L=%d' % L, flush=True)
    # ---------- fits
    for s in SECTORS:
        for o in OBS:
            fit = {}
            for lr, Ls in (('8-12', LS), ('10-12', [10, 11, 12])):
                xs = np.array([S[(L, s)]['S'] for L in Ls])
                xb = np.array([S[(L, s)]['S_blk'] for L in Ls])
                y = np.array([np.log(out['diag']['%d|%s' % (L, s)][o]['sigma_d']) for L in Ls])
                sy = np.array([out['diag']['%d|%s' % (L, s)][o]['ln_sigma_err'] for L in Ls])
                f = slope_fit(xs, y, sy)
                fb = slope_fit(xb, y, sy)
                fl = slope_fit(np.array(Ls, float), y, sy)
                fit[lr] = dict(minus_slope_vs_S=-f['slope'], err=f['err'], err_stat=f['err_stat'], err_resid=f['err_resid'],
                               minus_slope_vs_Sblk=-fb['slope'], err_blk=fb['err'],
                               shrink_per_site=float(np.exp(fl['slope'])), shrink_err=float(np.exp(fl['slope']) * fl['err']),
                               ln_sigma=y.tolist())
            out['sigmad_fit']['%s|%s' % (o, s)] = fit
            ef = {}
            for wn in OMWIN:
                ef[wn] = {}
                for lr, Ls in (('8-12', LS), ('10-12', [10, 11, 12])):
                    xs = np.array([S[(L, s)]['S'] for L in Ls])
                    xb = np.array([S[(L, s)]['S_blk'] for L in Ls])
                    xbin = np.array([S[(L, s)]['S_binned'] for L in Ls])
                    y = np.array([np.log(out['exponent']['%d|%s' % (L, s)][o][wn]['rms']) for L in Ls])
                    sy = np.array([1.0 / np.sqrt(out['exponent']['%d|%s' % (L, s)][o][wn]['n_indep']) for L in Ls])
                    f = slope_fit(xs, y, sy)
                    fb = slope_fit(xb, y, sy)
                    fbin = slope_fit(xbin, y, sy)
                    ef[wn][lr] = dict(p=-f['slope'], err=f['err'], err_stat=f['err_stat'], err_resid=f['err_resid'],
                                      p_blk=-fb['slope'], err_blk=fb['err'], p_Sbinned=-fbin['slope'])
            out['exponent_fit']['%s|%s' % (o, s)] = ef
            comp = {}
            for L in LS:
                key = '%d|%s' % (L, s)
                comp[str(L)] = float(np.exp(S[(L, s)]['S'] / 2) * out['exponent'][key][o]['primary']['rms'])
            out['compensated']['%s|%s' % (o, s)] = comp
    return data, S, out, rdist, summ


def sector_blindness(out):
    """Spread over sectors (relative) of the compensated primary-window RMS and of the diag means."""
    sp = {}
    for o in OBS:
        for L in LS:
            v = np.array([out['compensated']['%s|%s' % (o, s)][str(L)] for s in SECTORS])
            m = np.array([out['diag']['%d|%s' % (L, s)][o]['mean'] for s in SECTORS])
            sp['%s|L%d' % (o, L)] = dict(comp_rel_spread=float((v.max() - v.min()) / v.mean()),
                                         diag_mean_min=float(m.min()), diag_mean_max=float(m.max()))
    return sp


# ---------------------------------------------------------------------------------------------- tables
def make_tables(out):
    # 1 dims
    rows = []
    for L in LS:
        for s in SECTORS:
            d = out['dims']['%d|%s' % (L, s)]
            rows.append(['$%d$' % L, SNAME[s], '$%d$' % d['D'], '$%d$' % d['n_blocks'], '$%d$' % d['largest']])
    write_table('tab_dims', ['columns: L, sector, full sector dimension, number of final blocks, largest block'], rows)
    # 2 r
    rows = []
    for s in SECTORS:
        row = [SNAME[s]]
        for L in LS:
            r = out['r']['%d|%s' % (L, s)]
            row.append(fmt_pm(r['r'], r['err']))
        rows.append(row)
    rows.append([r'GOE'] + ['$%.4f$' % GOE_R] * len(LS))
    write_table('tab_r', ['columns: sector, mean gap ratio <r> at L=8..12 (all blocks, central 80% of each block, multiplicity weighted); '
                          'error = sd/sqrt(number of ratios), last row GOE value'], rows)
    # 3 diag
    rows = []
    for L in LS:
        for s in SECTORS:
            k = '%d|%s' % (L, s)
            row = ['$%d$' % L, SNAME[s]]
            for o in OBS:
                d = out['diag'][k][o]
                row += [fmt_f(d['mean'], 4), fmt_f(d['sigma_d'] * 1e3, 2)]
            rows.append(row)
    write_table('tab_diag', ['columns: L, sector, then for bond, field, three: central average of diagonal elements (central 20% of each block), '
                             'detrended fluctuation Sigma_d in units of 1e-3'], rows)
    # 4 sigma_d fits
    rows = []
    for o in OBS:
        for s in SECTORS:
            f = out['sigmad_fit']['%s|%s' % (o, s)]
            rows.append([OLAB[o], SNAME[s],
                         fmt_pm(f['8-12']['minus_slope_vs_S'], f['8-12']['err']), fmt_pm(f['10-12']['minus_slope_vs_S'], f['10-12']['err']),
                         fmt_pm(f['8-12']['shrink_per_site'], f['8-12']['shrink_err']), fmt_pm(f['10-12']['shrink_per_site'], f['10-12']['shrink_err'])])
    write_table('tab_sigmad', ['columns: observable, sector, -d ln Sigma_d / dS (ETH 1/2) fitted over L=8-12 and L=10-12, shrink factor '
                               'Sigma_d(L+1)/Sigma_d(L) over L=8-12 and L=10-12 (ETH: 3^{-1/2}=0.577); S = full-sector entropy; '
                               'error = max(statistical, fit residual)'], rows)
    # 5 exponent
    rows = []
    for o in OBS:
        for s in SECTORS:
            f = out['exponent_fit']['%s|%s' % (o, s)]
            row = [OLAB[o], SNAME[s]]
            for wn in ('primary', 'low', 'high'):
                for lr in ('8-12', '10-12'):
                    row.append(fmt_pm(f[wn][lr]['p'], f[wn][lr]['err']))
            rows.append(row)
    write_table('tab_exponent', ['columns: observable, sector, entropy exponent p (ln RMS(O_mn)=const-pS) in windows primary [0.086,0.232), '
                                 'low [0.032,0.086), high [0.38,1.03) of |omega|, each fitted over L=8-12 and L=10-12; '
                                 'S = full-sector entropy; error = max(statistical, fit residual)'], rows)
    # block-entropy comparison
    rows = []
    for s in SECTORS:
        row = [SNAME[s]]
        for o in OBS:
            f = out['exponent_fit']['%s|%s' % (o, s)]['primary']['8-12']
            row += [fmt_pm(f['p'], f['err']), fmt_pm(f['p_blk'], f['err_blk'])]
        rows.append(row)
    write_table('tab_exponent_blockS', ['columns: sector, then for bond, field, three: p vs full-sector S and p vs block entropy S-ln L; '
                                        'primary window, L=8-12'], rows)
    # 6 gamma
    rows = []
    for L in LS:
        for s in SECTORS:
            k = '%d|%s' % (L, s)
            row = ['$%d$' % L, SNAME[s]]
            for o in OBS:
                n = out['narrow'][k][o]
                row.append(fmt_pm(n['gamma'], n['gamma_err']) if n else '--')
            for o in OBS:
                n = out['narrow'][k][o]
                row.append(fmt_pm(n['ratio'], n['ratio_err']) if n else '--')
            rows.append(row)
    write_table('tab_gamma_neutral', ['columns: L, sector, Gamma (bond, field, three), Sigma_d^2/Sigma_od^2 (bond, field, three); narrow windows '
                                      '(central 10% of each block, |omega|<6 local spacings, block-rms normalised); pi/2=1.5708, ratio GOE=2; '
                                      'bootstrap errors'], rows)
    return


def make_charged_tables(ch, out):
    om_t = [0.01, 0.05, 0.2, 1.0]
    ibin = [nearest_bin(o) for o in om_t]
    OPCH = [('Zbar', ['e2>e1', 'e2>esgn', 'e2b>e2']), ('iA', ['e1>esgn', 'e2>e2']),
            ('Obond', ['e2>e2'])]
    REF = {'Zbar': 'Zbar|e2>e1', 'iA': 'iA|e2>e2'}
    OPL = {'Zbar': r'$\bar Z$', 'iA': r'$iA$', 'Obond': r'$O_{\rm bond}$', 'DT': r'$D_T$'}
    ENAME = {'e1': '(e,1)', 'esgn': '(e,sgn)', 'e2': '(e,2)', 'e2b': '(e,2b)'}

    def chl(c):
        a, b = c.split('>')
        return '$%s\\to%s$' % (ENAME[a].replace('sgn', r'\mathrm{sgn}').replace('2b', r"2'"), ENAME[b].replace('sgn', r'\mathrm{sgn}').replace('2b', r"2'"))
    rows = []
    qnum = {}
    for L in LS:
        c = ch[L]['channels']
        for op, lst in OPCH:
            for cn in lst:
                name = '%s|%s' % (op, cn)
                e = c[name]
                row = ['$%d$' % L, OPL[op], chl(cn), fmt_sci(e['kappa'], 3), fmt_f(e['Gamma'], 3)]
                for ib in ibin:
                    if op in REF:
                        ref = c[REF[op]]
                        i0, i1 = max(ib - 1, 0), ib + 2
                        q1, n1 = merged_msq(e, e['kappa'], i0, i1)
                        q0, n0 = merged_msq(ref, ref['kappa'], i0, i1)
                        if min(n1, n0) < 200:
                            row.append('--')
                            continue
                        q = q1 / q0
                        err = q * np.sqrt(2.0 / n1 + 2.0 / n0) if name != REF[op] else 0.0
                        qnum['%d|%s|%.3g' % (L, name, om_t[ibin.index(ib)])] = dict(Q=float(q), err_naive=float(err), n=float(min(n1, n0)))
                        row.append(fmt_f(q, 3))
                    else:
                        row.append('--')
                rows.append(row)
    write_table('tab_charged', ['columns: L, operator, channel (2b = U(T) e2 = the U(C)=xi^2 copy), kappa (exact infinite-temperature mean square), '
                                'Gamma as stored (central-50% window, |omega|<6 mean spacings, NOT the narrow-window estimator), '
                                'Q = (<|M|^2>/kappa)/(same for the reference channel Zbar e2->e1 / iA e2->e2) at omega ~ 0.01, 0.05, 0.2, 1 '
                                '(3 merged log bins centred on the nearest bin, -- if fewer than 200 pairs). '
                                'Rows omitted because identical to a listed one (verified numerically, same kappa, Gamma and binned statistics): Zbar e1->e2b (= e2->e1), Zbar esgn->e2b (= e2->esgn), iA esgn->e1 (= e1->esgn), iA e2b->e2b (= e2->e2), D_T e2->e2b and e2b->e2 (= O_bond e2->e2).'], rows)
    # 8 charged diagonal
    rows = []
    for L in LS:
        d = ch[L]['diagonal_terms']
        a, z, t = d['iA|e2>e2'], d['Zbar|e2b>e2'], d['DT|e2>e2b']
        rows.append(['$%d$' % L, fmt_sci(a['mean_re'], 2), fmt_sci(a['rms'], 2), fmt_f(a['diag_rms_over_offdiag_rms'], 3),
                     fmt_sci(z['mean_re'], 2), fmt_sci(z['rms'], 2), fmt_f(z['diag_rms_over_offdiag_rms'], 3),
                     fmt_f(t['mean_re'], 4), fmt_sci(t['offdiag_rms_small'], 2), fmt_f(t['mean_abs_over_offdiag_rms'], 1)])
    write_table('tab_chargeddiag', ['columns: L; iA in (e,2): mean, rms, rms/(small-omega off-diagonal rms); Zbar partner e2b->e2: mean, rms, ratio; '
                                    'dressed D_T = U(T) O_bond partner element <n,2|D_T|n,2b>: mean (= bond expectation), off-diagonal small-omega rms, '
                                    'mean/off-diagonal rms. Stored estimators (central-50% window).'], rows)
    return qnum


# ---------------------------------------------------------------------------------------------- figures
def setup_mpl():
    logging.getLogger('fontTools').setLevel(logging.ERROR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 8, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'legend.fontsize': 6.8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'mathtext.fontset': 'cm', 'font.family': 'serif',
        'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'lines.linewidth': 1.0, 'pdf.fonttype': 42, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'legend.frameon': False, 'axes.spines.top': True, 'axes.spines.right': True})
    return plt


def goe_surmise(r):
    return 27.0 / 4 * (r + r ** 2) / (1 + r + r ** 2) ** 2.5


def fig_rstats(plt, rdist, out):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.0), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1.2], hspace=0.06))
    nb = 25
    edges = np.linspace(0, 1, nb + 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    pg = np.array([np.trapezoid(goe_surmise(np.linspace(a, b, 50)), np.linspace(a, b, 50)) for a, b in zip(edges[:-1], edges[1:])]) / (edges[1] - edges[0])
    rr = np.linspace(0, 1, 400)
    ax.plot(rr, goe_surmise(rr), 'k--', lw=1.0, label='GOE surmise', zorder=5)
    for s in SECTORS:
        r, w = rdist[s]
        h, _ = np.histogram(r, bins=edges, weights=w, density=True)
        n_ind = len(r)
        ax.plot(c, h, color=COLORS[s], marker=MARK[s], ms=2.6, lw=0.7, label=SLAB[s] + r', $\langle r\rangle=%.3f$' % out['r']['12|%s' % s]['r'])
        ax2.plot(c, h / pg - 1, color=COLORS[s], marker=MARK[s], ms=2.6, lw=0.7)
    ax2.axhline(0, color='k', ls='--', lw=0.8)
    ax.set_ylabel(r'$P(r)$')
    ax2.set_ylabel(r'$P/P_{\rm GOE}-1$')
    ax2.set_xlabel(r'$r_n=\min(\delta_n,\delta_{n-1})/\max(\delta_n,\delta_{n-1})$')
    ax2.set_ylim(-0.12, 0.12)
    ax.legend(loc='lower center', ncol=2, columnspacing=0.8, handlelength=1.6, fontsize=6.0)
    ax.set_title(r'$L=12$, pooled over the blocks of each sector', fontsize=8)
    ax.set_xlim(0, 1)
    fig.savefig(os.path.join(FIGDIR, 's3c_rstats.pdf'))
    plt.close(fig)


def fig_diag(plt, data12, out, rep='e2'):
    fig, axs = plt.subplots(4, 1, figsize=(3.4, 7.0), sharex=True,
                            gridspec_kw=dict(hspace=0.08, height_ratios=[1, 1, 1, 0.55]))
    L = 12
    dev = {}
    bond_means = None
    for ax, o in zip(axs[:3], OBS):
        E = np.concatenate([b['ev'] for b in data12[rep]]) / L
        v = np.concatenate([b['diag'][o] for b in data12[rep]])
        ax.plot(E, v, '.', ms=0.5, color='0.65', alpha=0.5, rasterized=True, zorder=1)
        q = np.quantile(E, [0.01, 0.99])
        edges = np.linspace(q[0], q[1], 60)
        cc = 0.5 * (edges[1:] + edges[:-1])
        means = {}
        for s in SECTORS:
            E_ = np.concatenate([b['ev'] for b in data12[s]]) / L
            w_ = np.concatenate([np.full(b['d'], float(b['mult'])) for b in data12[s]])
            v_ = np.concatenate([b['diag'][o] for b in data12[s]])
            ib = np.digitize(E_, edges) - 1
            ok = (ib >= 0) & (ib < len(cc))
            sw = np.bincount(ib[ok], weights=w_[ok], minlength=len(cc))
            sv = np.bincount(ib[ok], weights=(w_ * v_)[ok], minlength=len(cc))
            means[s] = np.where(sw > 30, sv / np.maximum(sw, 1), np.nan)
            ax.plot(cc, means[s], color=COLORS[s], lw=2.2 if s == rep else 0.9,
                    label=SLAB[s] if o == 'bond' else None, zorder=3 if s == rep else 2.5)
        stack = np.array([means[s] for s in SECTORS])
        dev[o] = float(np.nanmax(np.nanmax(stack, 0) - np.nanmin(stack, 0)))
        if o == 'bond':
            bond_means = (cc, means)
        ax.set_ylabel(r'$\langle n|%s|n\rangle$' % {'bond': r'O_{\rm bond}', 'field': r'O_{\rm field}', 'three': r'O_{\rm three}'}[o])
        allm = np.concatenate([means[s] for s in SECTORS])
        lo_, hi_ = np.nanmin(allm), np.nanmax(allm)
        ax.set_ylim(lo_ - 0.6 * (hi_ - lo_) - 0.03, hi_ + 0.45 * (hi_ - lo_) + 0.03)
        ax.text(0.97, 0.93, OLAB[o], transform=ax.transAxes, ha='right', va='top', fontsize=8)
    axs[0].legend(loc='lower center', ncol=4, columnspacing=0.8, handlelength=1.4, fontsize=6.3)
    cc, means = bond_means
    avg = np.nanmean(np.array([means[s] for s in SECTORS]), axis=0)
    for s in SECTORS:
        axs[3].plot(cc, means[s] - avg, color=COLORS[s], lw=0.9)
    axs[3].axhline(0, color='k', lw=0.5, ls='--')
    axs[3].set_ylabel(r'$\delta\langle O_{\rm bond}\rangle$')
    axs[3].set_xlabel(r'$E/L$')
    axs[0].set_title(r'$L=12$. Dots: all %s states. Lines: running means, all seven sectors' % SLAB[rep], fontsize=6.6)
    fig.savefig(os.path.join(FIGDIR, 's3c_diag.pdf'))
    plt.close(fig)
    return dev


def fig_compensated(plt, out):
    import matplotlib.ticker
    import matplotlib
    fig, axs = plt.subplots(3, 1, figsize=(3.4, 5.6), sharex=True, gridspec_kw=dict(hspace=0.07))
    for ax, o in zip(axs, OBS):
        for s in SECTORS:
            y = [out['compensated']['%s|%s' % (o, s)][str(L)] for L in LS]
            ax.plot(LS, y, color=COLORS[s], marker=MARK[s], ms=3.2, lw=0.8, label=SLAB[s] if o == 'bond' else None)
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_ylabel(r'$e^{S/2}\,\mathrm{RMS}(O_{mn})$')
        ax.text(0.97, 0.93, OLAB[o], transform=ax.transAxes, ha='right', va='top', fontsize=8)
        ax.minorticks_off()
        ax.set_xticks(LS)
        ax.set_xticklabels([str(x) for x in LS])
        ax.set_xlim(7.7, 12.4)
        allv = np.array([out['compensated']['%s|%s' % (o, s)][str(L)] for s in SECTORS for L in LS])
        lo_, hi_ = allv.min() / 1.12, allv.max() * 1.12
        ax.set_ylim(lo_, hi_)
        cand = [0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3, 0.35, 0.4, 0.5]
        tk = [c for c in cand if lo_ <= c <= hi_]
        ax.set_yticks(tk)
        ax.set_yticklabels(['%g' % c for c in tk])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].legend(loc='lower left', ncol=4, columnspacing=0.8, handlelength=1.4, fontsize=6.3)
    axs[-1].set_xlabel(r'$L$')
    a, b = OMWIN['primary']
    axs[0].set_title(r'$%.3f\leq|\omega|<%.3f$, $S$ = full-sector entropy' % (EDGES[a], EDGES[b]), fontsize=7.5)
    fig.savefig(os.path.join(FIGDIR, 's3c_compensated.pdf'))
    plt.close(fig)


def fig_compensated_row(plt, out):
    """Same data as fig_compensated, three panels in one row for a full-width (one-column page) figure."""
    import matplotlib.ticker
    fig, axs = plt.subplots(1, 3, figsize=(8.25, 2.3), gridspec_kw=dict(wspace=0.24))
    for ax, o in zip(axs, OBS):
        for s in SECTORS:
            y = [out['compensated']['%s|%s' % (o, s)][str(L)] for L in LS]
            ax.plot(LS, y, color=COLORS[s], marker=MARK[s], ms=3.2, lw=0.8, label=SLAB[s] if o == 'bond' else None)
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.text(0.95, 0.93, OLAB[o], transform=ax.transAxes, ha='right', va='top', fontsize=8)
        ax.minorticks_off()
        ax.set_xticks(LS)
        ax.set_xticklabels([str(x) for x in LS])
        ax.set_xlim(7.7, 12.4)
        ax.set_xlabel(r'$L$')
        allv = np.array([out['compensated']['%s|%s' % (o, s)][str(L)] for s in SECTORS for L in LS])
        lo_, hi_ = allv.min() / 1.12, allv.max() * 1.12
        ax.set_ylim(lo_, hi_)
        cand = [0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3, 0.35, 0.4, 0.5]
        tk = [c for c in cand if lo_ <= c <= hi_]
        ax.set_yticks(tk)
        ax.set_yticklabels(['%g' % c for c in tk])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].set_ylabel(r'$e^{S/2}\,\mathrm{RMS}(O_{mn})$')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.97), ncol=7,
               columnspacing=1.2, handlelength=1.4, fontsize=7)
    fig.savefig(os.path.join(FIGDIR, 's3c_compensated_row.pdf'))
    plt.close(fig)


def fig_spectral(plt, data, out, sec='e2'):
    import matplotlib.cm as cm
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True, gridspec_kw=dict(hspace=0.07))
    cols = {L: cm.viridis(0.05 + 0.85 * (L - 8) / 4.0) for L in LS}
    for ax, o in zip(axs, ['bond', 'field']):
        for L in LS:
            cnt, cnt_u, s2 = binned_sector(data[L][sec], o)
            S = out['S']['%d|%s' % (L, sec)]['S']
            ok = cnt_u > 100
            y = np.exp(S) * s2 / np.maximum(cnt, 1)
            ax.plot(CEN[ok], y[ok], color=cols[L], marker='o', ms=2.2, lw=0.8, label=r'$L=%d$' % L)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylabel(r'$e^{S}\,\overline{|O_{mn}|^2}$')
        ax.text(0.97, 0.93, OLAB[o], transform=ax.transAxes, ha='right', va='top', fontsize=8)
        a, b = OMWIN['primary']
        ax.axvspan(EDGES[a], EDGES[b], color='0.85', zorder=0)
    axs[0].legend(loc='lower left', ncol=2, fontsize=6.5)
    axs[-1].set_xlabel(r'$|\omega|$')
    axs[0].set_title(r'sector %s, central 50%% of each block (grey: primary window)' % SLAB[sec], fontsize=7.2)
    fig.savefig(os.path.join(FIGDIR, 's3c_spectral.pdf'))
    plt.close(fig)


def charged_ratio_curve(ch, L, num, den, merge=2, nmin=2000):
    a, b = ch[L]['channels'][num], ch[L]['channels'][den]
    ca, cb = np.array(a['bins_cnt']), np.array(b['bins_cnt'])
    sa, sb = np.array(a['bins_s2']), np.array(b['bins_s2'])
    xs, ys, es = [], [], []
    for i in range(0, NBIN - merge + 1, merge):
        sl = slice(i, i + merge)
        if ca[sl].sum() < nmin or cb[sl].sum() < nmin:
            continue
        q = (sa[sl].sum() / ca[sl].sum() / a['kappa']) / (sb[sl].sum() / cb[sl].sum() / b['kappa'])
        xs.append(np.exp(np.log(CEN[sl]).mean()))
        ys.append(q)
        es.append(q * np.sqrt(2.0 / ca[sl].sum() + 2.0 / cb[sl].sum()))
    return np.array(xs), np.array(ys), np.array(es)


def fig_charged(plt, ch):
    import matplotlib.cm as cm
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    cols = {L: cm.viridis(0.05 + 0.85 * (L - 9) / 3.0) for L in (9, 10, 11, 12)}
    # reference band: ratios of other channels (L=12 and L=9 as thin lines)
    refs = [('Zbar|e2>esgn', 'Zbar|e2>e1'), ('iA|e1>esgn', 'iA|e2>e2')]
    xs, ys12 = None, []
    for num, den in refs:
        x, y, e = charged_ratio_curve(ch, 12, num, den)
        ys12.append(y)
        xs = x
    ys12 = np.array(ys12)
    ax.fill_between(xs, ys12.min(0), ys12.max(0), color='0.8', zorder=0, label=r'other channels, $L=12$')
    for L in (9, 10, 11, 12):
        x, y, e = charged_ratio_curve(ch, L, 'Zbar|e2b>e2', 'Zbar|e2>e1')
        ax.errorbar(x, y, yerr=e, color=cols[L], marker='o', ms=2.8, lw=0.9, elinewidth=0.5, capsize=0, label=r'$L=%d$' % L)
    ax.axhline(1.0, color='k', lw=0.6, ls='--')
    ax.set_xscale('log')
    ax.set_xlabel(r'$|\omega|$')
    ax.set_ylabel(r'$Q(\omega)$')
    ax.set_title(r"$Q=\overline{|\bar Z_{(e,2)\leftarrow(e,2')}|^2}\,/\,\overline{|\bar Z_{(e,1)\leftarrow(e,2)}|^2}$ (each $/\kappa$)", fontsize=7.2)
    ax.set_ylim(0.6, 1.8)
    ax.legend(loc='upper right', fontsize=6.3, ncol=1)
    fig.savefig(os.path.join(FIGDIR, 's3c_charged_omega.pdf'))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- charged numbers
def charged_numbers(ch, out, S):
    num = {}
    for L in LS:
        c = ch[L]
        d = c['diagonal_terms']
        ent = {}
        num[str(L)] = dict(
            kappa={k: v['kappa'] for k, v in c['channels'].items()},
            Gamma_stored={k: v['Gamma'] for k, v in c['channels'].items()},
            Q_stored={k: v.get('Q') for k, v in c['channels'].items() if 'Q' in v},
            diagonal={k: dict(mean_re=v['mean_re'], rms=v['rms'], rms_over_off=v.get('diag_rms_over_offdiag_rms'),
                              mean_over_off=v.get('mean_abs_over_offdiag_rms'), off_rms=v.get('offdiag_rms_small')) for k, v in d.items()},
            relation_max_dev=max(c['relation_max_dev'].values()))
    # growth of dressed mean/off-diagonal rms with S (ETH: slope +1/2)
    Ls = LS
    y = np.log([ch[L]['diagonal_terms']['DT|e2>e2b']['mean_abs_over_offdiag_rms'] for L in Ls])
    x = np.array([S[(L, 'e2')]['S'] for L in Ls])
    f = slope_fit(x, y, np.full(len(Ls), 0.01))
    num['dressed_ratio_vs_S_slope_8_12'] = dict(slope=f['slope'], err=f['err'])
    Ls = [10, 11, 12]
    y = np.log([ch[L]['diagonal_terms']['DT|e2>e2b']['mean_abs_over_offdiag_rms'] for L in Ls])
    x = np.array([S[(L, 'e2')]['S'] for L in Ls])
    f = slope_fit(x, y, np.full(len(Ls), 0.01))
    num['dressed_ratio_vs_S_slope_10_12'] = dict(slope=f['slope'], err=f['err'])
    # diag rms ratios of iA and Zbar partner, mean/rms
    return num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nboot', type=int, default=400)
    ap.add_argument('--no-figs', action='store_true')
    a = ap.parse_args()
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(TABDIR, exist_ok=True)
    t0 = time.time()
    data, S, out, rdist, summ = analyse(a.nboot)
    out['sector_blindness'] = sector_blindness(out)
    make_tables(out)
    ch = {L: load_charged(L) for L in LS}
    out['charged_q_table'] = make_charged_tables(ch, out)
    out['charged'] = charged_numbers(ch, out, S)
    # narrow-window summaries pooled over sectors/observables for quoting
    summ_n = {}
    for L in LS:
        g, r_, d1 = [], [], []
        for s in SECTORS:
            for o in OBS:
                n = out['narrow']['%d|%s' % (L, s)][o]
                if n:
                    g.append(n['gamma'])
                    r_.append(n['ratio'])
                    d1.append(n['d1_over_d46'])
        summ_n[str(L)] = dict(gamma_mean=float(np.mean(g)), gamma_min=float(np.min(g)), gamma_max=float(np.max(g)),
                              ratio_mean=float(np.mean(r_)), ratio_min=float(np.min(r_)), ratio_max=float(np.max(r_)),
                              d1_over_d46_mean=float(np.mean(d1)), d1_over_d46_min=float(np.min(d1)), d1_over_d46_max=float(np.max(d1)))
    out['narrow_summary_over_sectors_obs'] = summ_n
    # r summary
    out['r_range'] = {str(L): [min(out['r']['%d|%s' % (L, s)]['r'] for s in SECTORS), max(out['r']['%d|%s' % (L, s)]['r'] for s in SECTORS)] for L in LS}
    # exponent / sigma_d summaries
    sumfit = {}
    for o in OBS:
        for lr in ('8-12', '10-12'):
            sumfit['sigmad_%s_%s' % (o, lr)] = [float(np.mean([out['sigmad_fit']['%s|%s' % (o, s)][lr]['minus_slope_vs_S'] for s in SECTORS])),
                                                 float(np.min([out['sigmad_fit']['%s|%s' % (o, s)][lr]['minus_slope_vs_S'] for s in SECTORS])),
                                                 float(np.max([out['sigmad_fit']['%s|%s' % (o, s)][lr]['minus_slope_vs_S'] for s in SECTORS]))]
            for wn in OMWIN:
                v = [out['exponent_fit']['%s|%s' % (o, s)][wn][lr]['p'] for s in SECTORS]
                sumfit['p_%s_%s_%s' % (o, wn, lr)] = [float(np.mean(v)), float(np.min(v)), float(np.max(v))]
    out['fit_summary_mean_min_max_over_sectors'] = sumfit
    out['info'] = dict(date=time.strftime('%Y-%m-%d'), nboot=a.nboot, batch=BATCH, windows={k: [float(EDGES[x]), float(EDGES[y])] for k, (x, y) in OMWIN.items()},
                       primary_window='bins 18..21 of 40 log bins (1e-3..20): 0.0864 <= |omega| < 0.232',
                       entropy='S = ln rho(E_c) of the full sector, Gaussian fit to the pooled (multiplicity-weighted) spectrum at the weighted median; '
                               'S_blk = S - ln L; S_binned = histogram estimate with half-width 0.2 sigma')
    if not a.no_figs:
        plt = setup_mpl()
        fig_rstats(plt, rdist, out)
        dev = fig_diag(plt, data[12], out)
        out['sector_blindness']['diag_L12_max_spread_of_running_means'] = dev
        fig_compensated(plt, out)
        fig_compensated_row(plt, out)
        fig_spectral(plt, data, out)
        fig_charged(plt, ch)
    with open(os.path.join(NUMDIR, 's3_paper_numbers.json'), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
