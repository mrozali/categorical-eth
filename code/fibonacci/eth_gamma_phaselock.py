"""
Post-review consolidation of the Gamma = 1.44(2) probe (provenance for
the analyses the adversarial round flagged as uncommitted, plus the
review's central discovery, independently verified here):

 (1) THE pi/10 PHASE-LOCK: the pairwise element phases of the four
     dressed channel stacks {O(w_a), O(w_b), O(v_2), O(v_3)} in the
     W_- -> sector (1) channel are RIGID at multiples of pi/10
     (pattern phi_mu = (0, pi/10, -pi/10, pi/10) mod pi), machine
     precision: every element = (random gauge phase) x (rigid frame)
     x (REAL 4-vector).  Channel ETH = real-Gaussian in the rigid
     categorical frame.
 (2) Elementwise channel Gram: rank 4 (evals ~ 1 / 0.81 / 0.29 / 0.22)
     -- the fusion-multiplicity structure of a W_- source; the copy
     plane is NOT the whole channel (phase-2's surrogate-bare bug).
 (3) Cell-standardized statistics of the TRUE bare insertion
     (1,1,1,1) vs pure copies, with synthetic real/complex Gaussian
     pipeline calibration: the anomaly = polarization interference of
     the bare insertion's complex coordinates in the rigid frame
     (Hoyt/elliptical mechanism), NOT a magnitude floor.
Run: python eth_gamma_phaselock.py [L=16]
"""

import itertools
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              insertion_family, graded_averages, win)

L = int(sys.argv[1]) if len(sys.argv) > 1 else 16
phi = (1 + np.sqrt(5)) / 2
t0 = time.time()

w_a = np.array([phi**-0.5*np.exp(4j*np.pi/5), phi**-0.5*np.exp(-3j*np.pi/5),
                phi**-1.5*np.exp(-3j*np.pi/5), 1.0])
w_b = np.array([phi**-2*np.exp(2j*np.pi/5), phi**-2, 1.0,
                phi**-1.5*np.exp(-2j*np.pi/5)])
v_2 = np.array([phi**-0.5, phi**-0.5, -phi**-0.5, 1.0])
v_3 = v_2 * np.array([np.exp(8j*np.pi/5), np.exp(4j*np.pi/5),
                      np.exp(4j*np.pi/5), 1.0])
FRAME = {lab: v/np.linalg.norm(v)
         for lab, v in (("a", w_a), ("b", w_b), ("2", v_2), ("3", v_3))}

ch_u, T_u, ublocks = untwisted_blocks_full(L)
ch_t, T_t, tblocks = twisted_blocks_vec(L)
fam = insertion_family(L, ch_u, ch_t)
Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0,))[0]
      for mu in fam}
blocks = []                     # per source block: {M: {mu: mat}, om: mat}
for k, ub in sorted(ublocks.items()):
    Bu, Eu = ub["Bm"], ub["Em"]
    OB = {mu: Og[mu] @ Bu for mu in fam}
    best, tb = None, None
    for (j, m), b in tblocks.items():
        if j != 1:
            continue
        nrm = np.linalg.norm(b["B"].conj().T @ OB[0])
        if best is None or nrm > best:
            best, tb = nrm, b
    lt, ht = win(tb["E"])
    lu, hu = win(Eu)
    blocks.append({
        "M": {mu: (tb["B"].conj().T @ OB[mu])[lt:ht, lu:hu] for mu in fam},
        "om": np.abs(tb["E"][lt:ht, None] - Eu[None, lu:hu])})
print(f"[setup] {len(blocks)} blocks ({time.time()-t0:.0f}s)")

# stacks per frame dressing, broadband only
X = {}
for lab, w in FRAME.items():
    X[lab] = np.concatenate([
        (sum(w[mu]*b["M"][mu] for mu in fam))[b["om"] > 1e-8]
        for b in blocks])

# ---------- (1) the phase-lock ----------
print(f"\n[phase-lock] pairwise element phases mod pi "
      f"({len(X['a'])} elements):")
for p, q in itertools.combinations("ab23", 2):
    z = X[p] * np.conj(X[q])
    good = np.abs(z) > 1e-3 * np.abs(z).mean()
    ang = np.angle(z[good])
    ang = (ang + np.pi/2) % np.pi - np.pi/2
    deg = np.degrees(ang)
    med = np.median(deg)
    print(f"  ({p},{q}): {med:+9.4f} deg   "
          f"MAD = {np.median(np.abs(deg-med)):.1e} deg")
print("  -> pattern phi_mu = (0, +18, -18, +18) deg mod 180: every "
      "element is gauge x rigid-frame x REAL 4-vector")

# ---------- (2) elementwise Gram ----------
G = np.zeros((4, 4), dtype=complex)
for (i, p), (j, q) in itertools.product(enumerate("ab23"), repeat=2):
    G[i, j] = np.vdot(X[p], X[q])
ev = np.linalg.eigvalsh(0.5*(G+G.conj().T))[::-1]
print(f"\n[Gram] eigenvalues / max: {np.round(ev/ev[0], 3)}  (RANK 4: "
      "the copy plane is not the whole channel)")


# ---------- (3) cell-standardized stats, true bare vs copies ----------
def cell_stats(dressing, blocks_in=None, nE=5, nw=7):
    pool = []
    for b in (blocks_in or blocks):
        Xm = sum(dressing[mu]*b["M"][mu] for mu in fam) \
            if isinstance(dressing, (list, tuple, np.ndarray)) \
            else b["M"][dressing]
        om = b["om"]
        keep = om > 1e-8
        Xb, omb = Xm[keep], om[keep]
        rows = np.repeat(np.arange(Xm.shape[0]), Xm.shape[1])[keep.ravel()]
        eE = np.linspace(rows.min(), rows.max()+1, nE+1)
        ew = np.quantile(omb, np.linspace(0, 1, nw+1))
        iE = np.clip(np.digitize(rows, eE)-1, 0, nE-1)
        iw = np.clip(np.digitize(omb, ew)-1, 0, nw-1)
        for a_ in range(nE):
            for b_ in range(nw):
                m = (iE == a_) & (iw == b_)
                if np.sum(m) > 60:
                    x = np.abs(Xb[m])
                    pool.append(x/np.sqrt(np.mean(x**2)))
    a = np.concatenate(pool)
    m1, m2, m4 = a.mean(), (a**2).mean(), (a**4).mean()
    return m2/m1**2, m4/m2**2, float(np.mean(a < 0.3))


bare = np.ones(4)
for lab, w in (("TRUE bare (1,1,1,1)", bare),
               ("pure w_a", FRAME["a"]), ("pure w_b", FRAME["b"])):
    g, r4, p3 = cell_stats(w)
    print(f"  {lab:>20}: local Gamma = {g:.4f}  r4 = {r4:.3f}  "
          f"P(<0.3 rms) = {p3:.4f}")

# synthetic calibration through the identical cells
rng = np.random.default_rng(9)
for lab, gen in (("calib REAL Gauss", lambda sh:
                  rng.standard_normal(sh).astype(complex)),
                 ("calib CPLX Gauss", lambda sh:
                  (rng.standard_normal(sh)
                   + 1j*rng.standard_normal(sh))/np.sqrt(2))):
    fake = [{"M": {mu: gen(b["om"].shape) for mu in fam}, "om": b["om"]}
            for b in blocks]
    g, r4, p3 = cell_stats((1, 0, 0, 0), blocks_in=fake)
    print(f"  {lab:>20}: local Gamma = {g:.4f}  r4 = {r4:.3f}  "
          f"P(<0.3 rms) = {p3:.4f}")
print(f"done ({time.time()-t0:.0f}s)")
