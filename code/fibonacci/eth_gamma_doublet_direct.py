"""Independent, dense check of the direct ratio in Letter S5.3.1.
The two single caps, their linear combination and the equal-weight operator
are measured in the same bins. Synthetic real and complex Gaussian samples
calibrate the estimator. For L = 20 use eth_gamma_doublet.py.
"""
import time

import numpy as np

from eth_boundary_ops import (untwisted_blocks_full, twisted_blocks_vec,
                              insertion_family, graded_averages, win)

phi = (1 + np.sqrt(5)) / 2
w_a = np.array([phi**-0.5*np.exp(4j*np.pi/5), phi**-0.5*np.exp(-3j*np.pi/5),
                phi**-1.5*np.exp(-3j*np.pi/5), 1.0])
w_b = np.array([phi**-2*np.exp(2j*np.pi/5), phi**-2, 1.0,
                phi**-1.5*np.exp(-2j*np.pi/5)])
v_2 = np.array([phi**-0.5, phi**-0.5, -phi**-0.5, 1.0])
v_3 = v_2*np.array([np.exp(8j*np.pi/5), np.exp(4j*np.pi/5),
                    np.exp(4j*np.pi/5), 1.0])
FR = np.stack([v/np.linalg.norm(v) for v in (w_a, w_b, v_2, v_3)], axis=1)


def cell_stats(dressing, blocks, fam, nE=5, nw=7):
    """Pool cell-standardized |Z| over energy x omega cells; return moments."""
    pool = []
    for b in blocks:
        Xm = sum(dressing[mu]*b["M"][mu] for mu in fam)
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
    return a.mean(), (a**2).mean(), (a**4).mean()


def run(L):
    t0 = time.time()
    ch_u, T_u, ublocks = untwisted_blocks_full(L)
    ch_t, T_t, tblocks = twisted_blocks_vec(L)
    fam = insertion_family(L, ch_u, ch_t)
    Og = {mu: graded_averages(fam[mu], T_t, T_u, L, classes=(0,))[0]
          for mu in fam}
    blocks = []
    for k, ub in sorted(ublocks.items()):
        Bu, Eu = ub["Bm"], ub["Em"]
        OB = {mu: Og[mu] @ Bu for mu in fam}
        best, tb = None, None
        for (j, m), b in tblocks.items():          # match the W_1 twisted block
            if j != 1:
                continue
            nrm = np.linalg.norm(b["B"].conj().T @ OB[0])
            if best is None or nrm > best:
                best, tb = nrm, b
        lt, ht = win(tb["E"])
        lu, hu = win(Eu)
        blocks.append({"M": {mu: (tb["B"].conj().T @ OB[mu])[lt:ht, lu:hu]
                             for mu in fam},
                       "om": np.abs(tb["E"][lt:ht, None] - Eu[None, lu:hu])})
    c = np.linalg.solve(FR, np.ones(4))            # bare seam in cap frame
    doublet = FR[:, :2] @ c[:2]                    # doublet-projected operator

    def G(dr):
        m1, m2, m4 = cell_stats(dr, blocks, fam)
        return m2/m1**2, m4/m2**2

    print(f"\n===== L={L}  ({len(blocks)} blocks, {time.time()-t0:.0f}s) =====")
    for lab, dr in (("single cap w_a", FR[:, 0]), ("single cap w_b", FR[:, 1]),
                    ("DOUBLET (proj)", doublet), ("bare (1,1,1,1)", np.ones(4))):
        g, r4 = G(dr)
        print(f"  {lab:>16}: Gamma_direct = {g:.4f}   r4 = {r4:.3f}")
    # Gaussian calibrations through the identical cells (estimator anchors)
    rng = np.random.default_rng(9)
    for lab, gen in (("calib REAL", lambda sh:
                      rng.standard_normal(sh).astype(complex)),
                     ("calib CPLX", lambda sh:
                      (rng.standard_normal(sh)
                       + 1j*rng.standard_normal(sh))/np.sqrt(2))):
        fb = [{"M": {mu: gen(b["om"].shape) for mu in fam}, "om": b["om"]}
              for b in blocks]
        m1, m2, m4 = cell_stats((1, 0, 0, 0), fb, fam)
        print(f"  {lab:>16}: Gamma = {m2/m1**2:.4f}   (anchor)")


if __name__ == "__main__":
    for L in (16, 18):
        run(L)
