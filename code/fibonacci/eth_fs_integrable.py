"""FS at the integrable golden chain (lambda=0) vs chaotic (1.25), same blocks/V/pipeline.
RESULT L=16/18: integrable <g>~0.16-0.22 FLAT in L (narrow, no tail) vs chaotic 1e3-1e4
growing ~D  => 4-5 orders; doublet FS identity 1e-10 at BOTH lambdas.
CAVEAT: at lambda=0 the twisted W1 blocks have 74 EXACT degeneracies (L=16; hidden
TCI-point symmetry unresolved by the tube algebra) -> inf in <g>; medians unaffected,
untwisted clean. Run from code/: python eth_fs_integrable.py
"""
import sys, io, contextlib, numpy as np
import eth_boundary_ops as EBO
import eth_fidelity_susceptibility as F

def blocks_at(L, lam):
    EBO.LAMBDA = lam
    import twisted_sparse_stats  # LAMBDA read at call time in EBO
    ch_u, T_u, ub = EBO.untwisted_blocks_full(L)
    ch_t, T_t, tb = EBO.twisted_blocks_vec(L)
    return ub, tb

def sector_stats(L, lam, Vu, Vt):
    ub, tb = blocks_at(L, lam)
    out = {}
    for tag, lab in (("p","W+"),("m","W-")):
        gs, xs = [], []
        for k, b in sorted(ub.items()):
            E, B = b["E"+tag], b["B"+tag]
            if len(E) < 12: continue
            g, M, E, (lo,hi) = F.block_fs(B, E, Vu)
            cent, prof = F.smoothed_variance(M, E, lo, hi)
            gb = F.gbar_from_profile(E, lo, hi, cent, prof)
            gs.append(g); xs.append(g/gb); out[(lab,k)] = (g, E[lo:hi])
        out[lab] = (np.concatenate(gs), np.concatenate(xs))
    for i, lab in ((1,"W1"),(2,"W2"),(3,"W3")):
        gs, xs = [], []
        for (j,m), b in sorted(tb.items()):
            if j != i: continue
            E, B = b["E"], b["B"]
            if len(E) < 12: continue
            g, M, E, (lo,hi) = F.block_fs(B, E, Vt)
            cent, prof = F.smoothed_variance(M, E, lo, hi)
            gb = F.gbar_from_profile(E, lo, hi, cent, prof)
            gs.append(g); xs.append(g/gb); out[(lab,m)] = (g, E[lo:hi])
        out[lab] = (np.concatenate(gs), np.concatenate(xs))
    return out

for L in (16, 18):
    Vu, Vt = F.nnn_untwisted(L), F.nnn_twisted(L)
    with contextlib.redirect_stdout(io.StringIO()):
        chaos = sector_stats(L, 1.25, Vu, Vt)
        integ = sector_stats(L, 0.0, Vu, Vt)
    print(f"\n===== L={L}:  integrable (lam=0)  vs  chaotic (lam=1.25) =====")
    print(f"  {'sector':>6} | {'<g> int':>10} {'<g> chaos':>10} {'ratio':>7} | {'med int':>9} {'med chaos':>9} | {'P(x>5) int':>10} {'chaos':>7} | {'tail int':>9} {'chaos':>7}")
    for lab in ("W+","W-","W1","W2","W3"):
        gi, xi = integ[lab]; gc, xc = chaos[lab]
        ti,_ = F.tail_exponent(xi); tc,_ = F.tail_exponent(xc)
        print(f"  {lab:>6} | {gi.mean():10.3e} {gc.mean():10.3e} {gi.mean()/gc.mean():7.2f} | "
              f"{np.median(gi):9.2e} {np.median(gc):9.2e} | {np.mean(xi>5):10.4f} {np.mean(xc>5):7.4f} | {ti:9.2f} {tc:7.2f}")
    # doublet identity at lambda=0
    devs=[]
    for k in range(1, L):
        key=(1,(5*k)%(5*L))
        if ("W-",k) in integ and ("W1",key[1]) in integ:
            gu,Eu = integ[("W-",k)]; gt,Et = integ[("W1",key[1])]
            if len(gu)==len(gt): devs.append(np.abs(gu-gt).max()/gu.mean())
    print(f"  doublet FS identity at lam=0: max rel.dev over {len(devs)} blocks = {max(devs):.1e}")
