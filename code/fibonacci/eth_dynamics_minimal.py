"""
Step-2 MINIMAL dynamics validation for the Fibonacci-chain ETH study
(the note, supplementary/note/categorical_eth_note.tex): infinite-temperature autocorrelators

    C_O(t) = Tr[O(t) O] / Tr[1],   O in {eps, c2, j}  (eth_lib observables),

by typicality (R random complex Gaussian vectors) + kernel-free Chebyshev
time evolution on the sparse untwisted H(lambda = 1.25), at L = 26 (dim
Lucas(26) = 271443) and L = 28 (710647) if runtime permits.

Comparison target: the Fourier transform of the extracted ETH spectral
function.  From the stored L = 22 eigen-decomposition run
(eth_untw_L22_lam1.25.npz, pooled W- blocks, eth_plots.load_run /
pooled_pairs) construct

    C_ETH(t)  propto  sum_pairs |O_mn|^2 cos(omega_mn t).

NORMALIZATION CONVENTION:
the empirical pair sum already carries the e^{2S(Ebar)} d(omega) measure
through the pair density itself (pairs are enumerated eigenstate pairs), so
no extra rho weight is applied; per-block subsampling (max_pairs) and the
central-window restriction distort only the relative block weights, which
are statistically equivalent at fixed L.  The absolute scale is fixed by
matching at t = 0:  C_ETH is reported normalized, S(t)/S(0), and compared
against the normalized CONNECTED typicality curve
    Chat(t) = (C(t) - C_inf) / (C(0) - C_inf),
with the plateau C_inf = sum_m |O_mm|^2 / D estimated from the late-time
average (exact at the L = 16 gate).

GATES (always run first; --production aborts if a hard gate fails):
  G0  fast numpy state enumeration == fib_states_int   (exact)
  G1  Chebyshev evolution vs eigh-exact e^{-iHt}v at L = 14   (< 1e-9)
  G2  [HARD, few-percent] typicality C(t) (R = 4) vs exact trace C(t)
      from full dense eigen-decomposition at L = 16, all three observables:
      max_t |C_typ - C_exact| / C_exact(0) < 5%
  G3  [soft consistency] FT of the stored L = 16 pooled pairs vs the exact
      connected C(t) at L = 16 (shape, t <= 20).  MEASURED ~0.22-0.33 and
      understood: at L = 16/18 the pair FT equals the RESTRICTED trace
      exactly (no subsampling), so the deviation is purely the central
      Ebar-window + W-/k-subset restriction vs the full trace (spectral
      edges).  Verified L-stable: |FT18 - exact18| == |FT22 - exact18| to
      ~0.01, i.e. the FT target itself is L-converged; deviation drops to
      0.05-0.10 for t >= 20.  Reported WARN, not fatal.

Run gates only:    python eth_dynamics_minimal.py
Production:        nohup caffeinate -i python -u \
                     eth_dynamics_minimal.py --production \
                     > eth_dynamics_run.log 2>&1 & disown
Plot afterwards:   python eth_dynamics_minimal.py --plot
"""
import sys as _bsys                                      # path bootstrap, see code/repo_paths.py
from pathlib import Path as _BPath
_bsys.path[:0] = [str(_BPath(__file__).resolve().parent), str(_BPath(__file__).resolve().parents[1])]
from repo_paths import DATA_DIR  # noqa: E402

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from scipy.special import jv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
_DD = DATA_DIR / "fibonacci"; _DD.mkdir(parents=True, exist_ok=True)
os.chdir(_DD)   # read and write the stored files of the data tree

from fib_syk_lib import Chain, fib_states_int
from fib_chain_L22 import build_H_sparse
from eth_lib import untwisted_observables
from eth_plots import load_run, pooled_pairs, selector

LAMBDA = 1.25
OBS = ("eps", "c2", "j")
R_VECS = 4                       # typicality vectors (3-5 per spec)
SEED = 12345
T_MAX = 200.0                    # in H units (local couplings are O(1))
T_GRID = np.concatenate([[0.0], np.geomspace(0.1, T_MAX, 56)])
FAILS = []


def log(*args):
    print(*args, flush=True)


# --------------------------------------------------- fast state enumeration

def fast_states(L, chunk_bits=22):
    """Sorted int64 Fibonacci link configs (no two cyclically adjacent 0s).
    Vectorized + chunked; == fib_states_int (gate G0)."""
    mask = np.int64((1 << L) - 1)
    step = 1 << min(chunk_bits, L)
    chunks = []
    for start in range(0, 1 << L, step):
        v = np.arange(start, min(start + step, 1 << L), dtype=np.int64)
        rot = (v >> 1) | ((v & 1) << (L - 1))       # bit i -> bit (i+1) of v
        bad = (~v) & (~rot) & mask
        chunks.append(v[bad == 0])
    return np.concatenate(chunks)


def make_chain(L, states):
    """Duck-typed fib_syk_lib.Chain (skip its 2^L pure-python enumeration)."""
    ch = Chain.__new__(Chain)
    ch.M = L
    ch.states = states
    ch.D = states.size
    ch.index = {int(s): i for i, s in enumerate(states)}
    ch.cfg = ((states[:, None] >> np.arange(L)[None, :]) & 1).astype(np.int8)
    ch._e = {}
    ch._g = {}
    return ch


# ------------------------------------------------------ Chebyshev evolution

def spectral_bounds(H, tol=1e-7):
    """(Emin, Emax) via a few Lanczos iterations (eigsh at both ends)."""
    e_lo = spla.eigsh(H, k=1, which="SA", tol=tol,
                      return_eigenvectors=False)[0]
    e_hi = spla.eigsh(H, k=1, which="LA", tol=tol,
                      return_eigenvectors=False)[0]
    return float(e_lo), float(e_hi)


def cheb_coeffs(x, tol=1e-16):
    """Bessel coefficients J_k(x) up to the superexponential tail."""
    kmax = int(x + 25.0 * (x + 1.0) ** (1.0 / 3.0) + 60)
    J = jv(np.arange(kmax + 1), x)
    big = np.nonzero(np.abs(J) > tol)[0]
    K = int(big[-1]) if len(big) else 0
    return J[:K + 1]


def cheb_step(H, a, c, V, dt):
    """e^{-iH dt} V (columns) by the standard kernel-free Chebyshev expansion
    with H rescaled to Ht = (H - c)/a in [-1, 1]:
      e^{-iH dt} = e^{-ic dt} sum_k (2 - delta_k0) (-i)^k J_k(a dt) T_k(Ht).
    Returns (W, n_matvecs)."""
    x = a * dt
    J = cheb_coeffs(x)
    T0 = V
    W = J[0] * T0
    nmv = 0
    if len(J) > 1:
        T1 = (H @ T0 - c * T0) / a
        nmv += 1
        mik = -1j                       # (-i)^k
        W = W + 2.0 * mik * J[1] * T1
        for k in range(2, len(J)):
            T2 = 2.0 * ((H @ T1 - c * T1) / a) - T0
            nmv += 1
            mik *= -1j
            W = W + 2.0 * mik * J[k] * T2
            T0, T1 = T1, T2
    return np.exp(-1j * c * dt) * W, nmv


# --------------------------------------------------- typicality correlators

def typicality_C(H, obs, tgrid, D, R=R_VECS, seed=SEED, a=None, c=None,
                 label=""):
    """C_O(t) = Tr[O(t) O]/D by typicality.  Per random vector z evolve the
    block [z, O_eps z, O_c2 z, O_j z]; then
      <z| e^{iHt} O e^{-iHt} O |z> = <a(t)| O | b_O(t)>.
    Returns {name: complex array (R, T)} and matvec count."""
    if a is None:
        e0, e1 = spectral_bounds(H)
        c = 0.5 * (e0 + e1)
        a = 0.5 * (e1 - e0) * 1.02 + 1e-9
    rng = np.random.default_rng(seed)
    names = list(obs)
    Z = (rng.standard_normal((D, R)) + 1j * rng.standard_normal((D, R))) \
        / np.sqrt(2.0)                      # E[z z^dag] = 1
    cols = []
    for r in range(R):
        cols.append(Z[:, r])
        for nm in names:
            cols.append(obs[nm] @ Z[:, r])
    V = np.column_stack(cols)               # (D, R*(1+n_obs))
    nper = 1 + len(names)
    C = {nm: np.zeros((R, len(tgrid)), dtype=complex) for nm in names}
    nmv_tot = 0
    t_prev = 0.0
    t0 = time.time()
    for it, t in enumerate(tgrid):
        dt = t - t_prev
        if dt > 0:
            V, nmv = cheb_step(H, a, c, V, dt)
            nmv_tot += nmv
        t_prev = t
        for r in range(R):
            av = V[:, r * nper]
            for j, nm in enumerate(names):
                bv = V[:, r * nper + 1 + j]
                C[nm][r, it] = np.vdot(av, obs[nm] @ bv) / D
        if label and (it % 8 == 0 or it == len(tgrid) - 1):
            log(f"    [{label}] t = {t:8.3f}  ({it + 1}/{len(tgrid)}, "
                f"{nmv_tot} block matvecs, {time.time() - t0:.0f}s)")
    return C, nmv_tot, (a, c)


# ----------------------------------------------------- exact (dense) trace

def exact_C(Hd, obs_dense, tgrid):
    """C(t) = (1/D) sum_mn |O_mn|^2 e^{i(E_m - E_n)t} from dense eigh.
    Returns ({name: real array}, {name: plateau sum_m |O_mm|^2 / D})."""
    D = Hd.shape[0]
    E, U = la.eigh(Hd)
    out, plat = {}, {}
    for nm, O in obs_dense.items():
        Ob = U.conj().T @ O @ U
        A = np.abs(Ob) ** 2
        plat[nm] = float(np.sum(np.diag(A)) / D)
        vals = np.empty(len(tgrid))
        for it, t in enumerate(tgrid):
            p = np.exp(1j * E * t)
            vals[it] = np.real(p @ (A @ p.conj())) / D
        out[nm] = vals
    return out, plat


def exact_evolve(Hd, v, tgrid):
    """e^{-iHt} v for each t via eigh (Chebyshev accuracy reference)."""
    E, U = la.eigh(Hd)
    w = U.conj().T @ v
    return [U @ (np.exp(-1j * E * t) * w) for t in tgrid]


# --------------------------------------------------------- ETH FT from npz

def eth_ft(npz_fname, tgrid, fam="untw W-"):
    """Normalized C_ETH(t) = S(t)/S(0), S(t) = sum_pairs |O_mn|^2 cos(w t),
    from pooled (om, o2) of the stored eigen-decomposition run.  Also
    returns the pair count and the omega range covered by the data."""
    run = load_run(npz_fname)
    sel = selector(fam)
    out = {}
    for nm in OBS:
        om, o2, _ = pooled_pairs(run, sel, nm)
        S = np.array([np.dot(o2, np.cos(om * t)) for t in tgrid])
        out[nm] = {"curve": S / S[0], "S0": float(S[0]),
                   "npairs": int(len(om)),
                   "om_min": float(om.min()), "om_max": float(om.max())}
    return out


# ------------------------------------------------------------------- gates

def gate(name, val, tol, hard=True):
    ok = val < tol
    tag = "PASS" if ok else ("FAIL" if hard else "WARN")
    log(f"  [{tag}] {name}: {val:.3e}  (tol {tol:g})")
    if not ok and hard:
        FAILS.append(name)
    return ok


def run_gates():
    log("=" * 72)
    log("GATES")
    log("=" * 72)

    # ---- G0: enumeration
    for L in (14, 16):
        same = np.array_equal(fast_states(L), fib_states_int(L))
        log(f"  [{'PASS' if same else 'FAIL'}] G0 fast_states(L={L}) == "
            f"fib_states_int")
        if not same:
            FAILS.append(f"G0 L={L}")

    # ---- L = 14: Chebyshev accuracy
    L = 14
    st = fast_states(L)
    H14 = build_H_sparse(L, LAMBDA, st)
    Hd = H14.toarray()
    e0, e1 = spectral_bounds(H14.astype(float))
    a, c = 0.5 * (e1 - e0) * 1.02 + 1e-9, 0.5 * (e0 + e1)
    log(f"  L=14 bounds: [{e0:.4f}, {e1:.4f}]  (a = {a:.4f})")
    rng = np.random.default_rng(0)
    v = (rng.standard_normal(st.size) + 1j * rng.standard_normal(st.size))
    v /= np.linalg.norm(v)
    tsub = np.array([0.0, 0.7, 13.3, T_MAX])
    vex = exact_evolve(Hd, v, tsub)
    V = v[:, None].copy()
    err = 0.0
    for i in range(1, len(tsub)):
        V, _ = cheb_step(H14, a, c, V, tsub[i] - tsub[i - 1])
        err = max(err, np.linalg.norm(V[:, 0] - vex[i]))
    gate("G1 Chebyshev vs eigh evolution (L=14, t<=200)", err, 1e-9)

    # ---- L = 16: typicality vs exact trace (HARD gate)
    L = 16
    st = fast_states(L)
    ch = make_chain(L, st)
    D = ch.D
    H = build_H_sparse(L, LAMBDA, st)
    obs = untwisted_observables(ch)
    log(f"  L=16: D = {D}, H nnz = {H.nnz}")
    t0 = time.time()
    Cty, nmv, (a, c) = typicality_C(H, obs, T_GRID, D, R=R_VECS, seed=SEED)
    log(f"  L=16 typicality: {nmv} block matvecs, {time.time() - t0:.1f}s "
        f"(bounds a = {a:.4f}, c = {c:.4f})")
    obs_d = {nm: obs[nm].toarray() for nm in OBS}
    Cex, plat = exact_C(H.toarray(), obs_d, T_GRID)
    g3_exact = {}
    for nm in OBS:
        Cm = Cty[nm].mean(axis=0)
        dev = np.max(np.abs(Cm.real - Cex[nm])) / Cex[nm][0]
        imax = np.max(np.abs(Cm.imag)) / Cex[nm][0]
        gate(f"G2 typicality vs exact C_{nm}(t) (L=16, R={R_VECS})",
             dev, 0.05)
        log(f"        C_{nm}(0) exact = {Cex[nm][0]:.6f}, plateau = "
            f"{plat[nm]:.6f}, max|Im C_typ|/C(0) = {imax:.2e}")
        g3_exact[nm] = (Cex[nm] - plat[nm]) / (Cex[nm][0] - plat[nm])

    # ---- G3 (soft): FT of stored L=16 pooled pairs vs exact connected shape
    f16 = "eth_untw_L16_lam1.25.npz"
    if os.path.exists(f16):
        ft16 = eth_ft(f16, T_GRID, fam="untw W-")
        mask = T_GRID <= 20.0
        for nm in OBS:
            dev = np.max(np.abs(ft16[nm]["curve"][mask] - g3_exact[nm][mask]))
            gate(f"G3 L=16 pair-FT vs exact connected shape, {nm} "
                 f"(t<=20, {ft16[nm]['npairs']} pairs)", dev, 0.20,
                 hard=False)
    else:
        log(f"  [WARN] {f16} not found; skipping G3")

    log(f"\nGATES: {'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
    return not FAILS


# -------------------------------------------------------------- production

def run_production(L, eth_curves):
    log("\n" + "=" * 72)
    log(f"PRODUCTION  L = {L},  lambda = {LAMBDA}")
    log("=" * 72)
    t0 = time.time()
    st = fast_states(L)
    ch = make_chain(L, st)
    D = ch.D
    log(f"  D = {D}  ({time.time() - t0:.0f}s enumeration+chain)")
    H = build_H_sparse(L, LAMBDA, st)
    log(f"  H nnz = {H.nnz}  ({time.time() - t0:.0f}s)")
    obs = untwisted_observables(ch)
    log(f"  observables built  ({time.time() - t0:.0f}s)")
    e0, e1 = spectral_bounds(H)
    a, c = 0.5 * (e1 - e0) * 1.02 + 1e-9, 0.5 * (e0 + e1)
    log(f"  Lanczos bounds: [{e0:.6f}, {e1:.6f}]  ->  a = {a:.4f}, "
        f"c = {c:.4f};  ~{int(a * T_MAX)}+ Chebyshev terms total")

    C0_exact = {nm: float(sp.linalg.norm(obs[nm]) ** 2 / D) for nm in OBS}
    trO = {nm: float(np.real(obs[nm].diagonal().sum()) / D) for nm in OBS}
    for nm in OBS:
        log(f"  exact C_{nm}(0) = Tr O^2/D = {C0_exact[nm]:.6f},  "
            f"Tr O/D = {trO[nm]:.6f}")

    Cty, nmv, _ = typicality_C(H, obs, T_GRID, D, R=R_VECS, seed=SEED,
                               a=a, c=c, label=f"L={L}")
    elapsed = time.time() - t0
    log(f"  done: {nmv} block matvecs, {elapsed:.0f}s total")

    data = {"t": T_GRID, "L": L, "D": D, "lam": LAMBDA, "R": R_VECS,
            "Emin": e0, "Emax": e1, "seconds": elapsed}
    for nm in OBS:
        Cm = Cty[nm].mean(axis=0)
        Cse = Cty[nm].std(axis=0) / np.sqrt(R_VECS)
        late = T_GRID >= 60.0
        Cinf = float(Cm[late].real.mean())
        data[f"C_{nm}_re"] = Cty[nm].real
        data[f"C_{nm}_im"] = Cty[nm].imag
        data[f"Cmean_{nm}"] = Cm
        data[f"Cse_{nm}"] = np.abs(Cse)
        data[f"C0exact_{nm}"] = C0_exact[nm]
        data[f"trO_{nm}"] = trO[nm]
        data[f"Cinf_{nm}"] = Cinf
        # typicality check at t = 0
        log(f"  C_{nm}(0): typ {Cm[0].real:.6f} vs exact "
            f"{C0_exact[nm]:.6f}  (rel dev "
            f"{abs(Cm[0].real - C0_exact[nm]) / C0_exact[nm]:.2e});  "
            f"plateau est (t>=60) = {Cinf:.6f}")
    for fam, tag in (("untw W-", "Wm"), ("untw W+", "Wp")):
        for nm in OBS:
            e = eth_curves[fam][nm]
            data[f"eth22_{tag}_{nm}"] = e["curve"]
            data[f"eth22_{tag}_{nm}_meta"] = np.array(
                [e["S0"], e["npairs"], e["om_min"], e["om_max"]])

    # summary: normalized connected typicality vs L=22 ETH FT (W- blocks)
    log(f"\n  --- summary L = {L}: normalized connected C(t) vs "
        f"C_ETH(t) from L=22 W- pairs ---")
    for nm in OBS:
        Cm = data[f"Cmean_{nm}"].real
        Cinf = data[f"Cinf_{nm}"]
        chat = (Cm - Cinf) / (Cm[0] - Cinf)
        eth = data[f"eth22_Wm_{nm}"]
        devs = []
        for tlo, thi in ((1.0, 5.0), (5.0, 20.0), (20.0, T_MAX)):
            m = (T_GRID >= tlo) & (T_GRID <= thi)
            devs.append(f"{np.max(np.abs(chat - eth)[m]):.4f} (t in "
                        f"[{tlo:g},{thi:g}])")
        log(f"    {nm}: max|Chat - C_ETH| = " + ", ".join(devs))
        data[f"Chat_{nm}"] = chat

    fname = f"eth_dyn_L{L}_lam{LAMBDA}.npz"
    np.savez_compressed(fname, **data)
    log(f"  -> {fname}")
    return elapsed


# -------------------------------------------------------------------- plot

def make_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    files = [(Lp, f"eth_dyn_L{Lp}_lam{LAMBDA}.npz") for Lp in (26, 28)]
    files = [(Lp, f) for Lp, f in files if os.path.exists(f)]
    if not files:
        log("no production npz found")
        return
    zref = np.load(files[0][1])
    t = zref["t"]
    for ax, nm in zip(axes, OBS):
        for Lp, f in files:
            z = np.load(f)
            Cm = z[f"Cmean_{nm}"].real
            Cinf = float(z[f"Cinf_{nm}"])
            se = z[f"Cse_{nm}"] / (Cm[0] - Cinf)
            chat = (Cm - Cinf) / (Cm[0] - Cinf)
            ln = ax.plot(t[1:], chat[1:], lw=1.6,
                         label=f"typicality L={Lp}")[0]
            ax.fill_between(t[1:], chat[1:] - se[1:], chat[1:] + se[1:],
                            alpha=0.25, color=ln.get_color())
        ax.plot(t[1:], zref[f"eth22_Wm_{nm}"][1:], "k--", lw=1.4,
                label=r"FT of $|f|^2$ (L=22 W$-$ pairs)")
        ax.set_xscale("log")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlabel("t")
        ax.set_title(nm)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$\hat C(t) = (C - C_\infty)/(C(0) - C_\infty)$")
    plt.suptitle(f"Infinite-T autocorrelators, untwisted chain, "
                 f"$\\lambda$={LAMBDA}: typicality+Chebyshev vs ETH FT")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("eth_dynamics_minimal.png", dpi=140, bbox_inches="tight")
    log("wrote eth_dynamics_minimal.png")


# -------------------------------------------------------------------- main

if __name__ == "__main__":
    if "--plot" in sys.argv:
        make_plot()
        sys.exit(0)

    ok = run_gates()
    if "--production" not in sys.argv:
        sys.exit(0 if ok else 1)
    if not ok:
        log("ABORT: hard gate failed; not running production.")
        sys.exit(1)

    log("\nLoading L=22 pooled pairs and building C_ETH(t) ...")
    t0 = time.time()
    eth_curves = {fam: eth_ft("eth_untw_L22_lam1.25.npz", T_GRID, fam=fam)
                  for fam in ("untw W-", "untw W+")}
    for nm in OBS:
        e = eth_curves["untw W-"][nm]
        log(f"  W- {nm}: {e['npairs']} pairs, omega in "
            f"[{e['om_min']:.2e}, {e['om_max']:.2f}]")
    log(f"  ({time.time() - t0:.0f}s)")

    el26 = run_production(26, eth_curves)
    if el26 < 3600 * 5:
        run_production(28, eth_curves)
    else:
        log("skipping L=28 (L=26 took too long)")
    make_plot()
    log("\nDONE.")
