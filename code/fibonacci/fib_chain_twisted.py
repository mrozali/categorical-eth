"""
Tau-twisted sector for the Fibonacci anyon chain.

The tau-twisted Hilbert space at L physical sites = the untwisted Hilbert
space at L+1 sites (i.e. with one extra tau defect anyon at the seam).
The Hamiltonian acts on the L PHYSICAL sites only, so it equals the L+1 site
untwisted H minus the local term at the defect site.

W_tau commutes with H_twisted because it commutes with every P_i^(1).
W_tau eigenvalues are {+phi, -1/phi} with multiplicities F_L and F_{L+2}.

For L=22: dim = Lucas(23) = 64,079 ; W blocks 17,711 and 46,368.

We use sparse shift-invert Lanczos to get a window of eigenvalues per W block.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from numba import njit
import os, time, sys

sys.path.insert(0, ".")
from fib_chain_L22 import (
    Fttt_t, fib_states_int, build_Wtau,
    _bit, _search,
)

phi = (1 + np.sqrt(5)) / 2


@njit(cache=True)
def _H_twisted_entries(M, x_int, states_int, F, lam, defect,
                       out_rows, out_cols, out_vals, count):
    """H entries from state x_int on length-M chain, skipping site = defect."""
    x = np.empty(M, dtype=np.int8)
    for i in range(M):
        x[i] = _bit(x_int, i)
    si = _search(states_int, x_int)
    # 1-site terms
    for i in range(M):
        if i == defect:
            continue
        ip = i - 1
        if ip < 0: ip = M - 1
        ipp = i + 1
        if ipp == M: ipp = 0
        ap = x[ip]; an = x[ipp]; ac = x[i]
        if ap == 0 and an == 0:
            out_rows[count] = si; out_cols[count] = si
            out_vals[count] = -1.0; count += 1
        elif ap == 0 or an == 0:
            pass
        else:
            for ac_new in range(2):
                y_int = (x_int & ~(np.int64(1) << i)) | (np.int64(ac_new) << i)
                sj = _search(states_int, y_int)
                if sj >= 0:
                    out_rows[count] = sj; out_cols[count] = si
                    out_vals[count] = -F[ac_new, 0] * F[ac, 0]; count += 1
    # NNN: P_i P_{i+1}, skip if either site is the defect
    if lam != 0.0:
        i_states = np.empty(2, dtype=np.int64)
        i_amps = np.empty(2, dtype=np.float64)
        for i in range(M):
            ipp = i + 1
            if ipp == M: ipp = 0
            if i == defect or ipp == defect:
                continue
            ip = i - 1
            if ip < 0: ip = M - 1
            ap = x[ip]; an = x[ipp]; ac = x[i]
            n_int = 0
            if ap == 0 and an == 0:
                i_states[0] = x_int; i_amps[0] = 1.0; n_int = 1
            elif ap == 0 or an == 0:
                continue
            else:
                for ac_new in range(2):
                    y_int = (x_int & ~(np.int64(1) << i)) | (np.int64(ac_new) << i)
                    i_states[n_int] = y_int
                    i_amps[n_int] = F[ac_new, 0] * F[ac, 0]
                    n_int += 1
            for k in range(n_int):
                y_int = i_states[k]; amp = i_amps[k]
                yp = _bit(y_int, ipp - 1 if ipp > 0 else M - 1)
                yn = _bit(y_int, ipp + 1 if ipp < M - 1 else 0)
                yc = _bit(y_int, ipp)
                if yp == 0 and yn == 0:
                    sj = _search(states_int, y_int)
                    if sj >= 0:
                        out_rows[count] = sj; out_cols[count] = si
                        out_vals[count] = lam * amp; count += 1
                elif yp == 0 or yn == 0:
                    pass
                else:
                    for yc_new in range(2):
                        z_int = (y_int & ~(np.int64(1) << ipp)) | (np.int64(yc_new) << ipp)
                        sj = _search(states_int, z_int)
                        if sj >= 0:
                            out_rows[count] = sj; out_cols[count] = si
                            out_vals[count] = lam * amp * F[yc_new, 0] * F[yc, 0]
                            count += 1
    return count


def build_H_twisted(L_phys, lam, states_int, defect=None):
    M = L_phys + 1
    if defect is None: defect = L_phys
    N = states_int.size
    cap = N * 8 * M
    rows = np.empty(cap, dtype=np.int64)
    cols = np.empty(cap, dtype=np.int64)
    vals = np.empty(cap, dtype=np.float64)
    # JIT warmup
    _ = _H_twisted_entries(M, states_int[0], states_int, Fttt_t, lam, defect,
                           rows, cols, vals, 0)
    count = 0
    t0 = time.time()
    for si in range(N):
        count = _H_twisted_entries(M, states_int[si], states_int, Fttt_t, lam, defect,
                                    rows, cols, vals, count)
    print(f"  H_twisted loop: {time.time()-t0:.1f}s, raw nnz = {count}")
    H = sp.csr_matrix((vals[:count], (rows[:count], cols[:count])), shape=(N, N))
    H = 0.5 * (H + H.T)
    return H


def unfold_local(e, deg=7, edge_drop=0.05):
    e = np.sort(np.real(e)); n = len(e)
    if n < deg + 5: return np.array([])
    lo = int(edge_drop * n); hi = n - lo
    e_in = e[lo:hi]
    k_in = np.arange(lo, hi, dtype=float)
    coeffs = np.polyfit(e_in, k_in, deg)
    xi = np.polyval(coeffs, e_in)
    s = np.diff(xi); s = s[s > 0]
    return s / np.mean(s) if len(s) else s


def ratios_local(e, edge_drop=0.05):
    e = np.sort(np.real(e)); n = len(e)
    lo = int(edge_drop * n); hi = n - lo
    if hi - lo < 6: return np.array([])
    s = np.diff(e[lo:hi])
    if len(s) < 2: return np.array([])
    r = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    return r[np.isfinite(r)]


def reflect_link_int(s_int, M, D):
    """Reflection of a link-string around defect site D: i -> (2D - i) mod M."""
    new_int = 0
    for i in range(M):
        bit = (s_int >> i) & 1
        j = (2 * D - i) % M
        new_int |= bit << j
    return new_int


def build_parity_op(states_int, M, D):
    """Sparse permutation matrix for reflection around defect D."""
    N = states_int.size
    idx = {int(s): i for i, s in enumerate(states_int)}
    rows = np.empty(N, dtype=np.int64)
    cols = np.arange(N, dtype=np.int64)
    for si in range(N):
        s = int(states_int[si])
        sr = reflect_link_int(s, M, D)
        rows[si] = idx[sr]
    vals = np.ones(N, dtype=np.float64)
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))


def run_dense(L_phys, lam=1.25):
    """Full dense diagonalization with W_tau and parity resolution."""
    M = L_phys + 1
    D = L_phys  # defect site
    print(f"=== twisted L_phys = {L_phys} (chain length M = {M}, defect at {D}), DENSE ===")
    states_int = fib_states_int(M)
    N = states_int.size
    print(f"  dim = {N}  (Lucas({M}))")
    H = build_H_twisted(L_phys, lam, states_int)
    print(f"  H nnz = {H.nnz}")

    Wpath = f"Wtau_L{M}.npz"
    if os.path.exists(Wpath):
        print(f"  loading W_tau from {Wpath}")
        W = sp.load_npz(Wpath)
    else:
        print(f"  building W_tau at chain length {M} ...")
        W = build_Wtau(M, states_int, verbose=False)
        sp.save_npz(Wpath, W)
    print(f"  W nnz = {W.nnz}")

    # verify [H, W] = 0
    rng = np.random.default_rng(0); v = rng.standard_normal(N)
    HW = H @ (W @ v); WH = W @ (H @ v)
    print(f"  [H, W] on random v: {np.linalg.norm(HW - WH) / np.linalg.norm(HW):.2e}")

    # build parity operator around defect
    P = build_parity_op(states_int, M, D)
    HP = H @ P; PH = P @ H
    print(f"  [H, P] on random v: {np.linalg.norm(HP @ v - PH @ v) / np.linalg.norm(HP @ v):.2e}")
    WP = W @ P; PW = P @ W
    print(f"  [W, P] on random v: {np.linalg.norm(WP @ v - PW @ v) / np.linalg.norm(WP @ v):.2e}")

    print("  full eigendecomp of W (dense)...")
    Wd = W.toarray()
    wvals, wvecs = la.eigh(0.5 * (Wd + Wd.T))
    plus_mask = wvals > 0
    print(f"  W eigenvalues: +phi count = {plus_mask.sum()}, -1/phi count = {(~plus_mask).sum()}")
    Vplus = wvecs[:, plus_mask]
    Vminus = wvecs[:, ~plus_mask]

    # Within each W block, diagonalize parity and split by P = +/-1
    results = {}
    for V_w, wlab in ((Vplus, +1), (Vminus, -1)):
        Pb = V_w.T @ (P @ V_w); Pb = 0.5 * (Pb + Pb.T)
        pvals, pvecs = la.eigh(Pb)
        for sign, mask in ((+1, pvals > 0), (-1, pvals < 0)):
            V_wp = V_w @ pvecs[:, mask]
            if V_wp.shape[1] == 0: continue
            Hb = V_wp.T @ (H @ V_wp); Hb = 0.5 * (Hb + Hb.T)
            ev = la.eigvalsh(Hb)
            results[(wlab, sign)] = ev
            print(f"  (W={wlab:+d}, parity={sign:+d}): dim = {V_wp.shape[1]}, "
                  f"E in [{ev[0]:.4f}, {ev[-1]:.4f}]")
    # cache spectra
    save_dict = {f"{wlab}_{plab}": ev for (wlab, plab), ev in results.items()}
    np.savez(f"spectra_twisted_dense_L{L_phys}.npz", **save_dict)
    print(f"  cached spectra to spectra_twisted_dense_L{L_phys}.npz")
    return results


def run_sparse_window(L_phys, lam=1.25, n_shifts=10, k_per_shift=400):
    """Shift-invert Lanczos to get a bulk window of eigenvalues per (W, parity) block."""
    M = L_phys + 1
    D = L_phys  # defect site
    print(f"=== twisted L_phys = {L_phys}, SPARSE shift-invert ===")
    states_int = fib_states_int(M)
    N = states_int.size
    print(f"  dim = {N}")
    H = build_H_twisted(L_phys, lam, states_int)
    print(f"  H nnz = {H.nnz}")

    Wpath = f"Wtau_L{M}.npz"
    if os.path.exists(Wpath):
        W = sp.load_npz(Wpath)
        print(f"  loaded W_tau from {Wpath}, nnz = {W.nnz}")
    else:
        print(f"  building W_tau at chain length {M} ...")
        t0 = time.time()
        W = build_Wtau(M, states_int, verbose=True)
        sp.save_npz(Wpath, W)
        print(f"  built and cached W_tau in {time.time()-t0:.1f}s")

    print("  building parity-around-defect operator ...")
    P = build_parity_op(states_int, M, D)

    rng = np.random.default_rng(0); v = rng.standard_normal(N)
    HW = H @ (W @ v); WH = W @ (H @ v)
    print(f"  [H, W] on random v: {np.linalg.norm(HW - WH) / np.linalg.norm(HW):.2e}")
    HP_v = H @ (P @ v); PH_v = P @ (H @ v)
    print(f"  [H, P] on random v: {np.linalg.norm(HP_v - PH_v) / np.linalg.norm(HP_v):.2e}")

    print("  estimating spectrum bounds ...")
    t0 = time.time()
    e_low = spla.eigsh(H, k=1, which='SA', return_eigenvectors=False, tol=1e-3)[0]
    e_high = spla.eigsh(H, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0]
    print(f"  E in [{e_low:.4f}, {e_high:.4f}]  ({time.time()-t0:.1f}s)")

    margin = 0.05 * (e_high - e_low)
    shifts = np.linspace(e_low + margin, e_high - margin, n_shifts)

    # Storage by (W, parity) sub-block
    buckets = {(+1, +1): [], (+1, -1): [], (-1, +1): [], (-1, -1): []}
    spec_path = f"spectra_twisted_L{L_phys}.npz"

    for j, sigma in enumerate(shifts):
        t0 = time.time()
        try:
            evs, vecs = spla.eigsh(H, k=k_per_shift, sigma=sigma, mode='normal',
                                    return_eigenvectors=True, tol=1e-6, maxiter=8000)
        except Exception as e:
            print(f"  shift {j+1}/{len(shifts)}  sigma={sigma:+.3f}: failed ({e})")
            continue
        Wv = W @ vecs
        Pv = P @ vecs
        w_exps = np.einsum('ij,ij->j', vecs, Wv)
        p_exps = np.einsum('ij,ij->j', vecs, Pv)
        n_per_bucket = {k: 0 for k in buckets}
        for idx in range(len(evs)):
            wlab = +1 if w_exps[idx] > 0 else -1
            plab = +1 if p_exps[idx] > 0 else -1
            buckets[(wlab, plab)].append(evs[idx])
            n_per_bucket[(wlab, plab)] += 1
        elapsed = time.time() - t0
        print(f"  shift {j+1}/{len(shifts)} sigma={sigma:+.3f}: "
              f"{len(evs)} evs  "
              f"(++:{n_per_bucket[(+1,+1)]}, +-:{n_per_bucket[(+1,-1)]}, "
              f"-+:{n_per_bucket[(-1,+1)]}, --:{n_per_bucket[(-1,-1)]})  "
              f"in {elapsed:.1f}s")
        # Save partial spectra after each shift in case of interruption
        save_obj = {f"{wl}_{pl}": np.array(sorted(set(buckets[(wl, pl)])))
                    for (wl, pl) in buckets}
        np.savez(spec_path, **save_obj)

    results = {k: np.array(sorted(set(v))) for k, v in buckets.items() if v}
    return results


def plot_results(L_phys, results, tag=""):
    """results is a dict (W, P) -> eigenvalues array."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Aggregate by W only (sum over parity)
    plus_s = []; minus_s = []; plus_r = []; minus_r = []
    for (wlab, sign), ev in results.items():
        s = unfold_local(ev); r = ratios_local(ev)
        if wlab == +1:
            plus_s.append(s); plus_r.append(r)
        else:
            minus_s.append(s); minus_r.append(r)
        print(f"  (W={wlab:+d}, P={sign:+d}): {len(ev)} levels, "
              f"<r> = {np.mean(r):.4f}")
    s_plus = np.concatenate(plus_s); r_plus = np.concatenate(plus_r)
    s_minus = np.concatenate(minus_s); r_minus = np.concatenate(minus_r)
    print(f"\n+phi total: {len(s_plus)} spacings, <r> = {np.mean(r_plus):.4f}")
    print(f"-1/phi total: {len(s_minus)} spacings, <r> = {np.mean(r_minus):.4f}")

    s_grid = np.linspace(0.001, 4, 500)
    GOE = (np.pi / 2) * s_grid * np.exp(-np.pi / 4 * s_grid ** 2)
    Pois = np.exp(-s_grid)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, sd, rd, color, title in [
        (axes[0], s_plus, r_plus, "mediumpurple",
         r"$W_\tau = +\varphi$  ($\tau$-twisted, vacuum-charge)"),
        (axes[1], s_minus, r_minus, "teal",
         r"$W_\tau = -1/\varphi$  ($\tau$-twisted, $\tau$-charge)"),
    ]:
        ax.hist(sd, bins=60, range=(0, 4), density=True, alpha=0.6, color=color,
                label=f"{len(sd)} spacings,  $\\langle r\\rangle={np.mean(rd):.4f}$")
        ax.plot(s_grid, GOE, 'b-', lw=2.5, label=r"single GOE ($\langle r\rangle=0.5307$)")
        ax.plot(s_grid, Pois, 'r--', lw=1.4, label="Poisson")
        ax.set_xlim(0, 4); ax.set_ylim(0, 0.95)
        ax.set_xlabel("s"); ax.set_ylabel("P(s)")
        ax.set_title(title, fontsize=12)
        ax.legend(loc="upper right", fontsize=10); ax.grid(alpha=0.25)
    plt.suptitle(f"L_phys = {L_phys} Fibonacci chain, $\\tau$-twisted PBC, "
                 f"$\\lambda$=1.25 {tag}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"fib_twisted_L{L_phys}.png", dpi=140, bbox_inches="tight")
    print(f"  saved fib_twisted_L{L_phys}.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dense"
    L_phys = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    if mode == "dense":
        results = run_dense(L_phys, lam=1.25)
        plot_results(L_phys, results, tag="(dense)")
    else:
        n_shifts = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        k_per = int(sys.argv[4]) if len(sys.argv) > 4 else 400
        results = run_sparse_window(L_phys, lam=1.25,
                                    n_shifts=n_shifts, k_per_shift=k_per)
        plot_results(L_phys, results, tag="(sparse)")
