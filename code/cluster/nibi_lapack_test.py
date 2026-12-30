"""Nibi smoke, part 2: LAPACK at the L=22 block size (D = 47.7k, D^2 > 2^31 elements, LP64 FlexiBLAS) and thread-scaling calibration.
 (1) evd with vectors at D = 13100 (the laptop L=20 block): wall time vs the M4 laptop.
 (2) evr, lowest 32 eigenpairs, at D = 47700 (full tridiagonalization = the dominant cost of the L=22 eigh):
     time and residual ||A v - lambda v|| through a structured matvec (A = diag + rank 2), so a silent 32-bit overflow would show up."""
import numpy as np, scipy.linalg as sl, time, sys, os
try:
    import resource
    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
except Exception:
    rss = lambda: float("nan")
n1 = int(sys.argv[1]) if len(sys.argv) > 1 else 13100
n2 = int(sys.argv[2]) if len(sys.argv) > 2 else 47700
print("threads:", {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, flush=True)

def structured(N, seed):
    rng = np.random.default_rng(seed); d = rng.standard_normal(N); u = rng.standard_normal(N) / np.sqrt(N); w = rng.standard_normal(N) / np.sqrt(N)
    A = np.zeros((N, N), order="F")
    for i0 in range(0, N, 2048):
        i1 = min(N, i0 + 2048)
        A[i0:i1, :] = 0.7 * np.outer(u[i0:i1], u) + 0.4 * np.outer(w[i0:i1], w)
    A[np.arange(N), np.arange(N)] += d
    return A, d, u, w
def mv(d, u, w, v): return d[:, None] * v + 0.7 * np.outer(u, u @ v) + 0.4 * np.outer(w, w @ v)

t = time.time(); A, d, u, w = structured(n1, 1); print(f"build D={n1}: {time.time()-t:.1f} s", flush=True)
t = time.time(); E, V = sl.eigh(A, driver="evd", overwrite_a=True, check_finite=False); dt = time.time() - t
print(f"EVD_WITH_VECTORS D={n1}: {dt:.1f} s, residual {np.abs(mv(d,u,w,V[:, :64]) - V[:, :64] * E[:64]).max():.2e}, orth {abs(V[:, :64].T @ V[:, :64] - np.eye(64)).max():.1e}, peak RSS {rss():.0f} MB", flush=True)
del A, V
t = time.time(); A, d, u, w = structured(n2, 2); print(f"build D={n2}: {time.time()-t:.1f} s ({A.nbytes/2**30:.1f} GiB)", flush=True)
t = time.time(); E, V = sl.eigh(A, driver="evr", subset_by_index=[0, 31], overwrite_a=True, check_finite=False); dt = time.time() - t
res = np.abs(mv(d, u, w, V) - V * E).max()
print(f"EVR_SUBSET32 D={n2}: {dt:.1f} s, residual {res:.2e}, orth {abs(V.T @ V - np.eye(32)).max():.1e}, peak RSS {rss():.0f} MB", flush=True)
assert res < 1e-8, "LAPACK large-matrix test FAILED"
print("LAPACK_BIG_OK", flush=True)
