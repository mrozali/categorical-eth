"""ILP64 complex-Hermitian eigensolver (zheevr) via ctypes -> libflexiblas64.

Drop-in for scipy.linalg.eigh(driver="evr") for block dims ABOVE the LP64
int32 index-overflow wall: when N > 46341 (i.e. N**2 > 2**31) the 32-bit
integer index arithmetic inside an LP64 LAPACK overflows and segfaults. This
module calls the 64-bit-integer FlexiBLAS build (libflexiblas64.so, plain
Fortran symbol zheevr_ with int64 args) so those dims work.

Below the threshold, keep using scipy (fib_eth_lowmem dispatches on nb).

Two load-time subtleties, both handled here:
  * RTLD_DEEPBIND is REQUIRED: numpy has already loaded the LP64 FlexiBLAS, and
    without DEEPBIND the ILP64 frontend's internal calls get interposed by the
    LP64 symbols -> segfault on dlopen. DEEPBIND makes it prefer its own.
  * gfortran hidden CHARACTER lengths (size_t) must be appended for the three
    char*1 args (JOBZ, RANGE, UPLO), else the call segfaults.

Validated to machine precision vs LP64 scipy at small N (ilp64_zheevr_probe.py):
eigenvalues ~1e-13, ||A - Z W Z^H||/||A|| ~1e-13, orthonormality ~1e-13.
"""
import ctypes as C
import os

import numpy as np

# N**2 > 2**31 overflows LP64 int32 indexing; sqrt(2**31) = 46340.95
ILP64_THRESHOLD = 46341

_FLEXIBLAS64 = os.environ.get(
    "FLEXIBLAS64_SO",
    "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/"
    "flexiblascore/3.3.1/lib/libflexiblas64.so",
)

INT = C.c_int64
_p = lambda a: a.ctypes.data_as(C.c_void_p)   # numpy array -> void*
_fn = None


def _zheevr():
    global _fn
    if _fn is None:
        lib = C.CDLL(_FLEXIBLAS64, mode=C.RTLD_LOCAL | os.RTLD_DEEPBIND)
        _fn = lib.zheevr_
        _fn.restype = None
        _zheevr._lib = lib          # keep a ref so it is not unloaded
    return _fn


def eigh_ilp64(A, overwrite_a=True, check_finite=False, jobz=b"V", uplo=b"L"):
    """Full spectrum of complex-Hermitian A via ILP64 zheevr.

    Returns (w, V): eigenvalues ascending, eigenvectors as columns of V,
    matching scipy.linalg.eigh(A, driver="evr").
    """
    fn = _zheevr()
    n = A.shape[0]
    # zheevr is column-major: need Fortran order. Copies a C-order input
    # (unavoidable transient ~N**2); reuses storage if already F-order complex128.
    A = np.array(A, dtype=np.complex128, order="F",
                 copy=not (overwrite_a and A.flags.f_contiguous
                           and A.dtype == np.complex128))

    jobz_ = C.c_char(jobz); range_ = C.c_char(b"A"); uplo_ = C.c_char(uplo)
    N = INT(n); LDA = INT(n); LDZ = INT(n)
    VL = C.c_double(0.0); VU = C.c_double(0.0)
    IL = INT(1); IU = INT(n)
    ABSTOL = C.c_double(0.0)          # <=0 -> default EPS*||T|| (near machine)
    M = INT(0)
    W = np.empty(n, dtype=np.float64)
    Z = np.empty((n, n), dtype=np.complex128, order="F")
    ISUPPZ = np.empty(2 * n, dtype=np.int64)
    INFO = INT(0)
    L1 = C.c_size_t(1)               # gfortran hidden CHARACTER lengths (x3)

    def call(WORK, LWORK, RWORK, LRWORK, IWORK, LIWORK):
        fn(C.byref(jobz_), C.byref(range_), C.byref(uplo_), C.byref(N),
           _p(A), C.byref(LDA), C.byref(VL), C.byref(VU), C.byref(IL),
           C.byref(IU), C.byref(ABSTOL), C.byref(M), _p(W), _p(Z),
           C.byref(LDZ), _p(ISUPPZ), _p(WORK), C.byref(LWORK), _p(RWORK),
           C.byref(LRWORK), _p(IWORK), C.byref(LIWORK), C.byref(INFO),
           L1, L1, L1)

    # workspace query
    WORK = np.empty(1, np.complex128); RWORK = np.empty(1, np.float64)
    IWORK = np.empty(1, np.int64)
    call(WORK, INT(-1), RWORK, INT(-1), IWORK, INT(-1))
    if INFO.value != 0:
        raise RuntimeError(f"zheevr workspace query INFO={INFO.value}")
    lwork = int(WORK[0].real); lrwork = int(RWORK[0]); liwork = int(IWORK[0])

    WORK = np.empty(max(1, lwork), np.complex128)
    RWORK = np.empty(max(1, lrwork), np.float64)
    IWORK = np.empty(max(1, liwork), np.int64)
    call(WORK, INT(lwork), RWORK, INT(lrwork), IWORK, INT(liwork))
    if INFO.value != 0:
        raise RuntimeError(f"zheevr compute INFO={INFO.value}")
    m = M.value
    return W[:m], Z[:, :m]
