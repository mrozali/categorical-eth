#!/bin/bash
# ===================== OBSOLETE (2026-07-31) =====================
# The matrix-free fib_chirality_lowmem.py NO LONGER builds/caches the graded
# seam (O_s is ~66% dense -> applied matrix-free per task).  This prebuild is
# UNUSED; submit chirality_array.sbatch directly (no dependency).  Kept for
# provenance only.
# =================================================================
# CHIRALITY campaign, step 1 of 2: prebuild the seam-insertion cache for
# boundary size FIB_L (the graded_averages 5L-term orbit sum -- the per-L
# bottleneck: ~71 s at L=18, scales steeply with D_tw and 5L).  Writes
# chirality_seam_L{L}_{s2b,s3b,s2d,s3d}.npz, which the k-array then LOADS
# (so graded_averages is paid once, not once per source momentum).
#
# Submit:  sbatch --export=ALL,FIB_L=26 chirality_seam.sbatch
# then the array with a dependency (see chirality_array.sbatch).
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=chirSeam
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --output=chirSeam_%j.out
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=BEGIN,END,FAIL
set -e
module purge
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
export OPENBLAS_NUM_THREADS=48
export FLEXIBLAS_NUM_THREADS=48
export PYTHONUNBUFFERED=1
: "${FIB_L:=26}"
cd ${CATETH_ROOT}/chirality
echo "node $(hostname) | seam prebuild L=$FIB_L | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python fib_chirality_lowmem.py seam "$FIB_L"
echo "finished seam L=$FIB_L $(date)"
