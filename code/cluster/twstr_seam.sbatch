#!/bin/bash
# ===================== OBSOLETE (2026-07-31) =====================
# The matrix-free eth_twisted_string_lowmem.py NO LONGER builds/caches the
# graded seam (O_s is ~66% dense -> applied matrix-free per task).  This
# prebuild is UNUSED; submit twstr_array.sbatch directly (no dependency).
# Kept for provenance only.
# =================================================================
# TWISTED-STRING campaign, step 1 of 2:
# prebuild the spin-graded seam cache for boundary size FIB_L (the
# twisted_graded 5L-term T-orbit sum -- the per-L bottleneck, same character
# as the chirality seam insertion but now BOTH ends live on the twisted
# chain).  Writes eth_twstr_seam_L{L}_s{s}.npz for s = 0..4, which the
# (m, s)-array then LOADS (so twisted_graded is paid once, not once per task).
#
# Submit:  sbatch --export=ALL,FIB_L=26 twstr_seam.sbatch
# then the array with a dependency (see twstr_array.sbatch).
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=twstrSeam
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --output=twstrSeam_%j.out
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
echo "node $(hostname) | twstr seam prebuild L=$FIB_L | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python eth_twisted_string_lowmem.py seam "$FIB_L"
echo "finished twstr seam L=$FIB_L $(date)"
