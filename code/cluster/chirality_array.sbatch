#!/bin/bash
# CHIRALITY (R_kin) campaign: one SOURCE MOMENTUM k per array task.
# Array index = k = 1..L-1; SKIP k = L/2 (momentum pi, excluded to match
# fib_chirality_lowmem.measure) -> e.g. --array=1-10,12-21 for L=22.
# Each task builds the untwisted W-source block + twisted target sectors 2,3 at
# m = 5k+2, 5k+3 (frugal character basis + window-only eigenvectors) and applies
# the graded seam MATRIX-FREE -- the ~66%-dense O_s is NEVER materialized (that
# was the seam-prebuild OOM); it writes chirality_L{L}_k{k}.npz with the four
# windowed strengths s{2,3}{b,d}.  NO seam prebuild / dependency: each task
# rebuilds the cheap sparse chain + insertions itself.
#
# Submit (matrix-free, no dependency):
#   sbatch --export=ALL,FIB_L=22 --array=1-10,12-21 chirality_array.sbatch
# Then reduce:  python fib_chirality_lowmem.py reduce 22
#
# MEMORY per size (as-run 2026-07-31): L<=22 fits 64G; L=24 needs ~150G
# (build_Wtau returns a DENSE W ~ D_u^2 = 34 GB at L=24 -- OOM'd at 64G);
# L=26 would need ~236 GB for W (submit --mem=0 whole node, or sparsify
# build_Wtau first).  Override at submit, e.g.  --mem=150G  for L=24.
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=chirArr
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --output=chirArr_%A_%a.out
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
echo "node $(hostname) | CHIRALITY L=$FIB_L k=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python fib_chirality_lowmem.py block "$FIB_L" "$SLURM_ARRAY_TASK_ID"
echo "finished chirality L=$FIB_L k=$SLURM_ARRAY_TASK_ID $(date)"
