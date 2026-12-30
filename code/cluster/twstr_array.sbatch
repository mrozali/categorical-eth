#!/bin/bash
# TWISTED-STRING campaign: one (SOURCE MOMENTUM m, GRADE s) pair per
# array task.  block_list(L) in eth_twisted_string_lowmem.py enumerates the 9
# connected sector pairs of the selection map (1->1,2->2,3->3 at s=0; 2->3 at
# s=1; 3->2 at s=4; 1->2,3->1 at s=2; 1->3,2->1 at s=3) x L source momenta each
# = 9*L tasks; array index = position in that list (SLURM_ARRAY_TASK_ID indexes
# block_list(L) directly -- no need to pass m/s).  For the headline chiral vs
# neutral comparison run only the targeted subset (L=26: --array=26-51,78-103
# = neutral 2->2 [idx 26-51] + charged chiral 2->3 [idx 78-103], 52 tasks).
#
# Each task diagonalizes BOTH twisted blocks (momentum m and m+s) via the frugal
# character basis + window-only eigenvectors and applies the graded O_s
# MATRIX-FREE -- the ~66%-dense O_s is NEVER materialized (that was the
# seam-prebuild OOM); it writes eth_twstr_L{L}_m{m}_s{s}.npz.  NO seam prebuild /
# dependency: each task rebuilds the cheap sparse chain + string itself.
#
# Submit (matrix-free, no dependency):
#   sbatch --export=ALL,FIB_L=22 --array=0-197 twstr_array.sbatch          # full 9L
#   sbatch --mem=0 --export=ALL,FIB_L=26 --array=26-51,78-103 twstr_array.sbatch
# Then reduce:  python eth_twisted_string_lowmem.py reduce 26
#
# MEMORY/TIME per size (as-run 2026-07-31): L<=24 fits 64G, ~seconds--minutes/task;
# L=26 peaks ~105 GB (two character bases + window blocks) and runs ~4-5 h/task
# (the D-inner matrix-free GEMM dominates) -- submit --mem=0 (whole node), and the
# 6h TIME limit is the binding constraint at L=26 (watch for TIMEOUT).
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=twstrArr
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --output=twstrArr_%A_%a.out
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
echo "node $(hostname) | TWSTR L=$FIB_L task=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python eth_twisted_string_lowmem.py block "$FIB_L"
echo "finished twstr L=$FIB_L task=$SLURM_ARRAY_TASK_ID $(date)"
