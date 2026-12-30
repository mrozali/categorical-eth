#!/bin/bash
# TWISTED L=26 campaign: all 78 (sector, momentum) blocks, one per array task.
# Array index = position b in block_list(26) (0-based; b%3 = 0/1/2 -> s1/s2/s3).
# MEMORY-FIXED fib_eth_twisted_lowmem.py (post-51516455-OOM): per-block peak
# ~= 1x the dense basis Q + bounded transients.  L=26: Q(s1) ~ 53 GB,
# projected peak ~66 GB -> 150G is a 2.3x margin.  Validated byte-identical
# to the pre-fix pipeline at L=18 (block b1) on fir, 2026-07-29.
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=ethTw26
#SBATCH --array=0-77
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --output=ethTw26_%A_%a.out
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
export FIB_PER_BLOCK=1
export PYTHONUNBUFFERED=1
cd ${CATETH_ROOT}/ethrun
echo "node $(hostname) | TWISTED L=26 b=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python fib_eth_twisted_lowmem.py 26 1.25
echo "finished twisted L=26 b=$SLURM_ARRAY_TASK_ID $(date)"
