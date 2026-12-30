#!/bin/bash
# TWISTED L=28, SECTORS 2+3 only (b%3 = 1, 2): the 56 lighter blocks
# (nb ~ fib(28)/28 ~ 11,350; dense basis Q ~ 209 GB).  MEMORY-FIXED script:
# projected peak ~230 GB -> 360G bycore packs 2 tasks per 768 GB node.
# Sector-1 blocks (b%3 = 0, nb ~ 18,400, Q ~ 338 GB) run separately on the
# 6 TB largemem tier (eth_tw_L28_s1.sbatch).
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=ethTw28s23
#SBATCH --array=1-82:3,2-83:3
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=360G
#SBATCH --output=ethTw28_%A_%a.out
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
echo "node $(hostname) | TWISTED L=28 b=$SLURM_ARRAY_TASK_ID (s2/s3) | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python fib_eth_twisted_lowmem.py 28 1.25
echo "finished twisted L=28 b=$SLURM_ARRAY_TASK_ID $(date)"
