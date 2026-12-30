#!/bin/bash
# TWISTED L=28, SECTOR 1 only (b%3 = 0): the 28 heavy blocks
# (nb ~ fib(29)/28 ~ 18,400; dense basis Q ~ 338 GB).  --mem=1200G routes to
# the cpularge (6 TB) tier: 3.2x margin over the projected ~380 GB peak of the
# MEMORY-FIXED script, and ~5 tasks pack per node.  %8 throttle keeps us from
# monopolizing the ~14-node largemem partition.
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=ethTw28s1
#SBATCH --array=0-81:3%8
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=1200G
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
echo "node $(hostname) | TWISTED L=28 b=$SLURM_ARRAY_TASK_ID (s1, largemem) | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python fib_eth_twisted_lowmem.py 28 1.25
echo "finished twisted L=28 b=$SLURM_ARRAY_TASK_ID $(date)"
