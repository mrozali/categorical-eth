#!/bin/bash
# L=30 untwisted ETH campaign: one momentum block (k = array index) per task.
# Each task solves block k of H(L=30, lam=1.25): sparse momentum basis ->
# Hb_mom -> ONE complex-Hermitian eigh at nb~62k -> flux labels -> {eps,c2,j}
# matrix elements, saving eth_lowmem_L30_lam1.25_k{k}.npz.
#
# --time / --mem are set from the blocktime (51252364) + ethL26 (51252835)
# measurements -- UPDATE both after reading those before launching at scale.
# One nb~62k complex eigh dominates; peak RSS ~250-350 GB on a 750 GB node.
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=ethL28
#SBATCH --array=1-14
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --output=ethL30-%A_%a.out
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=END,FAIL
# mail-type END/FAIL WITHOUT ARRAY_TASKS => ONE email when the whole array ends
# (not one per task).
# 48 threads = the blocktime-validated config (~6-10 h/block at nb~62k);
# --mem=0 takes the whole node's 768 GB (peak ~300 GB, zero OOM risk);
# bynode partition gives a whole node per task -> 14 blocks run concurrently.
set -e
module purge
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
export OPENBLAS_NUM_THREADS=48
export FLEXIBLAS_NUM_THREADS=48
export FIB_PER_BLOCK=1
export PYTHONUNBUFFERED=1          # so prints survive a crash (don't sit in a buffer)
: "${FIB_L:=28}"                   # L set via --export=ALL,FIB_L=NN (28/29 fit LP64; 30 needs ILP64)
cd ${CATETH_ROOT}/ethrun
echo "node $(hostname) | L=$FIB_L k=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
# NO pipe: let a crash propagate its exit status so set -e fails the job
# (-> SLURM FAILED -> the --mail-type=FAIL email actually fires).
/usr/bin/time -v python fib_eth_lowmem.py "$FIB_L" 1.25
echo "finished L=$FIB_L k=$SLURM_ARRAY_TASK_ID $(date)"
