#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=t3clean_gamma22
#SBATCH --array=0-2
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=4:00:00
#SBATCH --output=${CATETH_ROOT}/t3clean/logs/slurm_gamma22_%A_%a.out
# L=22 off-diagonal magnitude ratio Gamma for zz, field, pair over all pairs at |omega| < 0.05 (typeIII_clean_gamma.py).
# Task ids: 0 = A, 1 = B, 2 = C.  Re-diagonalizes the block (the eigenvectors of the production run are not kept).
# Output ${CATETH_ROOT}/t3clean/results/gamma/gamma_L22_{A,B,C}.json, fetch with typeIII_nibi_fetch_gamma.sh.
set -e
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK T3_THREADS=$SLURM_CPUS_PER_TASK
cd ${CATETH_ROOT}/t3clean/code
SAMPLES=(A B C)
python typeIII_clean_gamma.py 22 ${SAMPLES[$SLURM_ARRAY_TASK_ID]} --out ${CATETH_ROOT}/t3clean/results/gamma
