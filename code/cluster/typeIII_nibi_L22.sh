#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=t3clean_L22
#SBATCH --array=0-3
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=${CATETH_ROOT}/t3clean/logs/slurm_L22_%A_%a.out
# L=22: one task per sample.  Task ids (typeIII_clean_run.py 22 --list): 0 = A (eps=+1,q=+1,k=0,p=+; vectors + C2, C3, local charged, F3),
# 1 = B (k=0,p=-; vectors, C3), 2 = C (eps=-1,q=+1,k=pi,p=+; vectors, C3), 3 = Am (A- = eps=+1,q=-1,k=0,p=+; eigenvalues only, plus the C1 identities).
# A failed or timed-out task is resubmitted alone:  sbatch --array=<id> typeIII_nibi_L22.sh   (finished tasks are skipped, part files are restartable).
set -e
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK T3_THREADS=$SLURM_CPUS_PER_TASK
cd ${CATETH_ROOT}/t3clean/code
python typeIII_clean_run.py 22 --task-id $SLURM_ARRAY_TASK_ID --partdir ${CATETH_ROOT}/t3clean/data/parts
