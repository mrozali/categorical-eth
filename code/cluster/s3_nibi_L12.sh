#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=s3clean_L12
#SBATCH --array=21-33
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=03:00:00
#SBATCH --output=${CATETH_ROOT}/s3clean/logs/slurm_L12_%A_%a.out
# One array task = one (sector, k) group of the L=12 production run (53 tasks, ids by
#   s3clean_run.py 12 --count):  e1 0-6, esgn 7-13, e2 14-20, tp 21-27, tm 28-33, c1 34-40, cxi 41-52.
# Defaults above are for the BIG tasks (tp, tm: d ~ 22k complex, peak RSS ~ 6.2 x d^2 x 16 B ~ 48 GB).
# Override on the command line for the lighter tasks (see code/README.md), e.g.
#   sbatch --array=14-20,34-52 --mem=32G --time=02:00:00 s3_nibi_L12.sh     (e2, c1, cxi: d ~ 15k)
#   sbatch --array=0-13 --mem=12G --cpus-per-task=8 --time=00:30:00 s3_nibi_L12.sh   (e1, esgn: d ~ 7.4k)
set -e
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd ${CATETH_ROOT}/s3clean/code
# parts go to ${CATETH_ROOT}/s3clean/data/L12/{sector}_n{n}.npz (one file per task), log to ../logs/L12_task<id>.log
python s3clean_run.py 12 --task-id $SLURM_ARRAY_TASK_ID --partdir ${CATETH_ROOT}/s3clean/data
