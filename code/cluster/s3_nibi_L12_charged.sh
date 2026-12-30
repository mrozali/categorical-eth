#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=s3charged_L12
#SBATCH --array=0-6
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=${CATETH_ROOT}/s3clean/logs/slurm_charged_L12_%A_%a.out
# Charged-operator / dressed-observable analysis, untwisted space, L=12 (s3clean_charged.py).
# One array task = one independent momentum group n = 0..6 (k = 2 pi n/12), both reflection parities at k=0,pi inside.
# Task n diagonalizes e1, esgn, e2 (e2b = U(T) e2, no extra diagonalization) and keeps only the central-50% eigenvector
# columns, so peak memory is the e2 zheevd.
#
# Resources, scaled from the L=11 laptop run (e2 d=5368 complex, 14 threads on the M4: eigh 78 s, whole task 106 s,
# peak RSS 4.5 GB = 9.8 d^2 x 16 B):  L=12 e2 d ~ 14.8k (x21 in d^3, x7.6 in d^2).
#   time : e2 eigh ~ 10 min on 16 Nibi threads (4-5 M4-core equivalents, as in code/README.md) + e1, esgn ~ 3 min
#          + sparse/channel work ~ 5 min -> ~20-30 min per generic-k task, n=0 and n=6 (real/parity halves) less.
#          3 h is a 6x margin because thread scaling of zheevd is the unknown.
#   memory: 9.8 x 14.8k^2 x 16 B ~ 34 GB -> 64 G (the memory bundle costs the same fair-share as 16 cores).
# Total ~ 7 tasks x ~0.5 h x 16 cpus ~ 60 core-hours.  Calibrate first with one task:  sbatch --array=3 s3_nibi_L12_charged.sh
#
# Usage (on nibi, after s3_nibi_stage.sh has copied the code to ${CATETH_ROOT}/s3clean/code):
#   cd ${CATETH_ROOT}/s3clean/code
#   JID=$(sbatch --parsable s3_nibi_L12_charged.sh)
#   sbatch --dependency=afterok:$JID --array=0 --cpus-per-task=2 --mem=16G --time=00:20:00 s3_nibi_L12_charged.sh merge
# A failed or timed-out task is resubmitted alone with --array=<n> (finished parts are skipped on restart).
# Outputs: ${CATETH_ROOT}/s3clean/data_charged/L12/charged_n{n}.npz (parts), logs/charged_L12_task{n}.log,
#          merge -> data_charged/L12.npz and results/charged_L12.json below WORK_DIR of the copy of repo_paths.py on the cluster
#          (code/figure-reproduction/generated/work/s3_regen/ next to the code).
# To merge on the laptop instead:  rsync -av ${CLUSTER_HOST}:${CATETH_ROOT}/s3clean/data_charged/L12/ <PARTDIR>/L12/
#   then  python code/s3/s3clean_charged.py 12 --merge-only --partdir <PARTDIR>
set -e
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
CODE=${CATETH_ROOT}/s3clean/code
PARTS=${CATETH_ROOT}/s3clean/data_charged      # parts land in $PARTS/L12/charged_n{n}.npz
mkdir -p $PARTS/L12 ${CATETH_ROOT}/s3clean/logs ${CATETH_ROOT}/s3clean/results
cd $CODE
if [ "$1" = "merge" ]; then
    python s3clean_charged.py 12 --merge-only --partdir $PARTS
else
    python s3clean_charged.py 12 --task-id $SLURM_ARRAY_TASK_ID --partdir $PARTS
fi
