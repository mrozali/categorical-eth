#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=cgdiag28
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=${CATETH_ROOT}/cgdiag/cgdiag28_%j.out
set -e
module purge
module load StdEnv/2023 python/3.12 scipy-stack
cd ${CATETH_ROOT}/cgdiag
ARCH=${CATETH_ROOT}/chirality_archive
echo "node $(hostname) $(date)"
python -I cgdiag_reduce.py 28 6 $ARCH cgdiag_reduced_L28_r6.npz
echo "done $(date)"
