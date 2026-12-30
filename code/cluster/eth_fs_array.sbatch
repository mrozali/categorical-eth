#!/bin/bash
# Fidelity-susceptibility campaign, UNTWISTED sectors: one momentum block
# (k = array index, k = 1..L/2) per task.  Each task: sparse momentum basis ->
# dense Hb, Vb (D_k x D_k) -> ONE eigh -> V sandwiched in the block eigenbasis
# -> per-level g_n (all block levels as denominators) -> flux-label split ->
# eth_fs_L{L}_lam1.25_k{k}.npz.  Driver: eth_fs_lowmem.py (mirrors the
# string lowmem pipeline; validated vs the Mac reference at L=16).
#
# Much lighter than the ETH L=30 campaign: D_k ~ D/L.
#   L=22: D_k~1.8e3, ~1 GB, minutes        L=24: D_k~4.3e3, ~2 GB, ~10 min
#   L=26: D_k~1.0e4, ~8 GB, ~1 h           L=28: D_k~2.5e4, ~45 GB, several h
# Submit:  sbatch --export=ALL,FIB_L=24 --array=1-12 eth_fs_array.sbatch
#          (array upper bound = L/2; k=L/2 is the self-conjugate block, kept but
#          dropped at merge per the bank convention)
# Merge:   python eth_fs_lowmem.py merge 24 ${CATETH_ROOT}/fsrun
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=ethFS
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=ethFS-%A_%a.out
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=END,FAIL
set -e
module purge
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export FLEXIBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
: "${FIB_L:=24}"
: "${FIB_LAM:=1.25}"; export FIB_LAM
export FIB_OUT=${CATETH_ROOT}/fsrun
mkdir -p "$FIB_OUT"
cd ${CATETH_ROOT}/fsrun
echo "node $(hostname) | FS L=$FIB_L k=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python eth_fs_lowmem.py block "$FIB_L" "$SLURM_ARRAY_TASK_ID"
echo "finished FS L=$FIB_L k=$SLURM_ARRAY_TASK_ID $(date)"
