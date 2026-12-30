#!/bin/bash
# STRING-ETH campaign, step 1 of 2 (optional but recommended): prebuild the
# O_str(r) cache for boundary size FIB_L / arc length FIB_R, so the k-array
# (string_array.sbatch) only ever LOADS it instead of every task racing to
# build+save it.  Unlike the twisted-sector seam of chirality_seam.sbatch, this precompute
# is cheap (string_arc + orbit_average scale linearly in the untwisted
# dimension: ~110 s extrapolated at L=30) -- this job exists mainly to
# avoid the multi-task race on the cache file, not because it is a
# bottleneck.
#
# Submit:  sbatch --export=ALL,FIB_L=28,FIB_R=6 string_prebuild.sbatch
# then the array with a dependency (see string_array.sbatch).
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=strPre
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=strPre_%j.out
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=BEGIN,END,FAIL
set -e
module purge
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export FLEXIBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
: "${FIB_L:=28}"
: "${FIB_R:=6}"
cd ${CATETH_ROOT}/chirality
echo "node $(hostname) | string-ETH O_str prebuild L=$FIB_L r=$FIB_R | $(date)"
/usr/bin/time -v python eth_string_lowmem.py string "$FIB_L" "$FIB_R"
echo "finished O_str prebuild L=$FIB_L r=$FIB_R $(date)"
