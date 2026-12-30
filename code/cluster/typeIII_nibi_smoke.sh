#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=t3clean_smoke
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=${CATETH_ROOT}/t3clean/logs/slurm_smoke_%j.out
# Smoke job: (1) the full L=12 pipeline on a compute node (all 18 tasks + merge + assertions), (2) LAPACK check at the L=22 block size (nibi_lapack_test.py).
# The L=22 array is submitted with --dependency=afterok:<this job>, so a failure here keeps it from starting.
set -e
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK T3_THREADS=$SLURM_CPUS_PER_TASK
cd ${CATETH_ROOT}/t3clean/code
# (1) full L=12 pipeline (serial, in this job) -> ${CATETH_ROOT}/t3clean/data/smoke_parts/L12, merged below WORK_DIR of the copy of repo_paths.py (code/figure-reproduction/generated/work/typeIII_regen/)
python typeIII_clean_run.py 12 --serial --partdir ${CATETH_ROOT}/t3clean/data/smoke_parts
python - <<PY
import json
s = json.load(open("${CATETH_ROOT}/t3clean/code/figure-reproduction/generated/work/typeIII_regen/results/L12_summary.json"))
assert not s["missing_tasks"], s["missing_tasks"]
assert s["isospectrality_maxdiff_max"] < 1e-9 and s["total_in_block_degeneracies"] == 0
ids = {k: v for k, v in s["identities"].items() if k.startswith("C1") and isinstance(v, float) and "undressed" not in k}
assert max(ids.values()) < 1e-9, ids
print("SMOKE_L12_OK", s["isospectrality_maxdiff_max"], max(ids.values()))
PY
# (2) LAPACK at the production size
python nibi_lapack_test.py 13100 47700
