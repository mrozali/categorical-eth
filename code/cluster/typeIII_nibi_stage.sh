#!/bin/bash
# Stage the code of the clean type-III pipeline on the cluster. Run from the repository, with ssh access to ${CLUSTER_HOST}
# and ${CATETH_ROOT} (a scratch folder on the cluster).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ssh ${CLUSTER_HOST} "mkdir -p ${CATETH_ROOT}/t3clean/code ${CATETH_ROOT}/t3clean/data/parts ${CATETH_ROOT}/t3clean/data/smoke_parts ${CATETH_ROOT}/t3clean/logs ${CATETH_ROOT}/t3clean/results"
# the scripts of the pipeline, repo_paths.py, the LAPACK test and the job scripts sit flat in one folder
rsync -av --exclude '__pycache__' --exclude '*.pyc' --exclude 'typeIII_run.py' "$REPO"/code/typeIII/*.py "$REPO"/code/repo_paths.py "$HERE"/nibi_lapack_test.py \
    "$HERE"/typeIII_nibi_L22.sh "$HERE"/typeIII_nibi_smoke.sh "$HERE"/typeIII_nibi_gamma.sh ${CLUSTER_HOST}:${CATETH_ROOT}/t3clean/code/
ssh ${CLUSTER_HOST} "ls -la ${CATETH_ROOT}/t3clean/code"
