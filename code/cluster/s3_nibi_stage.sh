#!/bin/bash
# Stage the code of the clean S3 pipeline on the cluster. Run from the repository, with ssh access to ${CLUSTER_HOST}
# (a login that may need a multi-factor step) and ${CATETH_ROOT} (a scratch folder on the cluster).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ssh ${CLUSTER_HOST} "mkdir -p ${CATETH_ROOT}/s3clean/code ${CATETH_ROOT}/s3clean/data/L12 ${CATETH_ROOT}/s3clean/logs"
# the scripts of code/s3/ (which include s3chain.py), repo_paths.py and the job scripts sit flat in one folder
rsync -av --exclude '__pycache__' --exclude '*.pyc' "$REPO"/code/s3/ "$REPO"/code/repo_paths.py "$HERE"/s3_nibi_L12.sh "$HERE"/s3_nibi_L12_charged.sh \
    ${CLUSTER_HOST}:${CATETH_ROOT}/s3clean/code/
