#!/bin/bash
# Fetch the L=12 part files (one npz per (sector,k) task) and logs from the cluster, then merge locally into
# WORK_DIR/s3_regen/data/L12 and results/L12_summary.json (WORK_DIR of code/repo_paths.py).
# Needs ${CLUSTER_HOST} (the ssh host of the cluster) and ${CATETH_ROOT} (the scratch folder used by s3_nibi_stage.sh).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$REPO/code/figure-reproduction/generated/work/s3_regen"
PARTS="${PARTS:-$OUT/parts}"
mkdir -p "$PARTS/L12" "$OUT/logs/cluster"
rsync -av ${CLUSTER_HOST}:${CATETH_ROOT}/s3clean/data/L12/ "$PARTS/L12/"
rsync -av ${CLUSTER_HOST}:${CATETH_ROOT}/s3clean/logs/ "$OUT/logs/cluster/"
${PYTHON:-python} "$REPO/code/s3/s3clean_run.py" 12 --merge-only --partdir "$PARTS"
