#!/bin/bash
# Fetch the L=22 part files and logs from the cluster, then merge locally into WORK_DIR/typeIII_regen/data/L22 and
# results/L22_summary.json (WORK_DIR of code/repo_paths.py).
# Needs ${CLUSTER_HOST} (the ssh host of the cluster) and ${CATETH_ROOT} (the scratch folder used by typeIII_nibi_stage.sh).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$REPO/code/figure-reproduction/generated/work/typeIII_regen"
PARTS="${PARTS:-$OUT/parts}"
mkdir -p "$PARTS/L22" "$OUT/logs/cluster"
rsync -av --exclude '*.tmp*' ${CLUSTER_HOST}:${CATETH_ROOT}/t3clean/data/parts/L22/ "$PARTS/L22/"
rsync -av ${CLUSTER_HOST}:${CATETH_ROOT}/t3clean/logs/ "$OUT/logs/cluster/"
${PYTHON:-python} "$REPO/code/typeIII/typeIII_clean_run.py" 22 --merge-only --partdir "$PARTS"
