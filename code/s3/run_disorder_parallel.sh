#!/bin/bash
# usage: run_disorder_parallel.sh L NWORKERS   (laptop: one worker process per source-momentum group, then merge)
L=$1; NW=${2:-3}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
OUT="$(pwd)/../figure-reproduction/generated/work/s3_regen"   # WORK_DIR/s3_regen of code/repo_paths.py
mkdir -p "$OUT/logs"
GROUPS_=$($PY s3clean_disorder.py $L --count-groups)
echo $GROUPS_ | tr ' ' '\n' | sort -rn | xargs -P $NW -I{} $PY s3clean_disorder.py $L --group {} > "$OUT/logs/disorder_L${L}_parallel.out" 2>&1
$PY s3clean_disorder.py $L --merge-only >> "$OUT/logs/disorder_L${L}_parallel.out" 2>&1
echo "DONE" >> "$OUT/logs/disorder_L${L}_parallel.out"
