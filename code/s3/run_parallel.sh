#!/bin/bash
# usage: run_parallel.sh L NWORKERS   (laptop: independent worker processes over (sector,k) tasks, then merge)
L=$1; NW=${2:-3}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
OUT="$(pwd)/../figure-reproduction/generated/work/s3_regen"   # WORK_DIR/s3_regen of code/repo_paths.py
mkdir -p "$OUT/logs"
N=$($PY s3clean_run.py $L --count)
# biggest sectors first: task order in task_list is by sector, so reorder ids by sector priority
IDS=$($PY - <<PYEOF
import s3clean as lib
tl = lib.task_list($L)
pri = {'tp':0,'tm':1,'cxi':2,'e2':3,'c1':4,'esgn':5,'e1':6}
print(' '.join(str(i) for i in sorted(range(len(tl)), key=lambda i:(pri[tl[i][0]], tl[i][1]))))
PYEOF
)
echo $IDS | tr ' ' '\n' | xargs -P $NW -I{} $PY s3clean_run.py $L --task-id {} > "$OUT/logs/L${L}_parallel.out" 2>&1
$PY s3clean_run.py $L --merge-only >> "$OUT/logs/L${L}_parallel.out" 2>&1
echo "DONE" >> "$OUT/logs/L${L}_parallel.out"
