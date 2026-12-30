#!/bin/bash
# Fidelity-susceptibility blocks on a laptop, one momentum block at a time, exactly as the array job of
# code/cluster/eth_fs_array.sbatch does: python eth_fs_lowmem.py block L k, with FIB_LAM set.
# usage: code/checks/fs_mac_run.sh 16 18 20 22      (L values, both lambda = 1.25 and 0.0)
# The blocks eth_fs_L<L>_lam<lam>_k<k>.npz are written to $FS_OUT (default: code/figure-reproduction/generated/work/fs_rerun),
# the per-block logs to $FS_OUT/logs. The stored blocks are in data/fibonacci/fs_rerun/ (archive reference: data/MANIFEST.tsv).
HERE=$(cd "$(dirname "$0")" && pwd -P)
FIB=$HERE/../fibonacci
FS_OUT=${FS_OUT:-$HERE/../figure-reproduction/generated/work/fs_rerun}
PY=${PYTHON:-python3}
mkdir -p "$FS_OUT/logs"; cd "$FS_OUT" || exit 2
export FIB_OUT=$PWD PYTHONUNBUFFERED=1
for L in "$@"; do for lam in 1.25 0.0; do export FIB_LAM=$lam
 s=$(date +%s)
 for k in $(seq 1 $((L/2))); do $PY "$FIB/eth_fs_lowmem.py" block $L $k > logs/L${L}_lam${lam}_k${k}.log 2>&1; done
 echo "L=$L lam=$lam seconds $(( $(date +%s)-s ))"
done; done
