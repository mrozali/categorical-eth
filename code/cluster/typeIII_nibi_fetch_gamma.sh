#!/bin/bash
# Fetch the L=22 Gamma results (typeIII_nibi_gamma.sh) and their logs from the cluster, then print the summary.
# Needs ${CLUSTER_HOST} (the ssh host of the cluster) and ${CATETH_ROOT} (the scratch folder used by typeIII_nibi_stage.sh).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$REPO/code/figure-reproduction/generated/work/typeIII_regen"
mkdir -p "$OUT/results/gamma" "$OUT/logs/cluster"
rsync -av ${CLUSTER_HOST}:${CATETH_ROOT}/t3clean/results/gamma/ "$OUT/results/gamma/"
rsync -av --include 'slurm_gamma22_*' --exclude '*' ${CLUSTER_HOST}:${CATETH_ROOT}/t3clean/logs/ "$OUT/logs/cluster/"
${PYTHON:-python} - "$OUT/results/gamma" <<'EOF'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/gamma_L*_*.json")):
    g = json.load(open(f))
    for ob, r in g["obs"].items():
        w = r["cumulative"]["w0.05"]
        print(g["L"], g["sample"], ob, "Gamma %.4f  kurt %.4f  pairs %d" % (w["Gamma"], w["kurtosis"], w["npairs"]))
EOF
