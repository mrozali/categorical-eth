#!/bin/bash
# STRING-ETH campaign, untwisted-only:
# one SOURCE MOMENTUM k per array task, array index = k = 1..L/2-1 (the
# k = L/2 task is skipped by eth_string_lowmem.py itself, same convention as
# eth_charged_string.channel_data).  Each task rebuilds the (cheap, seconds-
# scale) untwisted precompute, loads the cached O_str(r) seam operator (or
# builds+caches it if this is the first task to need it -- run
# string_prebuild.sbatch first to avoid a multi-task race on the cache
# file), diagonalizes the ONE momentum block (both W-sectors together, split
# after the fact by the cheap flux-label trick -- no full W_tau is EVER
# built), keeps only the central-window eigenvectors, and writes
# eth_string_L{L}_r{r}_k{k}.npz with the windowed (omega, |M|^2) for
# pm/mm/pp.
#
# Submit (L=28, r=6, k=1..13) AFTER the string-cache prebuild job:
#   sid=$(sbatch --parsable --export=ALL,FIB_L=28,FIB_R=6 string_prebuild.sbatch)
#   sbatch --dependency=afterok:$sid --export=ALL,FIB_L=28,FIB_R=6 \
#          --array=1-13 string_array.sbatch
# Then reduce:  python eth_string_lowmem.py reduce 28 6
#
# ---------------------------------------------------------------------
# MEMORY -- an estimate of "~15 GB/block, cheap, --mem=64G is plenty" would use the WRONG dimension (the
# Fibonacci number 317,811 instead of the true untwisted ring dimension,
# the LUCAS number 710,647 at L=28) and assumed the window size n_win stays
# ~constant (~3000) regardless of L, when it actually grows GEOMETRICALLY
# with L at very close to the same ~phi^2-per-+2L rate as the Hilbert space
# itself (measured n_win(minus sector, k=1) = 272, 650, 1561, 3774 at
# L = 20, 22, 24, 26 -- confirmed against a direct L=26 run: nb=10420,
# split +2871/-7549, n_win(minus)=3774 -> B_win(minus) = 16.4 GB, matching
# the extrapolation to <1%).  Extrapolating the SAME measured scaling:
#     L=28: nb ~ 25,380, split ~ +6,990/-18,390, n_win ~ +3,500/-9,190
#           -> B_win(plus) ~ 40 GB, B_win(minus) ~ 105 GB,
#              peak per block (both windows + one O@B_win transient)
#              ~ 250-300 GB  (fir standard node -- 768 GB tier, same order
#              as the TWISTED campaign's eth_tw_L28_s23.sbatch, 360G)
#     L=30: nb ~ 62,017 (> 46,341 -> correctly triggers the ILP64 zheevr
#           path), split ~ +17,090/-44,930, n_win ~ +8,540/-22,470
#           -> B_win(minus) ~ 670 GB, peak ~ 1.5-2 TB -- LARGEMEM tier
#           (6 TB), NOT a standard-node job; consider this a stretch target
#           and re-check the peak empirically at L=28 before committing to
#           L=30's mem/time budget.
# ---------------------------------------------------------------------
#
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=strArr
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=350G
#SBATCH --output=strArr_%A_%a.out
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=BEGIN,END,FAIL
# --mem=350G covers L<=28 (measured/extrapolated peak ~250-300 GB); for
# L=30 switch to the largemem partition and raise to ~1800G (see the
# comment block above) -- untested, revisit after an L=28 dry run.
set -e
module purge
module load StdEnv/2023 python/3.12
source ${VENV}/bin/activate
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
export OPENBLAS_NUM_THREADS=48
export FLEXIBLAS_NUM_THREADS=48
export PYTHONUNBUFFERED=1
: "${FIB_L:=28}"
: "${FIB_R:=6}"
cd ${CATETH_ROOT}/chirality
echo "node $(hostname) | STRING-ETH L=$FIB_L r=$FIB_R k=$SLURM_ARRAY_TASK_ID | $SLURM_CPUS_PER_TASK cores | $(date)"
/usr/bin/time -v python eth_string_lowmem.py block "$FIB_L" "$FIB_R" "$SLURM_ARRAY_TASK_ID"
echo "finished string-ETH L=$FIB_L r=$FIB_R k=$SLURM_ARRAY_TASK_ID $(date)"
