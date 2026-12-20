#!/bin/bash
#SBATCH --job-name=wl_g2
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_g2.slurm — Phase B G2 search: copy of analysis/d1x/g2/jobs/g2x.slurm with XG -> $WG and
# DEP_RESULTS -> $WG/results (scratch; nothing written under analysis/d1x). Same D1 run env (autodE 1.4.5, xtb 6.7.1).
#   sbatch -p cpu1,cpu2 --cpus-per-task=64 --mem=240G -J wl_g2_0 analysis/wetlab/jobs/wl_g2.slurm \
#          $WT/analysis/deploy/g2_deploy.py pool $WG/inputs/all_ids.csv 16 4 --manifest $WG/inputs/d1x_g2_manifest.csv \
#          --out $WG --slice 0 6
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
source "$D1RUN/nurion/env.sh"
PY="${D1_PY:?}"
export DEP_SCRATCH=$WG DEP_RESULTS=$WG/results DEP_G2=$WG/g2ref PYTHONUNBUFFERED=1 DEP_JOB_T0=$(date +%s)
mkdir -p "$DEP_RESULTS"
cd "$WT" || exit 2
echo "[wl_g2] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "DEP_SCRATCH=$DEP_SCRATCH DEP_G2=$DEP_G2 $($PY -V 2>&1) $(date '+%F %T')"
echo "=== $*"
"$PY" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
