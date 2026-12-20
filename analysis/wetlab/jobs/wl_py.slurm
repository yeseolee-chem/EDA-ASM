#!/bin/bash
#SBATCH --job-name=wl_py
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_py.slurm — one python script on a compute node.
#   sbatch -p cpu1,cpu2 [-J name] --export=ALL,ENVN=reactot|d1|pairgnn,SDIR=wetlab|d1x,SCRIPT=grid.py,ARGS="build" \
#          analysis/wetlab/jobs/wl_py.slurm
#   ENVN=d1: D1 run venv (autodE, rdkit 2024.03) · reactot: conda reactot (rdkit, pandas, pyarrow, scipy, matplotlib)
#   · pairgnn: $PGENV (pairgnn-share predict.py). SDIR=d1x runs analysis/d1x/<SCRIPT> with D1X_BASE=$WD (wl_env.sh).
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
case "${ENVN:-reactot}" in
  d1) PY=$D1PY ;;
  pairgnn) PY=$PGENV/bin/python ;;
  *) source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; PY=python ;;
esac
echo "host $(hostname) start $(date) env ${ENVN:-reactot} script ${SDIR:-wetlab}/$SCRIPT args ${ARGS:-} HEAD $(git -C "$WT" rev-parse HEAD)"
# shellcheck disable=SC2086
"$PY" "$WT/analysis/${SDIR:-wetlab}/$SCRIPT" ${ARGS:-}
rc=$?
echo "rc $rc end $(date)"
exit $rc
