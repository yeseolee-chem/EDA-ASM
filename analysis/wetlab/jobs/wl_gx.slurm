#!/bin/bash
#SBATCH --job-name=wl_gx
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_gx.slurm — Phase B F / T (features, tokens): analysis/d1x/g2/jobs/gx.slurm unchanged except the
# log path. Submit from analysis/d1_pair exactly as D1XG2 did, with the WL roots:
#   cd $WT/analysis/d1_pair && sbatch -p cpu1,cpu2 --cpus-per-task=32 --mem=120G -J wl_f \
#     --export=ALL,PYENV=venv5,D1PAIR_PHASE=F,DEP_SCRATCH=$WG,DEP_RESULTS=$WG/results,DEP_G2=$WG/g2ref,<other DEP_* of the
#     D1XG2 F job log> ../wetlab/jobs/wl_gx.slurm ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge
# f_preflight.py writes analysis/d1x/g2/results/F_tol/<job>.json (untracked): Phase B moves these to results/B_ftol/.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
if [ "${D1PAIR_PHASE:-G}" = F ] && [ "${PYENV:-reactot}" != venv5 ]; then echo "STOP: D1PAIR_PHASE=F needs PYENV=venv5 (tblite 0.7.0)"; exit 3; fi
source "$SLURM_SUBMIT_DIR/jobs/g_env.sh"
export PYTHONPATH=$(cd "$CODE/../d1x/g2/site_g2r" && pwd):$PYTHONPATH G2R_TOL_PATCH=1
echo "[wl_gx] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "PYTHONPATH=$PYTHONPATH DEP_SCRATCH=${DEP_SCRATCH:-} DEP_RESULTS=${DEP_RESULTS:-} DEP_G2=${DEP_G2:-}"
"$PY" ../d1x/g2/f_preflight.py "${SLURM_JOB_NAME:-wl_gx}_${SLURM_JOB_ID:-0}" || exit 3
cmd=()
run() { echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; return $rc; }
for a in "$@"; do
  if [ "$a" = ":::" ]; then run || exit $?; cmd=(); else cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}"); fi
done
run; exit $?
