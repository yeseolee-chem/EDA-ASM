#!/bin/bash
#SBATCH --job-name=d1xg2_f
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/g2/jobs/gx.slurm — D1XG2 Phase F / T (route X-1): copy of analysis/g2r/jobs/g_g2r.slurm (= d1_pair
# jobs/g.slurm + site_g2r tolerances + f_preflight) with this folder's site_g2r / f_preflight. Submit from analysis/d1_pair:
#   cd $WT/analysis/d1_pair && sbatch -p cpu1,cpu2 --cpus-per-task=N --mem=M -J name \
#     --export=ALL,PYENV=venv5,D1PAIR_PHASE=F,DEP_SCRATCH=..,DEP_RESULTS=..,DEP_G2=..[,DEP_X182_LF=..,DEP_FU2_LF=..] \
#     ../d1x/g2/jobs/gx.slurm ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge     (' ::: ' = next if exit 0)
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
if [ "${D1PAIR_PHASE:-G}" = F ] && [ "${PYENV:-reactot}" != venv5 ]; then echo "STOP: D1PAIR_PHASE=F needs PYENV=venv5 (tblite 0.7.0)"; exit 3; fi
source "$SLURM_SUBMIT_DIR/jobs/g_env.sh"
export PYTHONPATH=$(cd "$CODE/../d1x/g2/site_g2r" && pwd):$PYTHONPATH G2R_TOL_PATCH=1
echo "[d1xg2_f] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "PYTHONPATH=$PYTHONPATH DEP_SCRATCH=${DEP_SCRATCH:-} DEP_RESULTS=${DEP_RESULTS:-} DEP_G2=${DEP_G2:-}"
"$PY" ../d1x/g2/f_preflight.py "${SLURM_JOB_NAME:-d1xg2_f}_${SLURM_JOB_ID:-0}" || exit 3
cmd=()
run() { echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; return $rc; }
for a in "$@"; do
  if [ "$a" = ":::" ]; then run || exit $?; cmd=(); else cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}"); fi
done
run; exit $?
