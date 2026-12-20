#!/bin/bash
#SBATCH --job-name=d1xk
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/kfold.slurm — D1XK (docs/specs/D1XK.md): runs analysis/d1x/surrogate/kfold_x.py in the
# pairgnn env (same environment block as jobs/train_x.slurm and pairgnn-share pipeline/model/jobs/run.slurm).
#   prep    (CPU): sbatch -p cpu1,cpu2 -J d1xk_prep analysis/d1x/surrogate/jobs/kfold.slurm prep
#   train   (GPU): sbatch -p <gpu partition> --gres=gpu:1 --array=0-<n-1>%<free_run> -J d1xk_L \
#                  analysis/d1x/surrogate/jobs/kfold.slurm train --ntasks <n>        (task = SLURM_ARRAY_TASK_ID)
#   predict (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xk_pred analysis/d1x/surrogate/jobs/kfold.slurm predict
#   runs    (CPU): sbatch -p cpu1,cpu2 -J d1xk_runs analysis/d1x/surrogate/jobs/kfold.slurm runs
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
export D1XK_SCRATCH=${D1XK_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xk] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
echo "=== kfold_x.py $*"
"$PY" "$WT/analysis/d1x/surrogate/kfold_x.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
