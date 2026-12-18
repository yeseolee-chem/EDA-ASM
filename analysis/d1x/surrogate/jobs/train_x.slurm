#!/bin/bash
#SBATCH --job-name=d1xs_L
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/train_x.slurm — D1XS Phase L / S. Same environment block as pairgnn-share
# pipeline/model/jobs/run.slurm (pairgnn env, threads 1, PAIRGNN_TOKENS); runs analysis/d1x/surrogate/train_x.py.
#   prep  (CPU): sbatch -p cpu1,cpu2 -J d1xs_Lp analysis/d1x/surrogate/jobs/train_x.slurm prep --direction primary
#   train (GPU): sbatch -p <gpu partitions> --gres=gpu:1 --array=0-<n-1> -J d1xs_L analysis/d1x/surrogate/jobs/train_x.slurm \
#                train --direction primary --ntasks <n>           (task = SLURM_ARRAY_TASK_ID)
#   runs  (CPU): ... train_x.slurm runs
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xs_L] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
echo "=== train_x.py $*"
"$PY" "$WT/analysis/d1x/surrogate/train_x.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
