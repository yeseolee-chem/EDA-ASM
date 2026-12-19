#!/bin/bash
#SBATCH --job-name=d1xs_Epred
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/e_pred.slurm — D1XS Phase E 11-2/11-3 (primary) and E2 13-1/13-2 (swap): predictions with
# pairgnn-share predict.py in the pairgnn env (same environment block as train_x.slurm / pipeline/model/jobs/run.slurm).
#   sbatch -p <gpu partitions> --gres=gpu:1 analysis/d1x/surrogate/jobs/e_pred.slurm primary|swap
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xs_Epred] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
"$PY" "$WT/analysis/d1x/surrogate/e_pred.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
