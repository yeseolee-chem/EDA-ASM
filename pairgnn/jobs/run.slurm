#!/bin/bash
#SBATCH --job-name=pairgnn
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=pairgnn/logs/%x_%j.out
# pairgnn/jobs/run.slurm — run python scripts of this package in env_d1fu2 (python 3.11, torch 2.2.1 + CUDA 11.8).
# Submit from the repository root; several commands can be chained with ' ::: ' (the next runs only if the previous
# one succeeded).
#   one fold on a GPU:   sbatch -p gpu1 --gres=gpu:1 -J pg_cv pairgnn/jobs/run.slurm pairgnn/scripts/train_cv.py --fold 0
#   all folds:           sbatch -p gpu1 --gres=gpu:1 --array=0-4 -J pg_cv pairgnn/jobs/run.slurm pairgnn/scripts/train_cv.py --array
#   scores (CPU):        sbatch -p cpu1,cpu2 -J pg_eval pairgnn/jobs/run.slurm pairgnn/scripts/evaluate.py
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
[ $# -gt 0 ] || { echo "usage: pairgnn/jobs/run.slurm <script.py> <args...> [ ::: <script.py> <args...> ]"; exit 2; }
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot                                   # only for git on the compute node; python is env_d1fu2
ENV=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_SCRATCH=${PAIRGNN_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/pairgnn}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
mkdir -p "$PAIRGNN_SCRATCH"
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[pairgnn] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git rev-parse --short HEAD 2>/dev/null) gpu=${gpu:-none} $(date '+%F %T')"
cmd=(); status=0
run() { echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc  $(date '+%F %T')"
        [ $status -eq 0 ] && status=$rc; return $rc; }
for a in "$@"; do
  if [ "$a" = ":::" ]; then run || exit $status; cmd=(); else cmd+=("$a"); fi
done
[ ${#cmd[@]} -gt 0 ] && run
exit $status
