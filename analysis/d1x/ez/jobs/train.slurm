#!/bin/bash
#SBATCH --job-name=d1ez_train
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/ez/jobs/train.slurm - docs/specs/D1XEZ.md 5 and 7: ez_model.py first | last in the pairgnn environment (the
# environment block of analysis/d1x/surrogate/jobs/transfer.slurm). Finished networks are kept: submit again after a wall.
#   sbatch -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/ez/jobs/train.slurm first
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname) job ${SLURM_JOB_ID:-?} HEAD $(git -C "$WT" rev-parse HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date)"
cd "$WT" || exit 2
"$PY" analysis/d1x/ez/ez_run.py check || exit 3
"$PY" analysis/d1x/ez/ez_model.py "$1"; rc=$?
[ $rc -eq 0 ] || { echo "STOP: rc $rc"; exit $rc; }
echo "TRAIN OK $1 $(date)"
