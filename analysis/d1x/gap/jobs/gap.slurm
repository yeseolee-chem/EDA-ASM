#!/bin/bash
#SBATCH --job-name=d1gap
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/gap/jobs/gap.slurm - docs/specs/D1XGAP.md: gap_run.py train in the pairgnn environment (block of ez/jobs/train.slurm)
# Finished networks are kept: submit again after a wall.
#   sbatch -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/gap/jobs/gap.slurm
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname) job ${SLURM_JOB_ID:-?} HEAD $(git -C "$WT" rev-parse HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date)"
cd "$WT" || exit 2
"$PY" analysis/d1x/gap/gap_run.py train; rc=$?
[ $rc -eq 0 ] || { echo "STOP: rc $rc"; exit $rc; }
echo "GAP OK $(date)"
