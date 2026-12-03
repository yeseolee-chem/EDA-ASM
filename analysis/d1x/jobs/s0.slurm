#!/bin/bash
#SBATCH --job-name=d1x_s0
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/s0.slurm — start conditions 1-1..1-8 in the D1 venv -> analysis/d1x/results/S0_start.json
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
"$PY" "$WT/analysis/d1x/s0_start.py"
echo "rc $? end $(date)"
