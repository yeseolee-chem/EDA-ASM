#!/bin/bash
#SBATCH --job-name=d1x_sub
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/submit.slurm — runs jobs/submit.sh on a compute node: sbatch -p cpu1,cpu2 --export=ALL,ARGS="fill" ...
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
echo "host $(hostname) start $(date) args ${ARGS:-fill}"
# shellcheck disable=SC2086
bash "$WT/analysis/d1x/jobs/submit.sh" ${ARGS:-fill}
echo "rc $? end $(date)"
