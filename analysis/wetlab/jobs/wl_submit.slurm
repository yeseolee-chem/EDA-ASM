#!/bin/bash
#SBATCH --job-name=wl_sub
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_submit.slurm — runs wl_submit.sh on a compute node: sbatch -p cpu1,cpu2 [--export=ALL,W_RUN=10] ...
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}
echo "host $(hostname) start $(date)"
bash "$WT/analysis/wetlab/jobs/wl_submit.sh"
echo "rc $? end $(date)"
