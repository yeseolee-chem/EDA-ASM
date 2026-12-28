#!/bin/bash
#SBATCH --job-name=d1rest_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/prep.slurm - docs/specs/D1XREST.md 4: the list and the folders of its blocks
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
step rx rest_run.py check
for f in pool pool_rest; do      # left there by the prep job of D1XALL, not in git
    [ -s "$WT/analysis/d1x/tfa/results/$f.csv.gz" ] || { echo "STOP: tfa/results/$f.csv.gz is missing"; exit 3; }
done
step rx rest_list.py
step rx rest_run.py prep
echo "PREP OK $(date)"
