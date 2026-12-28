#!/bin/bash
#SBATCH --job-name=d1xb_test
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1xb/logs/%x_%j.out
# analysis/d1x/bundle/test.slurm - D1X bundle test on the build account: unzip d1xb.zip into a new folder and run
# start.slurm test (install.sh + test_part.sh) with a clean environment and a home folder of its own, as a new account would.
set -uo pipefail
TR=/gpfs/tmp_cpu2/yeseo1ee/d1xb/test
chmod -R u+w "$TR" 2> /dev/null; rm -rf "$TR"; [ ! -e "$TR" ] || { echo "STOP: $TR cannot be removed"; exit 3; }
mkdir -p "$TR/fakehome" && cd "$TR" && unzip -q ../d1xb.zip || { echo "STOP: unzip"; exit 3; }
env -i HOME="$TR/fakehome" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C D1XB_ROOT="$TR/d1xb" \
    SLURM_JOB_ID="$SLURM_JOB_ID" SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK" bash "$TR/d1xb/start.slurm" test
echo "TEST rc $?"
du -sh "$TR" | cut -f1
