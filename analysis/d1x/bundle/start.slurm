#!/bin/bash
#SBATCH --job-name=d1xb_start
#SBATCH --partition=cpu1,cpu2
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=d1xb_start_%j.out
# D1X bundle (README.txt): the one job to submit, from the unzipped folder:   cd d1xb && sbatch start.slurm <part 1-5>
# 1. install.sh: unpack, move the paths into this folder, check the programs (once; a second submission goes on where it stopped)
# 2. setup_part.sh: the queues of this part and the watch worker, which keeps 10 workers going and replaces them after 48 h
set -uo pipefail
K=${1:-}; ROOT=$(readlink -f "${D1XB_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}")
echo "D1X bundle: part ${K:-?}, folder $ROOT, host $(hostname -s), job ${SLURM_JOB_ID:-?}, $(date '+%F %T')"
[ -e "$ROOT/start.slurm" ] && [ -e "$ROOT/install.sh" ] || { echo "STOP: submit from the unzipped folder: cd d1xb && sbatch start.slurm <part>"; exit 3; }
[[ $K =~ ^([1-5]|test)$ ]] || { echo "STOP: give the part number 1-5: sbatch start.slurm <part>"; exit 3; }
bash "$ROOT/install.sh" "$ROOT" || exit 3
if [ "$K" = test ]; then bash "$ROOT/test_part.sh" "$ROOT"; exit $?; fi
bash "$ROOT/setup_part.sh" "$ROOT" "$K" || exit 3
echo "START OK part $K: progress in $ROOT/tmp/d1x/tfa/progress.txt and tfr/progress.txt"
