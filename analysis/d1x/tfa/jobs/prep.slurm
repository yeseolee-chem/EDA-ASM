#!/bin/bash
#SBATCH --job-name=d1all_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa/jobs/prep.slurm - docs/specs/D1XALL.md 4: the list, its checks, the sums of the direct cells, the blocks, the disk
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfa/jobs/env_all.sh"
step rx all_run.py check
step rx tf_list.py pool
step rx tf_list.py check
step rx tf_list.py pick
step rx all_list.py pool
step rx all_list.py order
step rx all_list.py sums
step rx all_run.py prep
n=$(ls "$SE/run/jobs" | wc -l); mb=$(du -sm "$SE/run" | cut -f1)          # what the same stages of D1XEZ left per reaction
kb=$(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1} END {printf "%d", s / 2}')
[ "$n" -gt 0 ] || { echo "STOP: no reaction in $SE/run/jobs"; exit 3; }
used=$((kb / 1048576)); open=$((3 * 4000 * mb / n / 1024 + 1))
echo "disk: used $used GiB, three open blocks about $open GiB ($n reactions of D1XEZ hold $mb MB)"
[ $((used + open)) -le 270 ] || { echo "STOP: $used + $open GiB > 270 GiB"; exit 3; }
echo "PREP OK $(date)"
