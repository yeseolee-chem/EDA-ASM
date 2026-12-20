#!/bin/bash
#SBATCH --job-name=wl_cyc
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_cycle.slurm — Phase E refill without a session: copy of analysis/d1x/jobs/cycle.slurm (D1X D-29)
# for $WD. Every run first queues its own next run (--begin=now+1hour), then runs wl_submit.sh (W_RUN workers + one
# afterany successor each, within CAP). A pending cycle starts only when a run slot is free, so it never displaces a worker.
# Stops renewing when no task row is left or when $WD/work/M/CYCLE_STOP exists.
#   sbatch -p cpu1,cpu2 [--export=ALL,W_RUN=10] analysis/wetlab/jobs/wl_cycle.slurm
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
XRUN=$WD/run; Q=$WD/scratch/queue
echo "host $(hostname) start $(date) W_RUN=${W_RUN:-10}"
mkdir -p "$WD/work/M"
left=$(awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
         [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l)
if [ -f "$WD/work/M/CYCLE_STOP" ]; then
    echo "CYCLE_STOP present — not renewing, no fill"; exit 0
fi
if [ "$left" -eq 0 ]; then
    echo "no task row left — cycle ends"; exit 0
fi
nxt=""
for try in 1 2 3; do
    nxt=$(sbatch --parsable -p cpu1,cpu2 --begin=now+1hour --export=ALL "$WT/analysis/wetlab/jobs/wl_cycle.slurm" 2>&1) && break
    echo "renew try $try failed: $nxt"; nxt=""; sleep 60
done
echo "left $left · next cycle ${nxt:-NONE}"
bash "$WT/analysis/wetlab/jobs/wl_submit.sh"
echo "end $(date)"
