#!/bin/bash
#SBATCH --job-name=d1x_cyc
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/cycle.slurm — DECISIONS D-29. Self-renewing refill on a compute node (no login-node daemon, no
# session needed): every run first queues its own next run (--begin=now+1hour), then runs fill_excl (W_RUN=10,
# --exclude=n116), which replaces ended workers and gives running workers afterany successors within MaxSubmit 20.
# A pending cycle only starts when one of the 10 run slots is free, so it never displaces a worker.
# Stops renewing when no task row is left (then topup/collect are done by a session) or when $X/work/M/CYCLE_STOP exists.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; XRUN=$X/run; Q=$X/scratch/queue
echo "host $(hostname) start $(date)"
left=$(awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
         [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l)
if [ -f "$X/work/M/CYCLE_STOP" ]; then
    echo "CYCLE_STOP present — not renewing, no fill"; exit 0
fi
if [ "$left" -eq 0 ]; then
    echo "no task row left — cycle ends (next: sample.py topup by a session)"; exit 0
fi
nxt=""
for try in 1 2 3; do
    nxt=$(sbatch --parsable -p cpu1,cpu2 --begin=now+1hour "$WT/analysis/d1x/jobs/cycle.slurm" 2>&1) && break
    echo "renew try $try failed: $nxt"; nxt=""; sleep 60
done
echo "left $left · next cycle ${nxt:-NONE}"
W_RUN=10 bash "$WT/analysis/d1x/jobs/fill_excl.slurm"
echo "end $(date)"
