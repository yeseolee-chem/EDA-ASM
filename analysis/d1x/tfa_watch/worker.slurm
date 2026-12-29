#!/bin/bash
#SBATCH --job-name=d1all
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa_watch/worker.slurm - W-3 (README.md): one job, several registered workers side by side. $1 = tfa (D1XALL, job name d1all)
# or tfr (D1XREST, job name d1rest). Submitted by fill() of lib.sh, which gives the name, the cores and the log.
set -u
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}; export WT
p=${1:?tfa or tfr}
source "$WT/analysis/d1x/tfa_watch/lib.sh" || exit 3
log "worker job $ID on $(hostname -s) works on $p"
lanes "$p"
[ $(($(date +%s) - T0)) -lt 3600 ] || refill "$SLURM_JOB_NAME"      # its own successor; a job that ended early leaves this to the watch (30 min)
log "worker job $ID ended after $((($(date +%s) - T0) / 60)) min"
