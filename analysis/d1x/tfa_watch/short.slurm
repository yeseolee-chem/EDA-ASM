#!/bin/bash
#SBATCH --job-name=d1all
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa_watch/short.slurm - W-5 (README.md): fills a free slot while a 48-core worker job waits for cores. As worker.slurm (one
# registered worker for every 12 cores), but a worker takes no new chunk after HOURS hours, is not started a second time, and the job submits
# no successor: it ends 4 to 13 h after its start and leaves the slot to the waiting job. $1 = tfa or tfr. Submitted by hand:
#   sbatch -p cpu1,cpu2 --exclude=n116[,bad nodes] analysis/d1x/tfa_watch/short.slurm tfa
set -u
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}; export WT
p=${1:?tfa or tfr}; HOURS=${HOURS:-4}; AGAIN=9999999
source "$WT/analysis/d1x/tfa_watch/lib.sh" || exit 3
eval "$(declare -f lane | sed "s/LAST=\\\$3/LAST=$HOURS/")"
[[ "$(declare -f lane)" == *" LAST=$HOURS "* ]] || { log "lane() of lib.sh has changed, nothing started"; exit 3; }
log "short job $ID on $(hostname -s) works on $p, no new chunk after $HOURS h"
lanes "$p"
log "short job $ID ended after $((($(date +%s) - T0) / 60)) min"
