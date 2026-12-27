#!/bin/bash
#SBATCH --job-name=d1all_watch
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa_watch/watch.slurm - D1XALL W-1 (README.md): one worker that also watches. It runs the registered
# analysis/d1x/tfa/jobs/work.slurm unchanged, with CAP=0 so that it submits no other worker (the d1all workers keep their
# own number at W_RUN), and beside it, every 30 min, kill_long.sh on every node with a d1all job. Its successor is
# submitted at the start (afterany), so the watch goes on after an end at the wall clock too.
set -u
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}; export WT
A=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa; W=$WT/analysis/d1x/tfa_watch; ID=${SLURM_JOB_ID:?}; T0=$(date +%s)
log() { echo "$(date '+%F %T') $*"; }
quit() { local f; for f in queue/done/final ctl/STOP ctl/HOLD ctl/WATCH_OFF; do [ -e "$A/$f" ] && { echo "$f"; return 0; }; done; return 1; }
sub() {
    local x; x=$( (echo n116; ls "$A/ctl/bad_nodes") | paste -sd,)
    env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C WT="$WT" \
        sbatch --parsable -p cpu1,cpu2 --exclude="$x" "$@" "$W/watch.slurm"
}
watch() {
    local j n
    while true; do
        squeue -h -u "$USER" -t R -o '%j %A %N' | awk '$1 == "d1all" || $1 == "d1all_watch" {print $2, $3}' | sort -k2,2 -u |
        while read -r j n; do                                     # one job per node: kill_long.sh sees all processes there
            env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C D1XALL_SCRATCH="$A" \
                timeout 300 srun --jobid="$j" --overlap -N1 -n1 -c1 --mem=200M bash "$W/kill_long.sh" < /dev/null >> "$A/watch/watch.log" 2>&1
        done
        sleep 1800
    done
}
why=$(quit) && { log "WATCH END $why"; exit 0; }
[ -z "$(squeue -h -u "$USER" -n d1all_watch -t PD,R -o %A | grep -vx "$ID")" ] || { log "WATCH END another watch job is in the queue"; exit 0; }
[ -e "$A/ctl/bad_nodes/$(hostname -s)" ] && { log "WATCH END this node gave errors, moved to $(sub)"; exit 0; }
nxt=$(sub --dependency=afterany:"$ID") || nxt=""
mkdir -p "$A/watch"
log "watch job $ID on $(hostname -s), successor ${nxt:-not submitted}"
watch & wp=$!
CAP=0 bash "$WT/analysis/d1x/tfa/jobs/work.slurm"; rc=$?
kill "$wp" 2> /dev/null
log "worker part ended, rc $rc, after $((($(date +%s) - T0) / 60)) min"
if why=$(quit); then
    [ -n "$nxt" ] && scancel "$nxt"; log "WATCH END $why, successor ${nxt:-none} cancelled"
elif [ $(($(date +%s) - T0)) -lt 3600 ] && [ -n "$nxt" ]; then
    scancel "$nxt"; nxt=$(sub --begin=now+1hour); log "the worker part was short: successor $nxt starts in an hour"
fi
