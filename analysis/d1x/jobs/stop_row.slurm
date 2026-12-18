#!/bin/bash
#SBATCH --job-name=d1x_stoprow
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/stop_row.slurm — DECISIONS D-30c. User 2026-12-19 "949 없애고 다음 단계 진행": stop the last running
# row ($TX, default TX400949) and close it as a finished non-ok row, then signal D1XS (LABELS_DONE).
#   1) work/M/CYCLE_STOP; cancel the wall guard, the label waiter, the cycle and every D1X worker (d1xw; every other
#      first-submit row is already finished, so the workers hold only $TX or nothing)
#   2) $Q/failed/$TX = "user_stop …" (no stage marker -> aggregate_run class 'pipeline', rc≠0 path), claim removed,
#      attempts line; the dangling node-local link $JD/ts is removed (ts.tar is kept, as run_task.sh local_end does)
#   3) LABELS_DONE when no d1x_tasks.csv row lacks a done / failed mark (the waiter's rule)
set -uo pipefail
TX=${TX:-TX400949}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; Q=$X/scratch/queue; SS=$X/surrogate; JD=$X/scratch/jobs/$TX
log() { echo "$(date '+%F %T') $*"; }
log "start TX=$TX host $(hostname -s)"
touch "$X/work/M/CYCLE_STOP" && log "CYCLE_STOP written"
for n in d1x_wguard d1xs_wait d1x_cyc; do
    ids=$(squeue -h -u "$USER" -n "$n" -o %i | tr '\n' ' ')
    [ -n "${ids// /}" ] && { scancel $ids; log "scancel $n: $ids"; }
done
own=$(awk '{print $1}' "$Q/claims/$TX/owner" 2>/dev/null); own=${own%%.*}
log "claim owner of $TX: ${own:-none}"
ids=$(squeue -h -u "$USER" -n d1xw -o %i | tr '\n' ' ')
[ -n "${ids// /}" ] && { scancel $ids; log "scancel d1xw: $ids"; }
for i in $(seq 1 90); do [ "$(squeue -h -u "$USER" -n d1xw | wc -l)" -eq 0 ] && break; sleep 10; done
log "d1xw jobs left: $(squeue -h -u "$USER" -n d1xw | wc -l)"
[ -n "$own" ] && sacct -j "$own" -X -n -o JobID,State,Start,End,NodeList 2>/dev/null
sleep 5
[ -e "$Q/failed/$TX" ] && log "failed mark already there: '$(cat "$Q/failed/$TX")'"
[ -e "$Q/done/$TX" ] && { log "STOP: $TX has a done mark — nothing changed"; exit 3; }
echo "user_stop $(hostname -s) 0 rc=user_stop $(date -Is) D-30c" > "$Q/failed/$TX"
echo "end gen=x job=${own:-none} t=$(date +%s) reason=user_stop D-30c" >> "$Q/attempts/$TX"
rm -rf "$Q/claims/$TX" "$Q/claims/$TX".takeover.*
[ -L "$JD/ts" ] && rm -f "$JD/ts" && log "removed dangling link $JD/ts"
log "failed mark: $(cat "$Q/failed/$TX") · claim present: $([ -e "$Q/claims/$TX" ] && echo yes || echo no)"
ls -la --time-style=+%m-%d_%H:%M "$JD"
open=$(awk -F, 'NR>1{print $1}' "$X/run/d1x_tasks.csv" | while read -r t; do
         [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done)
n=$(printf '%s' "$open" | grep -c . || true)
log "unfinished $n [$(echo $open)]"
if [ "$n" -eq 0 ]; then
    printf '%s unfinished 0 running_workers 0 (%s user_stop D-30c)\n' "$(date '+%F %T')" "$TX" > "$SS/LABELS_DONE"
    log "LABELS_DONE: $(cat "$SS/LABELS_DONE")"
fi
squeue -h -u "$USER" -o '%i %j %T %M'
log "end"
