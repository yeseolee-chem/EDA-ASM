#!/bin/bash
#SBATCH --job-name=d1x_wguard
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/wallguard.slurm — DECISIONS D-30b. Keeps a row cut by a worker's 48 h wall from counting as finished.
# A worker killed by its wall can leave a $Q/failed/<TX> mark (often empty) while the claim stays (TX468082, D-30; 1 of
# 5 wall cuts so far). The label waiter (surrogate/jobs/wait_labels.slurm) would then write LABELS_DONE and the cycle
# (jobs/cycle.slurm) would stop renewing, although the row is only interrupted. Every 20 s, for each row in $TXS:
#   failed mark whose writer (or, for an empty mark, the claim owner) ended TIMEOUT or was within 15 min of its end
#     -> move the mark to work/M/failed_<TX>.walltime_<stamp>, remove that worker's .cleared markers (D-30), re-queue
#        the cycle if none is queued. The next worker takes the claim over from ts.tar (dead-owner takeover, 15 min).
#   any other failed mark -> left in place (logged): the row counts as finished.
# A LABELS_DONE written while a row in $TXS has neither a done nor a failed mark is moved aside and the waiter re-queued.
# Ends when every row has a done mark or a non-wall failed mark. Reads queue markers and SLURM state only (no label value).
set -uo pipefail
TXS=${TXS:-TX400949}
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; Q=$X/scratch/queue; SS=$X/surrogate
log() { echo "$(date '+%F %T') $*"; }
stamp() { date +%Y%m%d%H%M%S; }

is_wall() {   # $1 = worker job id -> 0 wall cut · 1 not a wall cut · 2 not decidable yet
    local w=$1 st e
    [[ "$w" =~ ^[0-9]+$ ]] || return 1
    st=$(squeue -h -j "$w" -o %T 2>/dev/null | head -1)
    if [ "$st" = RUNNING ]; then
        e=$(squeue -h -j "$w" -o %e 2>/dev/null | head -1)
        [ $(( $(date -d "$e" +%s 2>/dev/null || echo 0) - $(date +%s) )) -le 900 ] && return 0
        return 1
    fi
    [ -n "$st" ] && return 2                                  # COMPLETING etc.: wait for the final state
    st=$(sacct -j "$w" -X -n -o State 2>/dev/null | awk 'NR==1{print $1}')
    [ -n "$st" ] || return 2
    [ "$st" = TIMEOUT ] && return 0
    return 1
}
ensure_cycle() {
    [ "$(squeue -h -u "$USER" -n d1x_cyc 2>/dev/null | wc -l)" -gt 0 ] && return 0
    [ -f "$X/work/M/CYCLE_STOP" ] && { log "no cycle queued, CYCLE_STOP present — not re-queued"; return 0; }
    log "no cycle queued — re-queued: $(sbatch --parsable -p cpu1,cpu2 "$WT/analysis/d1x/jobs/cycle.slurm" 2>&1)"
}

declare -A FIN
log "start TXS=$TXS"
last=0
while :; do
    for t in $TXS; do
        [ -n "${FIN[$t]:-}" ] && continue
        if [ -e "$Q/done/$t" ]; then FIN[$t]=done; log "$t done: $(cat "$Q/done/$t" 2>/dev/null)"; continue; fi
        [ -e "$Q/failed/$t" ] || continue
        w=$(awk '{print $1}' "$Q/failed/$t" 2>/dev/null); w=${w%%.*}
        [ -n "$w" ] || { w=$(awk '{print $1}' "$Q/claims/$t/owner" 2>/dev/null); w=${w%%.*}; }
        is_wall "$w"; r=$?
        if [ $r -eq 0 ]; then
            dst=$X/work/M/failed_$t.walltime_$(stamp)
            mv "$Q/failed/$t" "$dst" && log "$t: wall cut of worker $w — failed mark ($(wc -c < "$dst") B) moved to $dst"
            rm -fv "$Q/workers/$w".cleared.* 2>/dev/null
            ensure_cycle
        elif [ $r -eq 1 ]; then
            FIN[$t]=failed; log "$t: failed mark by worker ${w:-?} is not a wall cut — left in place: $(cat "$Q/failed/$t" 2>/dev/null)"
        fi
    done
    if [ -e "$SS/LABELS_DONE" ]; then
        for t in $TXS; do
            if [ ! -e "$Q/done/$t" ] && [ ! -e "$Q/failed/$t" ]; then
                mv "$SS/LABELS_DONE" "$SS/LABELS_DONE.premature_$(stamp)" && log "LABELS_DONE moved aside ($t unfinished)"
                [ "$(squeue -h -u "$USER" -n d1xs_wait 2>/dev/null | wc -l)" -gt 0 ] \
                    || log "label waiter re-queued: $(sbatch --parsable -p cpu1,cpu2 "$WT/analysis/d1x/surrogate/jobs/wait_labels.slurm" 2>&1)"
                break
            fi
        done
    fi
    open=0; for t in $TXS; do [ -n "${FIN[$t]:-}" ] || open=$((open+1)); done
    [ $open -eq 0 ] && { log "every row finished — guard ends"; break; }
    now=$(date +%s)
    if [ $(( now - last )) -ge 600 ]; then
        last=$now
        for t in $TXS; do
            [ -n "${FIN[$t]:-}" ] && continue
            log "$t: claim owner $(awk '{print $1, $3}' "$Q/claims/$t/owner" 2>/dev/null) · failed mark $([ -e "$Q/failed/$t" ] && echo yes || echo no) · workers running $(squeue -h -u "$USER" -n d1xw -t R 2>/dev/null | wc -l)"
        done
        ensure_cycle
    fi
    sleep 20
done
