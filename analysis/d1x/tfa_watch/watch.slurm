#!/bin/bash
#SBATCH --job-name=d1all_watch
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa_watch/watch.slurm - W-1 to W-3 (README.md): one worker job that also watches. It works as worker.slurm does, on D1XALL
# (tfa) until D1XALL has given out its last chunk, then on D1XREST (tfr). Beside it, every 30 min: marks of bad nodes older than 12 h go,
# one next watch job is in the queue (afterany, so the watch goes on after an end at the wall clock too), the worker jobs are filled up to
# W_RUN, and kill_long.sh runs on every node with a d1all or d1rest job.
set -u
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}; export WT
source "$WT/analysis/d1x/tfa_watch/lib.sh" || exit 3
sub() {
    local p nc; p=$(phase); [ "$p" = tfr ] || p=tfa; nc=$(num "$p/ctl/JOB_CORES" 48)
    clean sbatch --parsable -p "$(part "$nc")" --cpus-per-task="$nc" --mem="$((nc * 4))G" --exclude="$(excl)" "$@" "$W/watch.slurm"
}
waiting() { squeue -h -u "$USER" -n d1all_watch -t PD -o %A | head -1; }
next_watch() {  # one watch job waits for the end of this one; asked for again every 30 min, so one failed sbatch does not end the chain
    local q n
    q=$(squeue -h -u "$USER" -n d1all_watch -t PD -o %A) && [ -z "$q" ] || return 0
    if n=$(sub --dependency=afterany:"$ID"); then log "next watch job $n submitted"; else log "next watch job not submitted"; fi
}
fresh() {   # W-2: a bad node stays out for 12 h; STOP at 4 marks (all_run.py MAX_BAD) then means 4 nodes in 12 h, not in the whole run
    local f
    for f in "$D"/tfa/ctl/bad_nodes/* "$D"/tfr/ctl/bad_nodes/*; do
        [ -n "$(find "$f" -maxdepth 0 -type f -mmin +720 2> /dev/null)" ] || continue
        log "bad node $(basename "$f") is used again after 12 h ($(cat "$f"))"; rm -f "$f"
    done
}
quit() {    # why this watch ends now, if it does
    local p f
    [ -e "$D/tfa/ctl/WATCH_OFF" ] && { echo WATCH_OFF; return 0; }
    p=$(phase); [ "$p" = none ] && { echo "nothing left"; return 0; }
    for f in STOP HOLD; do [ -e "$D/$p/ctl/$f" ] && { echo "$p/ctl/$f"; return 0; }; done
    return 1
}
pack_part() {   # bundle accounts only ($D/PART): all results of this part in one tar.gz (+ .sha256), to be moved back and merged
    local k out f a=() b=(); [ -e "$D/PART" ] && k=$(tr -dc 0-9 < "$D/PART") && [ -n "$k" ] || return 0
    out=$D/d1xb_part${k}_results.tar.gz; [ -s "$out" ] && return 0
    { echo "D1X bundle part $k, packed $(date '+%F %T') on $(hostname -s) by job $ID, folder $D"
      echo "code $(git -C "$WT" log --format='%h %s' -1 | cat), built from $(cat "$D/../../SOURCE_HEAD" 2> /dev/null)"
      cat "$D/tfa/progress.txt" "$D/tfr/progress.txt" 2> /dev/null; } > "$D/MANIFEST.txt"
    for f in PART MANIFEST.txt tfa/queue tfr/queue tfa/logs tfr/logs tfa/watch tfa/progress.txt tfr/progress.txt \
             $(awk -F, -v k="$k" 'NR > 1 && $3 == k {printf "%s/b%02d\n", $1, $2}' "$WT/analysis/d1x/bundle/parts.csv"); do
        [ -e "$D/$f" ] && a+=("$f")
    done
    for f in analysis/d1x/tfa/results/forms_all.csv.gz analysis/d1x/tfa/results/tokens_all.csv.gz \
             analysis/d1x/tfr/results/forms_all.csv.gz analysis/d1x/tfr/results/tokens_all.csv.gz; do
        [ -e "$WT/$f" ] && b+=("$f")
    done
    tar -cf - --exclude='*/run/g2ref' -C "$D" "${a[@]}" -C "$WT" "${b[@]}" | if command -v pigz > /dev/null; then pigz -p 4; else gzip; fi > "$out.tmp"
    local rc=("${PIPESTATUS[@]}")
    [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] || { log "results not packed: tar ${rc[0]}, gzip ${rc[1]}"; rm -f "$out.tmp"; return 1; }
    mv "$out.tmp" "$out" && (cd "$D" && sha256sum "$(basename "$out")" > "$out.sha256") && log "results packed: $out ($(($(stat -c %s "$out") / 1000000)) MB)"
}
watch() {
    local j n
    while true; do
        fresh; next_watch; refill
        squeue -h -u "$USER" -t R -o '%j %A %N' | awk '$1 == "d1all" || $1 == "d1rest" || $1 == "d1all_watch" {print $2, $3}' | sort -k2,2 -u |
        while read -r j n; do                                     # one job per node: kill_long.sh sees all processes there
            clean timeout 300 srun --jobid="$j" --overlap -N1 -n1 -c1 --mem=200M bash "$W/kill_long.sh" < /dev/null >> "$D/tfa/watch/watch.log" 2>&1
        done
        sleep "${EVERY:-1800}"
    done
}
why=$(quit) && { [ "$why" = "nothing left" ] && pack_part; log "WATCH END $why"; exit 0; }
[ -z "$(squeue -h -u "$USER" -n d1all_watch -t PD,R -o %A | grep -vx "$ID")" ] || { log "WATCH END another watch job is in the queue"; exit 0; }
fresh
if [ -e "$D/tfa/ctl/bad_nodes/$(hostname -s)" ] || [ -e "$D/tfr/ctl/bad_nodes/$(hostname -s)" ]; then
    n=$(sub) && { log "WATCH END this node gave errors, moved to $n"; exit 0; }
    log "this node gave errors, but the move was not submitted: the watch goes on here"
fi
next_watch
p=$(phase); mkdir -p "$D/tfa/watch"
log "watch job $ID on $(hostname -s) works on $p"
watch & wp=$!
lanes "$p"
kill "$wp" 2> /dev/null
log "worker part ($p) ended after $((($(date +%s) - T0) / 60)) min"
if why=$(quit); then
    [ "$why" = "nothing left" ] && pack_part
    n=$(waiting); [ -n "$n" ] && scancel "$n"; log "WATCH END $why, next watch job ${n:-none} cancelled"
    exit 0
fi
old=$(waiting)
if [ $(($(date +%s) - T0)) -lt 3600 ] && n=$(sub --begin=now+1hour); then      # the new one first: a failed sbatch leaves the old one
    [ -n "$old" ] && scancel "$old"; log "the worker part was short: next watch job $n starts in an hour"
fi
next_watch
