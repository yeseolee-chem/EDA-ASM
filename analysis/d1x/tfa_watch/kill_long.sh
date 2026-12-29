#!/bin/bash
# analysis/d1x/tfa_watch/kill_long.sh - W-1 (README.md). Runs on one node, inside a d1all or d1rest job (srun --overlap).
# A reaction of a D1XALL or D1XREST block (the "one" process that "pool" of g2_deploy.py or ez_build.py started, --out tfa/bNN/run or
# tfr/bNN/run) that has run LIMIT_H hours or more gets the marker .fail_timeout in g2lf_final/<rxn_id> and is ended with all its children: the
# pool then reads it as failed and never starts it again. From WARN_H hours on a reaction is only written to the log.
set -u
D=/gpfs/tmp_cpu2/yeseo1ee/d1x; LIMIT_H=${LIMIT_H:-8}; WARN_H=${WARN_H:-4}
host=$(hostname -s); now=$(date '+%F %T')
kids() { local c; for c in $(pgrep -P "$1"); do echo "$c"; kids "$c"; done; }
for pid in $(pgrep -u "$USER" -f 'analysis/(deploy/g2_deploy|d1x/ez/ez_build)\.py one '); do
    ppid=$(ps -o ppid= -p "$pid" | tr -d ' ')
    [ -n "$ppid" ] && tr '\0' ' ' < "/proc/$ppid/cmdline" 2>/dev/null | grep -Eq '(g2_deploy|ez_build)\.py pool ' || continue   # its children share the command line
    read -r -a arg < <(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    T=""; root=""
    for ((i = 0; i < ${#arg[@]}; i++)); do
        [ "${arg[i]}" = one ] && T=${arg[i + 1]:-}
        [ "${arg[i]}" = --out ] && root=${arg[i + 1]:-}
    done
    [[ $T =~ ^TX[0-9]+$ && $root =~ ^$D/(tfa|tfr)/b[0-9]{2}/run$ ]] || continue    # D1XALL and D1XREST reactions only
    et=$(ps -o etimes= -p "$pid" | tr -d ' '); [ -n "$et" ] || continue
    h=$(awk -v s="$et" 'BEGIN {printf "%.1f", s / 3600}')
    [ "$et" -ge $((WARN_H * 3600)) ] || continue
    rid=$((3000000 + 10#${T#TX})); fin=$root/g2lf_final/$rid                  # rxn_id = META0 + row number (all_run.rows)
    [ "$et" -ge $((LIMIT_H * 3600)) ] || { echo "$now $host long $T $rid $h h"; continue; }
    if [ -e "$fin/.done" ] || compgen -G "$fin/.fail_*" > /dev/null; then echo "$now $host $T $rid has a marker already"; continue; fi
    tmp=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^TMPDIR=//p'); tmp=${tmp:-/tmp}
    mkdir -p "$fin" && echo "timeout: $T ran $h h (limit $LIMIT_H h) on $host, job ${SLURM_JOB_ID:-?}, ended $now by analysis/d1x/tfa_watch/kill_long.sh" > "$fin/timeout.$$" \
        && mv "$fin/timeout.$$" "$fin/.fail_timeout" || { echo "$now $host cannot write $fin"; continue; }
    all="$pid $(kids "$pid" | tr '\n' ' ')"
    kill -TERM $all 2> /dev/null; sleep 15; kill -KILL $all 2> /dev/null
    [ -e "$fin/.done" ] && { rm -f "$fin/.fail_timeout"; echo "$now $host $T finished just now, marker taken back"; continue; }
    rm -rf "$tmp/d1dep_$pid" "$tmp/d1ez_$pid"                                  # its node-local work folder (cmd_one of g2_deploy, ez_build)
    echo "$now $host ended $T $rid after $h h, processes $all"
done
