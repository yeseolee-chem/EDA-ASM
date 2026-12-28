#!/bin/bash
#SBATCH --job-name=d1rest
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/work.slurm - docs/specs/D1XREST.md 5: one worker, the same program as tfa/jobs/work.slurm (D1XALL) on the list
# of this calculation. $A/ctl: W_RUN, NC, HOLD, STOP as there.
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
CAP=${CAP:-19}; EXCL=n116; ID=${SLURM_JOB_ID:?}; LAST=${LAST:-42}
num() { local v; v=$(tr -dc 0-9 < "$A/ctl/$1" 2>/dev/null); echo "${v:-$2}"; }
top_up() {   # $1 = 1 when this worker is about to end
    local want open n all nc x out k
    [ -e "$A/ctl/STOP" ] || [ -e "$A/ctl/HOLD" ] && return
    want=$(num W_RUN 8); nc=$(num NC 24); open=$(rx rest_run.py open | tail -1)
    [[ "$open" =~ ^[0-9]+$ ]] || return
    [ "$want" -le "$open" ] || want=$open
    x=$( (echo $EXCL; ls "$A/ctl/bad_nodes") | paste -sd,)
    for k in 1 2 3 4 5 6 7 8 9 10; do
        n=$(squeue -h -u "$USER" -n d1rest -o %A) && all=$(squeue -h -u "$USER" -r -o %A) || { echo "squeue failed"; return; }
        n=$(($(wc -w <<< "$n") - $1)); all=$(wc -w <<< "$all")
        [ "$n" -lt "$want" ] && [ "$all" -lt "$CAP" ] || return
        out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="${SBATCH_PATH:-/usr/bin:/bin}" LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 \
              --cpus-per-task="$nc" --mem="$((nc * 4))G" --exclude="$x" "$P/jobs/work.slurm" 2>&1) || { echo "not submitted: $out"; sleep "${NAP:-60}"; continue; }
        echo "worker $out submitted ($((n + 1)) of $want), without $x"
    done
}
one_chunk() {   # $1 chunk, $2 block
    use_block "$2"
    step rx rest_run.py ids "$1"
    try d1 "$WT/analysis/deploy/g2_deploy.py" pool "$B/ids_$1.csv" $((NC / 4)) 4 $M
    step rx rest_run.py scan "$1"
    try d1 "$WT/analysis/d1x/ez/ez_build.py" pool $((NC / 4)) 4 --todo "$B/todo_$1.csv" --donors "$SE/donors.csv" $M
    try rx rest_run.py status "$1"
}
tokens() {      # $1 block; every stage keeps what it has finished
    use_block "$1"
    [ -e "$B/PACKED" ] && { try rx rest_run.py pack "$1"; return; }
    try rx rest_run.py collect "$1" && try d1 "$WT/analysis/d1x/g2/m_x.py" run \
        && try ft d1all_F ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge || return
    try ft d1all_T ../deploy/tokens_lf.py atoms 0 1 ::: ../deploy/tokens_lf.py gate ::: ../deploy/tokens_lf.py tokens    # judged by gate
    try rx rest_run.py gate "$1" && try rx rest_run.py pack "$1"
}
step rx rest_run.py check
top_up 0
while [ $(($(date +%s) - T0)) -lt $((LAST * 3600)) ]; do
    rank=$(squeue -h -u "$USER" -n d1rest -t R -o %A | sort -n | grep -n "^$ID\$" | cut -d: -f1)
    [ "${rank:-1}" -le "$(num W_RUN 8)" ] || { echo "WORK END more workers than W_RUN $(date)"; exit 0; }
    said=$(rx rest_run.py claim) || { echo "$said"; echo "claim failed"; exit 3; }
    said=$(tail -1 <<< "$said"); echo "== next: $said $(date '+%F %T')"
    read -r what n b <<< "$said"
    case $what in
        chunk)  one_chunk "$n" "$b"; rc=$?
                [ $rc -eq 5 ] && { echo "WORK END this node gives errors $(date)"; top_up 1; exit 0; }
                [ $rc -eq 0 ] || { echo "STOP: rc $rc: chunk $n"; exit 3; } ;;
        tokens) tokens "$n"; rx rest_run.py tokened "$n" $? ;;
        final)  rx rest_run.py final ;;
        wait)   echo "WORK END the rest is in the hands of other workers $(date)"; exit 0 ;;
        *)      echo "WORK END $said $(date)"; exit 0 ;;
    esac
    rx rest_run.py progress > /dev/null
    top_up 0
done
top_up 1
echo "WORK END, time is up $(date)"
