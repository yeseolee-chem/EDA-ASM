# analysis/d1x/tfa_watch/lib.sh - functions of watch.slurm and worker.slurm (README.md W-1 to W-3). Needs WT.
# p = tfa (D1XALL) or tfr (D1XREST); control files in $D/<p>/ctl: W_RUN = number of worker jobs, JOB_CORES = cores per job (default 48), HOLD, STOP.
D=/gpfs/tmp_cpu2/yeseo1ee/d1x; W=$WT/analysis/d1x/tfa_watch; ID=${SLURM_JOB_ID:?}; T0=$(date +%s)
LANE=12                                                       # cores for one registered worker, see lanes()
log() { echo "$(date '+%F %T') $*"; }
num() { local v=""; [ -e "$D/$1" ] && v=$(tr -dc 0-9 < "$D/$1"); echo "${v:-$2}"; }     # number in a control file, or the default
clean() { env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C WT="$WT" "$@"; }
turn() (    # "go" once D1XALL has given out its last chunk (tfr/rest_run.py turn reads the D1XALL queue, writes nothing)
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && D1XALL_SCRATCH=$D/tfr PYTHONDONTWRITEBYTECODE=1 python analysis/d1x/tfr/rest_run.py turn | tail -1
)
phase() {   # the calculation that comes now: tfa, tfr or none
    if [ ! -e "$D/tfa/queue/done/final" ] && { [ ! -d "$D/tfr/queue" ] || [ "$(turn)" != go ]; }; then echo tfa
    elif [ -d "$D/tfr/queue" ] && [ ! -e "$D/tfr/queue/done/final" ]; then echo tfr
    else echo none; fi
}
pieces() (  # chunks, token stages and final of $1 that a worker holds or could take now
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && if [ "$1" = tfa ]; then python analysis/d1x/tfa/all_run.py open; else D1XALL_SCRATCH=$D/tfr python analysis/d1x/tfr/rest_run.py open; fi | tail -1
)
excl() { { echo n116; ls "$D/tfa/ctl/bad_nodes" 2> /dev/null; ls "$D/tfr/ctl/bad_nodes" 2> /dev/null; } | sort -u | paste -sd,; }
lane() {    # for lanes(): start worker $1 on calculation $2, no new chunk after $3 hours. CAP=0: it submits no other worker
    CAP=0 SLURM_CPUS_PER_TASK=24 LAST=$3 bash "$WT/analysis/d1x/$2/jobs/work.slurm" >> "$D/$2/logs/${SLURM_JOB_NAME}_${ID}_$1.out" 2>&1 &
    pid[$1]=$!; of[$1]=$2
}
drop() {    # $1 = log, $2 = calculation of a worker that broke off: its piece is free at once, not only when this job has left the queue
    local q=$D/$2/queue t c
    t=$(grep -E '^== next: (chunk|tokens) ' "$1" | tail -1 | awk '{print $3 "-" $4}'); [ -n "$t" ] && [ ! -e "$q/done/$t" ] || return 0
    c=$(ls -d "$q/claims/$t".g* 2> /dev/null | sort -V | tail -1)
    [ -n "$c" ] && [ ! -e "$c/back" ] && grep -q "^$ID " "$c/owner" && echo cut > "$c/back" && log "$t of $2 given back"
}
lanes() {   # W-3: registered workers of $1 side by side, one for every LANE cores of this job. Each is told 24 cores, as registered: 6
            # reactions at a time x 4 threads, of which about 13 cores are busy. Back when none works any more. A worker that ended while others
            # still work is started again after an hour with the calculation that comes now (error on the node, D1XALL given out, HOLD taken
            # away); after its second error not again, because 3 errors in one chunk are a STOP.
    local p=$1 n=$((SLURM_CPUS_PER_TASK / LANE)) i rc f on now works pid=() of=() next=() bad=()
    [ "$n" -ge 1 ] || n=1
    for ((i = 1; i <= n; i++)); do bad[i]=0; lane "$i" "$p" 42; done
    log "$n workers of $p side by side on $SLURM_CPUS_PER_TASK cores, logs $D/$p/logs/${SLURM_JOB_NAME}_${ID}_1..$n.out"
    while true; do
        on=0; works=" $(jobs -rp | tr '\n' ' ') "; now=$(date +%s)
        for ((i = 1; i <= n; i++)); do
            [ "${pid[i]}" != 0 ] || continue
            [[ $works == *" ${pid[i]} "* ]] && { on=$((on + 1)); continue; }
            wait "${pid[i]}"; rc=$?; pid[i]=0; next[i]=$((now + ${AGAIN:-3600})); f=$D/${of[i]}/logs/${SLURM_JOB_NAME}_${ID}_$i.out
            log "worker $i of ${of[i]} ended, rc $rc, after $(((now - T0) / 60)) min: $(tail -1 "$f" | cut -c1-100)"
            if [ $rc -ne 0 ] || tail -3 "$f" | grep -q 'this node gives errors'; then bad[i]=$((bad[i] + 1)); fi
            [ $rc -eq 0 ] || drop "$f" "${of[i]}"
        done
        [ $on -gt 0 ] || return 0
        for ((i = 1; i <= n; i++)); do
            [ "${pid[i]}" = 0 ] && [ "${bad[i]}" -lt 2 ] && [ "$now" -ge "${next[i]}" ] && [ $((now - T0)) -lt 108000 ] || continue
            next[i]=$((now + ${AGAIN:-3600})); p=$(phase)
            [ "$p" != none ] && [ ! -e "$D/$p/ctl/STOP" ] && [ ! -e "$D/$p/ctl/HOLD" ] || continue
            awk '/^MemAvailable/ {exit $2 < 100 * 1048576}' /proc/meminfo || { log "worker $i not started again: less than 100 GB of memory free"; continue; }
            lane "$i" "$p" $((36 - (now - T0) / 3600)); log "worker $i started again on $p"     # its own clock starts anew: 36 h of this job, not 42
        done
        sleep "${POLL:-60}"
    done
}
fill() {    # keep W_RUN worker jobs of $1 in the queue, no more than there is work for; $2 = name of the calling job if it is about to end
    local p=$1 name gone=0 nc per want open n all out k
    case $p in tfa) name=d1all ;; tfr) name=d1rest ;; *) return ;; esac
    [ "${2:-}" = "$name" ] && gone=1
    [ -e "$D/$p/ctl/STOP" ] || [ -e "$D/$p/ctl/HOLD" ] && return
    nc=$(num "$p/ctl/JOB_CORES" 48); per=$((nc / LANE)); [ "$per" -ge 1 ] || per=1
    want=$(num "$p/ctl/W_RUN" 8); open=$(pieces "$p")
    [[ "$open" =~ ^[0-9]+$ ]] || return
    open=$(((open + per - 1) / per)); [ "$want" -le "$open" ] || want=$open
    for ((k = 0; k < 20; k++)); do
        n=$(squeue -h -u "$USER" -n "$name" -o %A) && all=$(squeue -h -u "$USER" -r -o %A) || { log "fill: squeue failed"; return; }
        n=$(($(wc -w <<< "$n") - gone)); all=$(wc -w <<< "$all")
        [ "$n" -lt "$want" ] && [ "$all" -lt 19 ] || return
        out=$(clean sbatch --parsable -p cpu1,cpu2 -J "$name" -o "$D/$p/logs/%x_%j.out" --cpus-per-task="$nc" --mem="$((nc * 4))G" \
              --exclude="$(excl)" "$W/worker.slurm" "$p" 2>&1) || { log "fill: not submitted: $out"; return; }
        log "fill: $name job $out submitted ($((n + 1)) of $want, $nc cores)"
    done
}
refill() {  # both calculations; tfa too after the turn: its token stages and final may be left. $1 as $2 of fill
    [ -e "$D/tfa/queue/done/final" ] || fill tfa "${1:-}"
    [ "$(phase)" = tfr ] && fill tfr "${1:-}"
}
