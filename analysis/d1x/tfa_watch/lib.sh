# analysis/d1x/tfa_watch/lib.sh - functions of watch.slurm and worker.slurm (README.md W-1 to W-4). Needs WT.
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
part() { [ "$1" -gt 48 ] && echo cpu2 || echo cpu1,cpu2; }      # a cpu1 node has 48 cores; a larger job that names both partitions never starts (BadConstraints)
excl() { { echo n116; ls "$D/tfa/ctl/bad_nodes" 2> /dev/null; ls "$D/tfr/ctl/bad_nodes" 2> /dev/null; } | sort -u | paste -sd,; }
box() {     # W-4: one copy per job, on the node, of the programs that a reaction uses (python, autodE, xtb, OpenMPI: 1.1 GB). bwrap shows it to the
            # workers at the usual path, so nothing registered changes. From the shared storage every python child process waited for the file
            # system. BOX stays empty (= shared storage, as before) with ctl/NO_COPY, or when the copy cannot be made or differs.
    local e=${ENV_SRC:-/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env} parts="venv python-3.9.5 autodE src xtb-6.7.1 openmpi-4.1.8f" d q t=$SECONDS
    BOX=(); local at=${COPY_DIR:-/tmp}; COPY=$at/d1env_$ID
    if q=$(squeue -h -u "$USER" -o %A) && grep -qx "$ID" <<< "$q"; then      # copies that a killed job left on this node
        for d in "$at"/d1env_*; do [ -O "$d" ] && [ "$d" != "$COPY" ] && ! grep -qx "${d##*_}" <<< "$q" && rm -rf "$d"; done
    fi
    [ ! -e "$D/tfa/ctl/NO_COPY" ] && command -v bwrap > /dev/null && awk '/^MemAvailable/ {exit $2 < 50 * 1048576}' /proc/meminfo \
        || { log "programs from the shared storage (NO_COPY, no bwrap or less than 50 GB of memory free)"; return 0; }
    trap 'rm -rf "$COPY"' EXIT; rm -rf "$COPY"; mkdir -m 700 "$COPY"
    (for d in $parts; do cp -a "$e/$d" "$COPY/" & done; wait) 2> /dev/null
    same() { (cd "$1" && find $parts \( -type f -printf '%s %m %p\n' \) -o \( -type l -printf '%l %p\n' \) | sort | sha256sum) 2>&1; }
    if [ "$(same "$e")" = "$(same "$COPY")" ] && BOX=(bwrap --dev-bind / /) && for d in $parts; do BOX+=(--bind "$COPY/$d" "$e/$d"); done \
        && [ "$("${BOX[@]}" stat -c %d "$e/venv" 2> /dev/null)" = "$(stat -c %d "$COPY")" ]; then
        log "programs from the copy $COPY, made in $((SECONDS - t)) s"
    else BOX=(); rm -rf "$COPY"; log "programs from the shared storage: the copy failed"; fi
}
lane() {    # for lanes(): start worker $1 on calculation $2, no new chunk after $3 hours. CAP=0: it submits no other worker
    CAP=0 SLURM_CPUS_PER_TASK=24 LAST=$3 "${BOX[@]}" bash "$WT/analysis/d1x/$2/jobs/work.slurm" >> "$D/$2/logs/${SLURM_JOB_NAME}_${ID}_$1.out" 2>&1 &
    pid[$1]=$!; of[$1]=$2
}
drop() {    # $1 = log, $2 = calculation of a worker that broke off: its piece is free at once, not only when this job has left the queue
    local q=$D/$2/queue l t c own; l=$(grep -E '^== next: (chunk|tokens) ' "$1" | tail -1)
    t=$(awk '{print $3 "-" $4}' <<< "$l"); [ -n "$l" ] && [ ! -e "$q/done/$t" ] || return 0
    c=$(ls -d "$q/claims/$t".g* 2> /dev/null | sort -V | tail -1); [ -n "$c" ] && [ ! -e "$c/back" ] || return 0
    own=$(cat "$c/owner" 2> /dev/null)                        # "<job> <node> <date> <time>", written just before the line in the log;
    [ "${own%% *}" = "$ID" ] && [[ ! "${own#* * }" > "$(awk '{print $(NF - 1), $NF}' <<< "$l")" ]] || return 0      # later = another worker of this job
    echo cut > "$c/back"; log "$t of $2 given back"
}
lanes() {   # W-3: registered workers of $1 side by side, one for every LANE cores of this job. Each is told 24 cores, as registered: 6
            # reactions at a time x 4 threads, of which about 13 cores are busy. Back when none works any more. A worker that ended while others
            # still work is started again: at once when D1XALL has given out its last chunk (it goes on with D1XREST), else after an hour (HOLD
            # taken away, error on this node). After an error only one an hour, and none any more when one of these ends with an error too: the
            # fault of the node lasts, and 3 errors in one chunk are a STOP of everything.
    local p=$1 n=$((SLURM_CPUS_PER_TASK / LANE)) i rc f on now works err=0 at=0 pid=() of=() next=() again=()
    [ "$n" -ge 1 ] || n=1; box
    for ((i = 1; i <= n; i++)); do again[i]=0; lane "$i" "$p" 42; done
    log "$n workers of $p side by side on $SLURM_CPUS_PER_TASK cores, logs $D/$p/logs/${SLURM_JOB_NAME}_${ID}_1..$n.out"
    while true; do
        on=0; works=" $(jobs -rp | tr '\n' ' ') "; now=$(date +%s)
        for ((i = 1; i <= n; i++)); do
            [ "${pid[i]}" != 0 ] || continue
            [[ $works == *" ${pid[i]} "* ]] && { on=$((on + 1)); continue; }
            wait "${pid[i]}"; rc=$?; pid[i]=0; next[i]=$((now + ${AGAIN:-3600})); f=$D/${of[i]}/logs/${SLURM_JOB_NAME}_${ID}_$i.out
            log "worker $i of ${of[i]} ended, rc $rc, after $(((now - T0) / 60)) min: $(tail -1 "$f" | cut -c1-100)"
            if [ $rc -ne 0 ] || tail -3 "$f" | grep -q 'this node gives errors'; then
                at=${next[i]}; [ "${again[i]}" = 0 ] && [ "$err" != stay ] && err=1 || err=stay
            elif [ "$(phase)" != "${of[i]}" ]; then next[i]=0; fi
            [ $rc -eq 0 ] || drop "$f" "${of[i]}"
        done
        [ $on -gt 0 ] || { [ "${#BOX[@]}" = 0 ] || rm -rf "$COPY"; return 0; }
        for ((i = 1; i <= n; i++)); do
            [ "${pid[i]}" = 0 ] && [ "$err" != stay ] && [ "$now" -ge "${next[i]}" ] && [ "$now" -ge "$at" ] && [ $((now - T0)) -lt 86400 ] || continue
            next[i]=$((now + ${AGAIN:-3600})); p=$(phase)
            [ "$p" != none ] && [ ! -e "$D/$p/ctl/STOP" ] && [ ! -e "$D/$p/ctl/HOLD" ] || continue
            awk '/^MemAvailable/ {exit $2 < 100 * 1048576}' /proc/meminfo || { log "worker $i not started again: less than 100 GB of memory free"; continue; }
            lane "$i" "$p" $((30 - (now - T0) / 3600)); again[i]=1; log "worker $i started again on $p"      # its clock starts anew: 30 h of this
            [ "$err" = 0 ] || at=${next[i]}                                                                 # job, so that a slow chunk ends in time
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
        out=$(clean sbatch --parsable -p "$(part "$nc")" -J "$name" -o "$D/$p/logs/%x_%j.out" --cpus-per-task="$nc" --mem="$((nc * 4))G" \
              --exclude="$(excl)" "$W/worker.slurm" "$p" 2>&1) || { log "fill: not submitted: $out"; return; }
        log "fill: $name job $out submitted ($((n + 1)) of $want, $nc cores)"
    done
}
refill() {  # both calculations; tfa too after the turn: its token stages and final may be left. $1 as $2 of fill
    [ -e "$D/tfa/queue/done/final" ] || fill tfa "${1:-}"
    [ "$(phase)" = tfr ] && fill tfr "${1:-}"
}
