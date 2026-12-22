#!/bin/bash
#SBATCH --job-name=d1v2_cyc
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2/logs/%x_%j.out
# analysis/d1x/v2/jobs/cycle.slurm - docs/specs/D1XV2.md 7: unattended run of the 105 rows (no session, no login-node daemon).
# Each run: queue the next run (+1 h) -> put back rows cut by a worker's 48 h wall (D-30) -> interim rule (D-26) ->
# registration check -> keep W_RUN workers and one afterany successor each within MaxSubmit 20 (options = fill_excl.slurm).
# No row left -> v2/jobs/post.slurm. $X/work/M: CYCLE_STOP = no more cycles; W_RUN = number of workers (default 10).
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2; XRUN=$X/run; Q=$X/scratch/queue; M=$X/work/M
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/v2/results PYTHONDONTWRITEBYTECODE=1
CAP=20; KEEP=1; EXCL=n116; LIMIT_DAYS=12
W_RUN=$(cat "$M/W_RUN" 2>/dev/null || echo 10)
LOG=$M/submissions.tsv
echo "host $(hostname) start $(date) W_RUN=$W_RUN"
mkdir -p "$M" "$Q/pbslog"
[ -f "$M/CYCLE_STOP" ] && { echo "CYCLE_STOP: $(head -1 "$M/CYCLE_STOP")"; exit 0; }
[ -f "$Q/STOP" ] && { echo "STOP: $(head -3 "$Q/STOP")"; exit 0; }
"$PY" "$WT/analysis/d1x/v2/v2_run.py" check || exit 3
[ -f "$M/first_fill" ] || date +%s > "$M/first_fill"
if [ $(( $(date +%s) - $(cat "$M/first_fill") )) -gt $(( LIMIT_DAYS * 86400 )) ]; then
    echo "LIMIT: more than $LIMIT_DAYS days since the first fill" | tee "$M/CYCLE_STOP"; exit 0
fi
renew() {
    local try nxt
    for try in 1 2 3; do
        nxt=$(sbatch --parsable -p cpu1,cpu2 --begin=now+1hour "$WT/analysis/d1x/v2/jobs/cycle.slurm" 2>&1) && { echo "next cycle $nxt"; return 0; }
        echo "renew try $try: $nxt"; sleep 60
    done
    echo "NOT RENEWED"; return 1
}

# 1) a failed mark written within 15 min of the end of a worker that hit its wall is a cut, not a result (D-30)
undecided=0
is_cut() {   # $1 worker job id, $2 mtime of the mark -> 0 cut, 1 result, 2 not decidable yet
    local st end e
    [[ "$1" =~ ^[0-9]+$ ]] || return 1
    IFS='|' read -r st end < <(sacct -j "$1" -X -n -P -o State,End 2>/dev/null | head -1)
    case "${st:-}" in
        TIMEOUT*) e=$(date -d "$end" +%s 2>/dev/null) || return 2
                  [ "$2" -ge $(( e - 900 )) ] && return 0; return 1 ;;
        ""|RUNNING*|COMPLETING*) [ $(( $(date +%s) - $2 )) -lt 900 ] && return 2; return 1 ;;
        *) return 1 ;;
    esac
}
for f in "$Q"/failed/*; do
    [ -e "$f" ] || continue
    t=${f##*/}
    w=$(awk 'NR==1{print $1}' "$f"); [ -n "$w" ] || w=$(awk 'NR==1{print $1}' "$Q/claims/$t/owner" 2>/dev/null)
    w=${w%%.*}
    is_cut "$w" "$(stat -c %Y "$f")"; r=$?
    if [ $r -eq 0 ]; then
        mv "$f" "$M/failed_$t.walltime_$(date +%Y%m%d%H%M%S)" && echo "$t: cut by the wall of worker $w, put back"
        rm -f "$Q/workers/$w".cleared.*
    elif [ $r -eq 2 ]; then undecided=$((undecided + 1)); echo "$t: mark of worker $w not decidable yet"; fi
done
left=$(( $(awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
             [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l) + undecided ))
if [ "$left" -eq 0 ]; then
    echo "no row left"
    [ -f "$M/post_submitted" ] && { echo "post already submitted: $(cat "$M/post_submitted")"; exit 0; }
    j=$(sbatch --parsable -p cpu1,cpu2 "$WT/analysis/d1x/v2/jobs/post.slurm" 2>&1) && echo "$j" > "$M/post_submitted" && echo "post $j" && exit 0
    echo "post not submitted: $j"; renew; exit 1
fi
renew || exit 1

# 2) interim rule: the D1 check that the workers run at 50 finished rows; the ok fraction is not a STOP reason (D-12, D-26)
"$PY" - "$XRUN/results/INTERIM_state.json" "$Q/STOP" <<'PYEOF'
import json, os, sys
src, stop = sys.argv[1:]
keep = ("같은 사유 pipeline", "라벨 게이트 탈락", "infra_fail", "입체 행 stereo_mismatch")
st = json.load(open(src, encoding="utf-8")) if os.path.isfile(src) else []
hits = [h for e in st if (e.get("threshold") or 0) >= 50 for h in e.get("hits", []) if h.startswith(keep)]
if hits:
    open(stop, "w", encoding="utf-8").write("D1XV2 interim STOP:\n" + "\n".join(hits) + "\n")
    print("STOP written:", hits)
PYEOF
[ -f "$Q/STOP" ] && { echo "STOP: $(head -3 "$Q/STOP")"; exit 0; }

# 3) workers
submit_worker() {   # $1 = dependency job id or empty
    local dep=() out rc
    [ -n "$1" ] && dep=(--dependency="afterany:$1")
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="$gen" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$XRUN/d1x_tasks.csv" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J d1v2w -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    rc=$?
    echo -e "$(date -Is)\t$gen\t$1\t$rc\t$out" >> "$LOG"
    echo "worker ${1:+after $1 }rc $rc $out"
    return $rc
}
gen=v$(date +%m%d%H%M)
mapfile -t RUN < <(squeue -h -u "$USER" -n d1v2w -t R -o %A)
mapfile -t PEND < <(squeue -h -u "$USER" -n d1v2w -t PD -o "%A %E")
n_all=$(squeue -h -u "$USER" -r | wc -l)
free=$(( CAP - KEEP - n_all ))
imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
echo "left $left (undecided $undecided) running ${#RUN[@]} pending ${#PEND[@]} (no dependency $imm) all jobs $n_all free $free"
need=$(( W_RUN - ${#RUN[@]} - imm )); [ "$need" -gt "$left" ] && need=$left
while [ "$need" -gt 0 ] && [ "$free" -gt 0 ]; do
    submit_worker "" || break
    need=$((need - 1)); free=$((free - 1))
done
for r in "${RUN[@]}"; do
    [ "$free" -gt 0 ] && [ "$left" -gt "${#RUN[@]}" ] || break
    has=0; for p in "${PEND[@]}"; do [[ "$p" == *"afterany:$r"* ]] && has=1; done
    [ $has -eq 1 ] && continue
    submit_worker "$r" || break
    free=$((free - 1))
done
"$PY" "$WT/analysis/d1x/v2/v2_run.py" status
echo "end $(date)"
