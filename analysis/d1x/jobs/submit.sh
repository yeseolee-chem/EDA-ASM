#!/bin/bash
# analysis/d1x/jobs/submit.sh — D1X worker submission (spec 7-1, DECISIONS D-13). Runs on a COMPUTE node only
# (sbatch analysis/d1x/jobs/submit.slurm), never on the login node.
#
#   bash submit.sh fill            # keep 10 D1 workers running and give each running worker one afterany successor,
#                                  #   within MaxSubmit 20 (one task slot is always left for status jobs)
#   bash submit.sh k2 <job_id>     # K-2: one worker on a one-row task list (the same queue; M then skips the row)
#
# Every call first runs `sample.py check` (prereg at HEAD, registered sha256, installed task list) and exits 3 on failure.
# Workers are D1's nurion/worker.pbs (8 cores, 48 GB, 48 h, --no-requeue) with the qsub-shim environment
# (env -i + GEN SLOTS NC WALL_H SIZE_MIN SIZE_MAX TASKS + SPEED QUOTA_KB_FRAC TMP_MIN_GB of ubai/relay.conf) plus
# MANIFEST, PACK (verify only, keeps .gbw) and the interim thresholds of spec 7-3.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; XRUN=$X/run; Q=$X/scratch/queue
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
W_RUN=10; CAP=20; KEEP=1
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit.sh: compute node only (sbatch jobs/submit.slurm)"; exit 2; }
"$PY" "$WT/analysis/d1x/sample.py" check || exit 3
mkdir -p "$Q/pbslog" "$X/work/M"
LOG=$X/work/M/submissions.tsv

submit_worker() {   # $1 = tasks file, $2 = dependency job id (optional), $3 = generation label
    local dep=() out
    [ -n "${2:-}" ] && dep=(--dependency="afterany:$2")
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="${3:-x}" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$1" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J d1xw -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    local rc=$?
    echo -e "$(date -Is)\t${3:-x}\t$1\t${2:-}\t$rc\t$out" >> "$LOG"
    [ $rc -eq 0 ] && echo "${out%%;*}"
}

unfinished() {      # task rows not yet done / failed
    awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
        [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l
}

case "${1:-}" in
  fill)
    [ -f "$Q/STOP" ] && { echo "STOP 있음 — 제출하지 않음: $(head -1 "$Q/STOP")"; exit 0; }
    left=$(unfinished)
    [ "$left" -gt 0 ] || { echo "남은 작업 없음"; exit 0; }
    mapfile -t RUN < <(squeue -h -u "$USER" -n d1xw -t R -o %A)
    mapfile -t PEND < <(squeue -h -u "$USER" -n d1xw -t PD -o "%A %E")
    n_all=$(squeue -h -u "$USER" | wc -l)
    free=$(( CAP - KEEP - n_all ))
    imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
    echo "남은 작업 $left · 실행 ${#RUN[@]} · 대기 ${#PEND[@]} (의존 없음 $imm) · 전체 $n_all · 여유 $free"
    gen=$(date +%m%d%H%M)
    need=$(( W_RUN - ${#RUN[@]} - imm )); [ "$need" -gt "$left" ] && need=$left
    while [ "$need" -gt 0 ] && [ "$free" -gt 0 ]; do
        j=$(submit_worker "$XRUN/d1x_tasks.csv" "" "$gen") && echo "worker $j"; need=$((need - 1)); free=$((free - 1))
    done
    # one successor per running worker (only while work is left beyond what the running workers hold)
    for r in "${RUN[@]}"; do
        [ "$free" -gt 0 ] || break
        [ "$left" -gt "${#RUN[@]}" ] || break
        has=0; for p in "${PEND[@]}"; do [[ "$p" == *"afterany:$r"* ]] && has=1; done
        [ $has -eq 1 ] && continue
        j=$(submit_worker "$XRUN/d1x_tasks.csv" "$r" "$gen") && echo "successor $j (after $r)"; free=$((free - 1))
    done
    ;;
  k2)
    t=${2:?k2 needs a job_id}
    mkdir -p "$X/work/K"
    { head -1 "$XRUN/d1x_tasks.csv"; awk -F, -v t="$t" 'NR>1 && $1==t' "$X/work/S/d1x_tasks.csv"; } > "$X/work/K/k2_tasks.csv"
    [ "$(wc -l < "$X/work/K/k2_tasks.csv")" -eq 2 ] || { echo "$t 가 첫 제출 목록에 없다"; exit 2; }
    j=$(submit_worker "$X/work/K/k2_tasks.csv" "" "k2") && echo "K-2 worker $j"
    ;;
  *) echo "usage: submit.sh fill | k2 <job_id>"; exit 2 ;;
esac
