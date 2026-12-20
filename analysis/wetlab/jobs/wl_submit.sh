#!/bin/bash
# analysis/wetlab/jobs/wl_submit.sh — label-level DFT workers (copy of analysis/d1x/jobs/submit.sh 'fill' for $WD).
# COMPUTE node only (sbatch analysis/wetlab/jobs/wl_submit.slurm). Keeps W_RUN workers running and one afterany successor
# per running worker within CAP submitted jobs. Each fill first runs dft_tasks.py check; does nothing while $Q/STOP exists.
# Workers = D1's nurion/worker.pbs of $WD/run with the D1X environment (8 cores, 48 GB, 48 h, PACK verify only),
# with --exclude=$EXCL as D1X fill_excl.slurm (D-27). Unattended refill: wl_cycle.slurm (D1X cycle.slurm, D-29).
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
X=$WD; XRUN=$X/run; Q=$X/scratch/queue
W_RUN=${W_RUN:-10}; CAP=${CAP:-20}; KEEP=1; EXCL=${EXCL:-n116}   # EXCL: nodes whose /tmp < TMP_MIN_GB (D1X D-27)
[ -n "${SLURM_JOB_ID:-}" ] || { echo "wl_submit.sh: compute node only"; exit 2; }
"$D1PY" "$WT/analysis/wetlab/dft_tasks.py" check || exit 3
mkdir -p "$Q/pbslog" "$X/work/M"
LOG=$X/work/M/submissions.tsv

submit_worker() {   # $1 tasks file, $2 dependency job id (optional), $3 generation label
    local dep=() out
    [ -n "${2:-}" ] && dep=(--dependency="afterany:$2")
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="${3:-x}" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$1" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J wlw -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    local rc=$?
    echo -e "$(date -Is)\t${3:-x}\t$1\t${2:-}\t$rc\t$out" >> "$LOG"
    [ $rc -eq 0 ] && echo "${out%%;*}"
}
unfinished() {
    awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
        [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l
}
[ -f "$Q/STOP" ] && { echo "STOP 있음 — 제출하지 않음: $(head -1 "$Q/STOP")"; exit 0; }
left=$(unfinished)
[ "$left" -gt 0 ] || { echo "남은 작업 없음"; exit 0; }
mapfile -t RUN < <(squeue -h -u "$USER" -n wlw -t R -o %A)
mapfile -t PEND < <(squeue -h -u "$USER" -n wlw -t PD -o "%A %E")
n_all=$(squeue -h -u "$USER" | wc -l)
free=$(( CAP - KEEP - n_all ))
imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
echo "남은 작업 $left · 실행 ${#RUN[@]} · 대기 ${#PEND[@]} (의존 없음 $imm) · 전체 $n_all · 여유 $free"
gen=$(date +%m%d%H%M)
need=$(( W_RUN - ${#RUN[@]} - imm )); [ "$need" -gt "$left" ] && need=$left
while [ "$need" -gt 0 ] && [ "$free" -gt 0 ]; do
    j=$(submit_worker "$XRUN/d1x_tasks.csv" "" "$gen") && echo "worker $j"; need=$((need - 1)); free=$((free - 1))
done
for r in "${RUN[@]}"; do
    [ "$free" -gt 0 ] || break
    [ "$left" -gt "${#RUN[@]}" ] || break
    has=0; for p in "${PEND[@]}"; do [[ "$p" == *"afterany:$r"* ]] && has=1; done
    [ $has -eq 1 ] && continue
    j=$(submit_worker "$XRUN/d1x_tasks.csv" "$r" "$gen") && echo "successor $j (after $r)"; free=$((free - 1))
done
