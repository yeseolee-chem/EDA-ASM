#!/bin/bash
#SBATCH --job-name=d1x_fx
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/fill_excl.slurm — DECISIONS D-27. Same as `submit.sh fill` (registered, unchanged) except:
#   * every worker gets `--exclude=$EXCL` (default n116: its /tmp had 16 GB < TMP_MIN_GB 20, so worker.pbs exits at once
#     and the slot is lost — 12-10 06:43–06:45 seven workers died that way);
#   * the worker target W_RUN comes from the environment (default 10; 9 leaves one slot for another job of the user).
# Worker env/options are byte-for-byte those of submit.sh submit_worker. Usage (compute node only):
#   sbatch -p cpu1,cpu2 --export=ALL,W_RUN=9 analysis/d1x/jobs/fill_excl.slurm
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; XRUN=$X/run; Q=$X/scratch/queue
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
W_RUN=${W_RUN:-10}; CAP=20; KEEP=1; EXCL=${EXCL:-n116}
echo "host $(hostname) start $(date) W_RUN=$W_RUN EXCL=$EXCL"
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
                 --no-requeue --exclude="$EXCL" --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    local rc=$?
    echo -e "$(date -Is)\t${3:-x}\t$1\t${2:-}\t$rc\t$out\texclude=$EXCL" >> "$LOG"
    [ $rc -eq 0 ] && echo "${out%%;*}"
}

unfinished() {
    awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
        [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l
}

[ -f "$Q/STOP" ] && { echo "STOP 있음 — 제출하지 않음: $(head -1 "$Q/STOP")"; exit 0; }
left=$(unfinished)
[ "$left" -gt 0 ] || { echo "남은 작업 없음"; exit 0; }
mapfile -t RUN < <(squeue -h -u "$USER" -n d1xw -t R -o %A)
mapfile -t PEND < <(squeue -h -u "$USER" -n d1xw -t PD -o "%A %E")
n_all=$(squeue -h -u "$USER" | wc -l)
free=$(( CAP - KEEP - n_all ))
imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
echo "남은 작업 $left · 실행 ${#RUN[@]} · 대기 ${#PEND[@]} (의존 없음 $imm) · 전체 $n_all · 여유 $free · 목표 $W_RUN"
gen=x$(date +%m%d%H%M)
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
echo "rc 0 end $(date)"
