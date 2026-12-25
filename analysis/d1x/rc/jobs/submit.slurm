#!/bin/bash
#SBATCH --job-name=d1rc_sub
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/submit.slurm - docs/specs/D1XRC.md 5: registration check, one worker for each unfinished row, then post.slurm.
# Worker options are those of D1XV2 (v2/jobs/cycle.slurm). post.slurm submits this file again when a row has no mark, 3 rounds at most.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; XRUN=$X/run; Q=$X/scratch/queue; M=$X/work/M
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python; RC=$WT/analysis/d1x/rc
export D1X_BASE=$X D1X_RESULTS=$RC/results PYTHONDONTWRITEBYTECODE=1
MAX_ROUND=3; EXCL=n116
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
mkdir -p "$M" "$Q/pbslog"
if [ -n "$(squeue -h -u "$USER" -n d1rcw,d1rc_post -o %A)" ]; then echo "STOP: D1XRC jobs are already in the queue"; exit 3; fi
"$PY" "$RC/rc_run.py" install || exit 3
left=$("$PY" "$RC/rc_run.py" left) || { echo "STOP: rc_run.py left"; exit 3; }
LEFT=(); [ -n "$left" ] && mapfile -t LEFT <<< "$left"
echo "left ${#LEFT[@]}: ${LEFT[*]:-}"
round=$(( $(cat "$M/round" 2>/dev/null || echo 0) + 1 ))
if [ "${#LEFT[@]}" -gt 0 ] && [ "$round" -gt "$MAX_ROUND" ]; then echo "STOP: rows left after $MAX_ROUND rounds: ${LEFT[*]}"; exit 3; fi
gen=rc$round; ids=()
for _ in "${LEFT[@]}"; do
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="$gen" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$XRUN/d1x_tasks.csv" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J d1rcw -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    rc=$?
    echo -e "$(date -Is)\t$gen\t$rc\t$out" >> "$M/submissions.tsv"
    echo "worker rc $rc $out"
    if [ $rc -eq 0 ]; then ids+=("${out%%;*}"); else break; fi
done
if [ "${#LEFT[@]}" -gt 0 ]; then
    [ "${#ids[@]}" -gt 0 ] || { echo "STOP: no worker was submitted"; exit 3; }
    echo "$round" > "$M/round"
fi
dep=(); [ "${#ids[@]}" -gt 0 ] && dep=(--dependency="afterany$(printf ':%s' "${ids[@]}")")
p=$(sbatch --parsable -p cpu1,cpu2 "${dep[@]}" "$RC/jobs/post.slurm" 2>&1) || { echo "STOP: post.slurm not submitted: $p"; exit 3; }
echo "SUBMIT OK round $round, workers ${#ids[@]}, post $p $(date)"
