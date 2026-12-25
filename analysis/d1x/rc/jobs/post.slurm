#!/bin/bash
#SBATCH --job-name=d1rc_post
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/post.slurm - docs/specs/D1XRC.md 6: labels, registered verdict, then the report-only part. Stops at the first error.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; A=$WT/analysis/d1x; S=$X/work/SOLV
D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
ORCA_DIR=/home1/yeseo1ee/orca_6_1_1_avx2
export D1X_BASE=$X D1X_RESULTS=$A/rc/results PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
step "$D1PY" "$A/rc/rc_run.py" check
left=$("$D1PY" "$A/rc/rc_run.py" left) || { echo "STOP: rc_run.py left"; exit 3; }
LEFT=(); [ -n "$left" ] && mapfile -t LEFT <<< "$left"
if [ "${#LEFT[@]}" -gt 0 ]; then                       # a worker ended without a mark: one more round (submit.slurm stops after 3)
    echo "rows without a mark: ${LEFT[*]}"
    j=$(sbatch --parsable -p cpu1,cpu2 --dependency=afterany:"$SLURM_JOB_ID" "$A/rc/jobs/submit.slurm" 2>&1) || { echo "STOP: $j"; exit 3; }
    echo "NOT FINISHED, submit again: $j"; exit 0
fi
step "$D1PY" "$A/collect.py" agg
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
step python "$A/refs_cr.py" run
step python "$A/collect.py" final
step python "$A/rc/rc_judge.py" run
echo "VERDICT OK $(date)"

# report only: the same TS in the solvent of the experiment, serial ORCA (as in analysis/d1_hf), 6 at once
step python "$A/rc/rc_run.py" solvent
export LD_LIBRARY_PATH=$ORCA_DIR:${LD_LIBRARY_PATH:-} OMP_STACKSIZE=4G
ulimit -s unlimited 2>/dev/null || true
for f in "$S"/*.inp; do
    b=${f%.inp}
    grep -q "ORCA TERMINATED NORMALLY" "$b.out" 2>/dev/null && continue
    ( cd "$S" && "$ORCA_DIR/orca" "$f" > "$b.out" 2> "$b.err" ) &
done
wait
grep -L "ORCA TERMINATED NORMALLY" "$S"/*.out | sed 's/^/not finished: /'
rm -f "$S"/*.tmp "$S"/*.densities* "$S"/*.gbw
step python "$A/rc/rc_judge.py" extra
echo "POST OK $(date)"
