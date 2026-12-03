#!/bin/bash
#SBATCH --job-name=d1x_K1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/k1.slurm — spec 6 K-1: two D1 ok rows, inputs -> sp -> label through the $XRUN chain (D1 run_task.sh,
# env.sh, run_env.sh unchanged), own scratch $X/work/K1/scratch, then replay_check.py k1-judge.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; XRUN=$X/run; K=$X/work/K1
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
mkdir -p "$K"
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
PYTHONDONTWRITEBYTECODE=1 "$PY" "$WT/analysis/d1x/replay_check.py" k1-prep > "$K/prep.log" 2>&1 || { cat "$K/prep.log"; exit 3; }
JOBS=$(awk '/^JOBS/{$1=""; print}' "$K/prep.log")
echo "K-1 rows:$JOBS"
source "$XRUN/nurion/env.sh" || exit 2
export RUN_DIR=$XRUN D1P_CONFIG=$XRUN/config_run.yaml SCRATCH_DIR=$X/scratch SCRATCH_OVERRIDE=$X/scratch SLURM_CPUS_PER_TASK=8
export RETRIES_LOG=$K/RETRIES.md OMPI_MCA_hwloc_base_binding_policy=none
T=/tmp/d1xk1.$USER.$SLURM_JOB_ID; mkdir -p "$T" || exit 2; export TMPDIR=$T; trap 'rm -rf "$T"' EXIT
for j in $JOBS; do
    bash "$XRUN/run_task.sh" "$j" "$XRUN/d1_manifest.csv" "inputs;sp;label" > "$K/$j.log" 2>&1
    echo "$j run_task rc $?"
done
PYTHONDONTWRITEBYTECODE=1 "$PY" "$WT/analysis/d1x/replay_check.py" k1-judge
echo "rc $? end $(date)"
