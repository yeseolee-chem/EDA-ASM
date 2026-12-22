#!/bin/bash
#SBATCH --job-name=d1v2_post
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2/logs/%x_%j.out
# analysis/d1x/v2/jobs/post.slurm - docs/specs/D1XV2.md 8: labels, 3 channels and the registered test. Stops at the first error.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2; A=$WT/analysis/d1x
D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$A/v2/results PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
step "$D1PY" "$A/v2/v2_run.py" check
step "$D1PY" "$A/collect.py" agg
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
step python "$A/refs_cr.py" run
step python "$A/collect.py" final
step python "$A/v2/v2_judge.py" run
echo "POST OK $(date)"
