#!/bin/bash
#SBATCH --job-name=pg_check
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=pairgnn/logs/%x_%j.out
# pairgnn/jobs/check.slurm — code check on a CPU node (submit from the repository root):
#   compile every file, rebuild the tables of data/ in memory and compare them with the committed ones, unit tests,
#   a tiny training run, the scores of that run.
#   sbatch -p cpu1,cpu2 pairgnn/jobs/check.slurm [--compare-pools /gpfs/tmp_cpu2/yeseo1ee/abl3/P]
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
ENV=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PAIRGNN_SCRATCH=${PAIRGNN_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/pairgnn}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
mkdir -p "$PAIRGNN_SCRATCH/cv" "$PAIRGNN_SCRATCH/final" "$PAIRGNN_SCRATCH/smoke"
echo "[pg_check] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) $($PY --version 2>&1) $(date '+%F %T')"
status=0
step() { echo; echo "=== $*  $(date '+%F %T')"; "$@"; rc=$?; echo "=== exit $rc"; [ $status -eq 0 ] && status=$rc; return $rc; }
step "$PY" -m py_compile pairgnn/pairgnn/*.py pairgnn/scripts/*.py pairgnn/tests/*.py
step "$PY" pairgnn/scripts/build_tables.py --check "$@"
step "$PY" pairgnn/tests/test_pairgnn.py
rm -rf "$PAIRGNN_SCRATCH/smoke"                            # the smoke run always starts from scratch
step "$PY" pairgnn/scripts/train_cv.py --smoke
step "$PY" pairgnn/scripts/evaluate.py --cv "$PAIRGNN_SCRATCH/smoke"
echo
echo "=== queue and GPU partitions  $(date '+%F %T')"
echo "jobs of $USER in the queue: $(squeue -u "$USER" -h | wc -l)"
sinfo -p gpu1,gpu2,gpu3,gpu4,gpu5,gpu6 -o "%.9P %.6t %.12G %C" 2>/dev/null
echo
echo "RESULT: $([ $status -eq 0 ] && echo PASS || echo FAIL) (exit $status)  $(date '+%F %T')"
exit $status
