#!/bin/bash
#SBATCH --job-name=d1xt
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/transfer.slurm — D1XT (docs/specs/D1XT.md): runs analysis/d1x/surrogate/transfer_x.py in
# the pairgnn env (the same environment block as jobs/kfold.slurm). select and the evaluation run in reactot via
# analysis/d1x/jobs/py.slurm instead (they import scipy through evaluate_d1x.py).
#   prep    (CPU): sbatch -p cpu1,cpu2 -J d1xt_prep analysis/d1x/surrogate/jobs/transfer.slurm prep
#   gate    (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xt_gate analysis/d1x/surrogate/jobs/transfer.slurm train --arm gate
#   Fsel, Fcv, F, TL (GPU): sbatch -p <gpu partition> --gres=gpu:1 --array=0-<n-1>%<k> -J d1xt_<arm> \
#                  analysis/d1x/surrogate/jobs/transfer.slurm train --arm <Fsel|Fcv|F|TL> --ntasks <n>  (task = SLURM_ARRAY_TASK_ID)
#   predict (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xt_pred analysis/d1x/surrogate/jobs/transfer.slurm predict
#   runs    (CPU): sbatch -p cpu1,cpu2 -J d1xt_runs analysis/d1x/surrogate/jobs/transfer.slurm runs
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
export D1XK_SCRATCH=${D1XK_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold}
export D1XT_SCRATCH=${D1XT_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xt] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
echo "=== transfer_x.py $*"
"$PY" "$WT/analysis/d1x/surrogate/transfer_x.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
