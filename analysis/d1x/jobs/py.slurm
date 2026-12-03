#!/bin/bash
#SBATCH --job-name=d1x_py
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/py.slurm — run one analysis/d1x script on a compute node.
#   sbatch -p cpu1,cpu2 [-J name] --export=ALL,ENVN=d1|reactot,SCRIPT=refs_cr.py,ARGS="selftest" analysis/d1x/jobs/py.slurm
#   ENVN=d1: the D1 run venv (python 3.9.5, rdkit 2024.03.2, autodE) · ENVN=reactot: conda reactot (rdkit 2026.03.2, pyarrow)
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
ENVN=${ENVN:-reactot}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
if [ "$ENVN" = d1 ]; then
    PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
else
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; PY=python
fi
echo "host $(hostname) start $(date) env $ENVN script $SCRIPT args ${ARGS:-} HEAD $(git -C "$WT" rev-parse HEAD)"
# shellcheck disable=SC2086
"$PY" "$WT/analysis/d1x/$SCRIPT" ${ARGS:-}
rc=$?
echo "rc $rc end $(date)"
exit $rc
