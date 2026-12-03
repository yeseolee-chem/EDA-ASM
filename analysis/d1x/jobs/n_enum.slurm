#!/bin/bash
#SBATCH --job-name=d1x_N
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/n_enum.slurm — Phase N in the D1 venv. MODE=explore (gate N-1) | build (interior manifest, N-2..N-4).
# Submit from the worktree root: sbatch -p cpu1,cpu2 --export=ALL,MODE=explore analysis/d1x/jobs/n_enum.slurm
set -euo pipefail
WT=${WT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
MODE=${MODE:-explore}
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
OUT=${OUT:-/gpfs/tmp_cpu2/yeseo1ee/d1x/work/N_${MODE}}
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date) mode $MODE wt $WT HEAD $(git -C "$WT" rev-parse HEAD)"
"$PY" -c "import rdkit, numpy, pandas; print('rdkit', rdkit.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)"
"$PY" "$WT/analysis/d1x/enumerate_interior.py" "$MODE" --workers "${SLURM_CPUS_PER_TASK:-16}" --out "$OUT"
echo "rc $? end $(date)"
