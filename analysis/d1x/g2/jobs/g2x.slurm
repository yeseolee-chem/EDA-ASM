#!/bin/bash
#SBATCH --job-name=d1xg2
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/g2/jobs/g2x.slurm — D1XG2 G2 search (docs/specs/D1XG2.md 5-7, route X-1): analysis/deploy/jobs/cpu_d1.slurm
# (the D1 run env: d1_run/nurion/env.sh -> venv python 3.9.5 + autodE 1.4.5 + rdkit, xtb 6.7.1, ORCA 6.1.1, OpenMPI
# 4.1.8f) with the D1XG2 roots exported. g2_deploy.py sets D1G2_SCRATCH = --out itself before importing g2_common.
#   sbatch -p cpu1,cpu2 --cpus-per-task=48 --mem=180G -J d1xg2_G analysis/d1x/g2/jobs/g2x.slurm \
#          <abs path>/analysis/deploy/g2_deploy.py pool <ids.csv> 12 4 --manifest <manifest> --out $XG [--slice i n]
# Rerun the same command after a 48 h wall: reactions with a .done / .fail_* final folder are skipped.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
XG=/gpfs/tmp_cpu2/yeseo1ee/d1x/g2
source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
PY="${D1_PY:?}"
export DEP_SCRATCH=$XG DEP_RESULTS=$WT/analysis/d1x/g2/results DEP_G2=$XG/g2ref \
       PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DEP_JOB_T0=$(date +%s)
cd "$WT" || exit 2
echo "[d1xg2] host=$(hostname) job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD)" \
     "DEP_SCRATCH=$DEP_SCRATCH DEP_G2=$DEP_G2 mpirun=$(command -v mpirun) $($PY -V 2>&1) $(date '+%F %T')"
echo "=== $*"
"$PY" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
