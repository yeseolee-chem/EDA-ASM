#!/bin/bash
#SBATCH --job-name=d1xs_Gm
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# D1XS Phase G, run decision G-a: analysis/d1x/g2/m_x.py run on the add root. = analysis/d1x/g2/jobs/g2x.slurm (D1 run
# env) with DEP_SCRATCH=$XG/add1 and DEP_RESULTS=analysis/d1x/surrogate/results/g_add; everything else identical.
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
XG=/gpfs/tmp_cpu2/yeseo1ee/d1x/g2
source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
PY="${D1_PY:?}"
export DEP_SCRATCH=$XG/add1 DEP_RESULTS=$WT/analysis/d1x/surrogate/results/g_add DEP_G2=$XG/g2ref \
       PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DEP_JOB_T0=$(date +%s)
mkdir -p "$DEP_RESULTS"
cd "$WT" || exit 2
echo "[d1xs_Gm] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) DEP_SCRATCH=$DEP_SCRATCH" \
     "DEP_RESULTS=$DEP_RESULTS DEP_G2=$DEP_G2 $($PY -V 2>&1) $(date '+%F %T')"
"$PY" "$WT/analysis/d1x/g2/m_x.py" run; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
