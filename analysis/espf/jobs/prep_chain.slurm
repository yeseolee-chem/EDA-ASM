#!/bin/bash
#SBATCH --job-name=espf_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/espf_prep/%x_%j.out
# analysis/espf/jobs/prep_chain.slurm — ESPF 1, 2, P, G + DECISIONS: the whole pre-training chain in ONE job (abl3 DEC-2 pattern).
# Submit from the repository root with jobs/submit_prep.sh (the job's --output lies outside $EF because S0 1-9 needs $EF empty).
# Steps (each stops the chain on failure; the optional argument names the first step to run):
#   s0 -> mkdir $EF -> prep (env_espley) -> smoke A (ef_train, 8 units, 2 cells / 2 epochs, $EF/smoke) -> smoke R (ref_tfam barrier f0)
#   -> prereg write (reactot) -> fake-unit dry run of collect (env_espley) / compare (env_d1fu2) / figures + report (reactot) into $EF/smoke
# Nothing after prereg is a registered result (the dry run writes to $EF/smoke only).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
EF=${ESPF_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/espf}
SM=$EF/smoke
export ESPF_SCRATCH=$EF ESPB_SCRATCH=${ESPB_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/espb}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 TMPDIR=${SLURM_TMPDIR:-/tmp}
FU2=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/bin/python
ESP=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
RCT=$(command -v python)
[ -f /gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/.d1fu2_env_ok ] || { echo "STOP: env_d1fu2 not built"; exit 2; }
echo "[espf_prep] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) start=${1:-s0} $(date '+%F %T')"
START=${1:-s0}; on=0
case "$START" in s0|mkdir|prep|smokea|smoker|prereg|fake|fakerep) ;; *) echo "unknown first step '$START' (s0|mkdir|prep|smokea|smoker|prereg|fake|fakerep)"; exit 2 ;; esac
step() { local name=$1; shift; [ "$name" = "$START" ] && on=1; [ $on -eq 1 ] || return 0
         echo "=== [$name] $* $(date '+%F %T')"; "$@"; local rc=$?; echo "=== [$name] exit $rc $(date '+%F %T')"; [ $rc -eq 0 ] || exit $rc; }
step s0       bash analysis/espf/jobs/s0.slurm
step mkdir    mkdir -p "$EF/logs" "$EF/P" "$EF/R" "$EF/units" "$EF/nn" "$EF/C" "$EF/tmp" "$SM"
step prep     $ESP analysis/espf/prep.py
step smokea   env ESPF_SMOKE=1 ESPF_GROUP=main+s1+s2 ESPF_NJOBS=8 ESPF_WORKERS=1 $ESP analysis/espf/ef_train.py run 0 1
step smoker   env ESPF_SMOKE=1 ESPF_WORKERS=3 $ESP analysis/espf/ref_tfam.py run 0 1
step prereg   $RCT analysis/espf/prereg.py write
export ESPF_UNITS=$SM/fake_units ESPF_RESULTS=$SM/results ESPF_R=$SM/R_fake ESPF_C=$SM/C
step fake     $ESP analysis/espf/fake_units.py
step fake     $ESP analysis/espf/collect.py
step fake     $FU2 analysis/espf/compare.py
step fakerep  $RCT analysis/espf/figures.py
step fakerep  $RCT analysis/espf/report.py
echo "=== prep chain done $(date '+%F %T')"
