#!/bin/bash
#SBATCH --job-name=abl3_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/abl3_prep/%x_%j.out
# analysis/abl3/jobs/prep_chain.slurm — ABL3 1, 2, 5, 6, 7-2 + DECISIONS DEC-2: the whole pre-training chain in ONE job (the
# IMP3 queue leaves too few of the 20 submit slots for an 8-job dependency chain). Submit from the repository root with
# jobs/submit_prep.sh (mkdir of the log folder first; the job's --output must lie outside $AB because S0 1-8 needs $AB empty).
# Steps (each stops the chain on failure; the optional argument names the first step to run):
#   s0 -> mkdir $AB -> prep (env_espley) -> selftest C-1..C-8 (env_d1fu2, CPU) -> smoke of CTRL + 12 arms (env_d1fu2, CPU)
#   -> prereg write (reactot) -> fake-unit dry run of consistency / collect / compare (env_d1fu2) -> figures / report (reactot)
# Nothing after prereg is a registered result (the dry run writes to $AB/smoke only).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
AB=${ABL3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/abl3}
SM=$AB/smoke
export ABL3_SCRATCH=$AB GNN3_SCRATCH=$AB
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export D1PAIR_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1_pair D1LADDER_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1_ladder
export DEP_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/ch3/lf DEP_RESULTS=$PWD/analysis/ch3/results/lf_inputs
FU2=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/bin/python
ESP=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
RCT=$(command -v python)
[ -f /gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/.d1fu2_env_ok ] || { echo "STOP: env_d1fu2 not built"; exit 2; }
echo "[abl3_prep] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) start=${1:-s0} $(date '+%F %T')"
START=${1:-s0}; on=0
case "$START" in s0|mkdir|prep|selftest|smoke|prereg|fake|fakerep) ;; *) echo "unknown first step '$START' (s0|mkdir|prep|selftest|smoke|prereg|fake|fakerep)"; exit 2 ;; esac
step() { local name=$1; shift; [ "$name" = "$START" ] && on=1; [ $on -eq 1 ] || return 0
         echo "=== [$name] $* $(date '+%F %T')"; "$@"; local rc=$?; echo "=== [$name] exit $rc $(date '+%F %T')"; [ $rc -eq 0 ] || exit $rc; }
step s0       bash analysis/abl3/jobs/s0.slurm
step mkdir    mkdir -p "$AB/logs" "$AB/P" "$AB/units" "$AB/X" "$AB/C" "$SM"
step prep     $ESP analysis/abl3/prep.py
step selftest $FU2 analysis/abl3/train_unit.py --selftest
for arm in CTRL B0 B0S G A0G A NOFLIP PLAIN PLAINFLIP DIFF REF Y4 Y3; do
  step smoke  $FU2 analysis/abl3/train_unit.py --arm "$arm" --fold 4 --smoke
done
step prereg   $RCT analysis/abl3/prereg.py write
export ABL3_UNITS=$SM/fake_units ABL3_RESULTS=$SM/results ABL3_X=$SM/X ABL3_C=$SM/C
step fake     $FU2 analysis/abl3/fake_units.py
step fake     $FU2 analysis/abl3/consistency.py
step fake     $FU2 analysis/abl3/collect.py
step fake     $FU2 analysis/abl3/compare.py
step fakerep  $RCT analysis/abl3/figures.py
step fakerep  $RCT analysis/abl3/report.py
echo "=== prep chain done $(date '+%F %T')"
