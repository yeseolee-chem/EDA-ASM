#!/bin/bash
#SBATCH --job-name=espf_compile
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/espf_prep/%x_%j.out
# analysis/espf/jobs/compile_check.slurm — syntax + import check of every analysis/espf module in the interpreter that will run it
# (reactot 3.10: s0_start, prereg, figures, report; env_espley: prep, ref_tfam, ef_train, collect, fake_units; env_d1fu2: compare).
# Nothing is written to $EF. Submit from the repository root (the log folder must exist: jobs/submit_prep.sh makes it):
#   sbatch -p cpu1,cpu2 --time=48:00:00 analysis/espf/jobs/compile_check.slurm
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}/analysis/espf" || exit 2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
export ESPB_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/espb ESPF_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/espf
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
RCT=$(command -v python)
FU2=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/bin/python
ESP=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python
rc=0
check() { local py=$1; shift; echo "=== $py: $*"; "$py" -m py_compile "$@" || rc=1
          for m in "$@"; do "$py" -c "import importlib, sys; sys.path.insert(0, '.'); importlib.import_module('${m%.py}'); print('import ok', '$m')" || rc=1; done; }
check "$RCT" ef_common.py s0_start.py prereg.py figures.py report.py
check "$ESP" ef_common.py prep.py ref_tfam.py ef_train.py collect.py fake_units.py
check "$FU2" ef_common.py compare.py
for f in jobs/*.slurm jobs/*.sh; do bash -n "$f" && echo "bash -n ok $f" || rc=1; done
echo "=== exit $rc $(date '+%F %T')"
exit $rc
