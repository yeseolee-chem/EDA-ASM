#!/bin/bash
#SBATCH --job-name=abl3_compile
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/abl3_prep/%x_%j.out
# analysis/abl3/jobs/compile_check.slurm — syntax + import check of every analysis/abl3 module in the interpreter that will run
# it (reactot 3.10: s0_start, prereg, figures, report; env_espley: prep; env_d1fu2 3.11: the rest). Nothing is written to $AB.
# Submit from the repository root: sbatch -p cpu1,cpu2 --time=48:00:00 analysis/abl3/jobs/compile_check.slurm
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}/analysis/abl3" || exit 2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export D1PAIR_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1_pair D1LADDER_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1_ladder DEP_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/ch3/lf
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
RCT=$(command -v python)
FU2=/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2/bin/python
ESP=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python
rc=0
check() { local py=$1; shift; echo "=== $py: $*"; "$py" -m py_compile "$@" || rc=1
          for m in "$@"; do "$py" -c "import importlib, sys; sys.path.insert(0, '.'); importlib.import_module('${m%.py}'); print('import ok', '$m')" || rc=1; done; }
check "$RCT" s0_start.py prereg.py figures.py report.py ab_common.py
check "$ESP" prep.py ab_common.py
check "$FU2" ab_common.py ab_models.py ab_training.py train_unit.py consistency.py collect.py compare.py fake_units.py
for f in jobs/*.slurm jobs/*.sh; do bash -n "$f" && echo "bash -n ok $f" || rc=1; done
echo "=== exit $rc $(date '+%F %T')"
exit $rc
