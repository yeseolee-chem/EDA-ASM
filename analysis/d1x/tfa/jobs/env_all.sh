# analysis/d1x/tfa/jobs/env_all.sh - sourced by the D1XALL jobs: every environment in its own subshell, as in ez/jobs/build.slurm
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
export D1XALL_SCRATCH=${D1XALL_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa} PYTHONDONTWRITEBYTECODE=1
SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez; A=$D1XALL_SCRATCH; P=$WT/analysis/d1x/tfa; T0=$(date +%s); NC=${SLURM_CPUS_PER_TASK:-4}
export DEP_JOB_T0=$T0                                    # g2_deploy.py, ez_build.py: no new reaction after 44 h
echo "host $(hostname) job ${SLURM_JOB_ID:-?} cpus $NC start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
try() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; return $rc; }
use_block() { B=$(printf '%s/b%02d' "$A" "$1"); XP=$B/run; R=$B/results; M="--manifest $XP/inputs/d1x_g2_manifest.csv --out $XP"; }
rx() (      # reactot
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && python "$P/$1" "${@:2}"
)
d1() (      # D1 run environment
    source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
    export DEP_SCRATCH=$XP DEP_RESULTS=$R DEP_G2=$XP/g2ref PYTHONUNBUFFERED=1
    cd "$WT" && "${D1_PY:?}" "$@"
)
ft() (      # features and tokens
    cd "$WT/analysis/d1_pair" || exit 2
    export SLURM_SUBMIT_DIR=$PWD SLURM_JOB_NAME=$1 PYENV=venv5 D1PAIR_PHASE=F DEP_SCRATCH=$XP DEP_RESULTS=$R \
           DEP_G2=$XP/g2ref DEP_X182_LF=$XP/X182_d1x_tfa.parquet DEP_FU2_LF=$XP/fu2
    shift; bash "$WT/analysis/d1x/g2/jobs/gx.slurm" "$@"
)
