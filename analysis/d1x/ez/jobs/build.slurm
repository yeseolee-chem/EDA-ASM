#!/bin/bash
#SBATCH --job-name=d1ez_build
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=180G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/ez/jobs/build.slurm - docs/specs/D1XEZ.md 5: one job from the registration to the training folders.
# registration check -> autodE structures of the 105 new rows (route of D1XG2 X-1) -> form of every xTB structure -> rebuild
# of the rows in the other form -> label-free records -> features -> tokens -> data folders -> submits train.slurm.
# Submit again after a wall or an infrastructure error: finished reactions and stages are kept. Stops at the first STOP.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez
SE=$D1XEZ_SCRATCH; XP=$SE/run; P=$WT/analysis/d1x/ez; R=$P/results; T0=$(date +%s); NC=${SLURM_CPUS_PER_TASK:-4}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$XP"
echo "host $(hostname) job ${SLURM_JOB_ID:-?} cpus $NC start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }

# every environment in its own subshell, with the settings of the job files that made the training tokens and the networks
rx() (      # reactot (analysis/d1x/jobs/py.slurm)
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && python "$P/ez_run.py" "$@"
)
d1() (      # D1 run environment (analysis/d1x/g2/jobs/g2x.slurm)
    source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
    export DEP_SCRATCH=$XP DEP_RESULTS=$R DEP_G2=$XP/g2ref PYTHONUNBUFFERED=1 DEP_JOB_T0=$T0
    cd "$WT" && "${D1_PY:?}" "$@"
)
ft() (      # features and tokens (analysis/d1x/g2/jobs/gx.slurm, which expects analysis/d1_pair as the submit folder)
    cd "$WT/analysis/d1_pair" || exit 2
    export SLURM_SUBMIT_DIR=$PWD SLURM_JOB_NAME=$1 PYENV=venv5 D1PAIR_PHASE=F DEP_SCRATCH=$XP DEP_RESULTS=$R \
           DEP_G2=$XP/g2ref DEP_X182_LF=$XP/X182_d1x_ez.parquet DEP_FU2_LF=$XP/fu2
    shift; bash "$WT/analysis/d1x/g2/jobs/gx.slurm" "$@"
)
pg() (      # pairgnn environment (analysis/d1x/surrogate/jobs/transfer.slurm), CPU
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
           PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
    cd "$WT" && /gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python "$P/ez_model.py" "$@"
)
pool() {    # exit 2 = some reactions ended without a result; one more pass takes only those
    local rc
    for try in 1 2; do
        echo "== $1, pass $try $(date '+%F %T')"
        d1 "${@:2}"; rc=$?; echo "== rc $rc"; [ $rc -eq 2 ] || break
    done
    [ $rc -eq 0 ] || [ $rc -eq 2 ] || { echo "STOP: rc $rc: $1"; exit $rc; }
}

step rx check
step rx selftest
step rx prep
M="--manifest $XP/inputs/d1x_g2_manifest.csv --out $XP"
pool "autodE, new rows" "$WT/analysis/deploy/g2_deploy.py" pool "$XP/inputs/ids_v2.csv" $((NC / 4)) 4 $M
step rx scan
pool "rebuild in the label's form" "$P/ez_build.py" pool $((NC / 4)) 4 --todo "$SE/todo.csv" --donors "$SE/donors.csv" $M
step rx status
step d1 "$WT/analysis/d1x/g2/m_x.py" run
step ft d1ez_F ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge
echo "== tokens $(date '+%F %T')"
ft d1ez_T ../deploy/tokens_lf.py atoms 0 1 ::: ../deploy/tokens_lf.py gate ::: ../deploy/tokens_lf.py tokens
echo "== rc $? (judged by the next step)"
step rx gate
step pg folders
echo "BUILD OK $(date)"
n=$(squeue -h -u "$USER" -r | wc -l)        # with this job, which ends now; the D1XV2 cycle needs its submit slot (MaxSubmit 20)
if [ "$n" -le 19 ]; then
    cd "$WT" && echo "training job: $(sbatch --parsable -p gpu3,gpu4,gpu5 --gres=gpu:1 "$P/jobs/train.slurm" first)"
else
    echo "training job NOT submitted: $n jobs in the queue"
fi
