# analysis/espf/jobs/env.sh — sourced by every ESPF sbatch script (compute nodes only). Copy of analysis/espb/jobs/env.sh with the
# ESPF scratch variable (spec 2-2). Submit from analysis/espf/ (CODE = $SLURM_SUBMIT_DIR). PYENV selects the interpreter:
#   reactot  conda env reactot (G, F, W)
#   espley   env_espley (TF 2.16.1 / keras 3.3.3 / keras_tuner 1.4.7 / sklearn 1.3.1; P, R, A, C)
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
export ESPF_SCRATCH=${ESPF_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/espf}
export ESPB_SCRATCH=${ESPB_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/espb}           # read only (eb_common paths)
export CODE=${ESPF_CODE:-$SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
case "${PYENV:-reactot}" in
  reactot) export PY=$(command -v python) ;;
  espley)  export PY=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python PYTHONNOUSERSITE=1 \
             TF_NUM_INTRAOP_THREADS=${D1PAIR_TF_THREADS:-2} TF_NUM_INTEROP_THREADS=1 TMPDIR=${SLURM_TMPDIR:-/tmp} TF_CPP_MIN_LOG_LEVEL=2 ;;
  *) echo "unknown PYENV $PYENV"; exit 2 ;;
esac
cd "$CODE" || exit 2
echo "[espf env] host=$(hostname) code=$CODE git=$(git -C "$CODE" rev-parse --short HEAD) py=$PY $($PY --version 2>&1) cpus=${SLURM_CPUS_PER_TASK:-?} $(date '+%F %T')"
