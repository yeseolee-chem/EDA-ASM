# analysis/abl3/jobs/env.sh — sourced by jobs/py.slurm (compute nodes only). Copy of analysis/imp3/jobs/env.sh with the ABL3
# scratch variable (spec 2-1). Submit from analysis/abl3/ (CODE = $SLURM_SUBMIT_DIR). PYENV selects the interpreter:
#   reactot  conda env reactot (S0, prereg, figures, report)
#   espley   env_espley (sklearn 1.3.1 / pyarrow; Phase P)
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
export ABL3_SCRATCH=${ABL3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/abl3}           # ABL3 copy: scratch variable (spec 2-1)
export CODE=${D1PAIR_CODE:-$SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
case "${PYENV:-reactot}" in
  reactot) export PY=$(command -v python) ;;
  venv5)   export PY=/gpfs/tmp_cpu2/yeseo1ee/espley_rev5/venv/bin/python ;;
  espley)  export PY=/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley/bin/python PYTHONNOUSERSITE=1 \
             TF_NUM_INTRAOP_THREADS=${D1PAIR_TF_THREADS:-2} TF_NUM_INTEROP_THREADS=1 TMPDIR=${SLURM_TMPDIR:-/tmp} ;;  # = r6_run.sh
  *) echo "unknown PYENV $PYENV"; exit 2 ;;
esac
cd "$CODE" || exit 2
echo "[abl3 env] host=$(hostname) code=$CODE git=$(git -C "$CODE" rev-parse --short HEAD) py=$PY $($PY --version 2>&1) cpus=${SLURM_CPUS_PER_TASK:-?} $(date '+%F %T')"
