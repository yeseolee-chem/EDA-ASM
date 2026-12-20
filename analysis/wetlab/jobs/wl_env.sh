# analysis/wetlab/jobs/wl_env.sh — WETLAB_SELECT paths, sourced by every job script (no side effects besides exports).
export WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}
export WL=${WL_BASE:-/gpfs/tmp_cpu2/yeseo1ee/wetlab}
export WL_BASE=$WL WG=$WL/g2 WD=$WL/dft WM=$WL/model WP=$WL/precise
export WL_PGS=${WL_PGS:-$WL/pairgnn-share}
export D1X_BASE=$WD D1X_RESULTS=$WD/d1x_results           # analysis/d1x tools: run tree, queue, work, results in $WD
export D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
export D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PGENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WL/logs"
