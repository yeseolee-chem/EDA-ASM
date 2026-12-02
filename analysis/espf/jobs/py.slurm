#!/bin/bash
#SBATCH --job-name=espf
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/espf/logs/%x_%j.out
# py.slurm — run one ESPF python command on a compute node:  sbatch [--export=ALL,PYENV=...] jobs/py.slurm <script.py> <args...>
# Copy of analysis/espb/jobs/py.slurm with the ESPF log folder. Submit from analysis/espf/.
# Several commands: separate them with ' ::: ' (each runs only if the previous one exited 0).
# Array use: an argument "@I" is replaced by $SLURM_ARRAY_TASK_ID.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
cmd=()
for a in "$@"; do
  if [ "$a" = ":::" ]; then
    echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc"; [ $rc -eq 0 ] || exit $rc; cmd=()
  else
    cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}")
  fi
done
echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; exit $rc
