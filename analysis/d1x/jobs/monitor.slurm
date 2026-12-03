#!/bin/bash
#SBATCH --job-name=d1x_mon
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/monitor.slurm — one-shot M/T check on a compute node: monitor.py (counts, 7-3 STOP rules), then
# jobs/submit.sh fill (keeps 10 workers + successors; does nothing when $Q/STOP exists or no task is left), then a squeue
# snapshot. Output: $X/status/monitor.json and this log. Submitted from the session's hourly check (login: sbatch only).
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date)"
"$PY" "$WT/analysis/d1x/monitor.py" > /gpfs/tmp_cpu2/yeseo1ee/d1x/status/monitor.out 2>&1; echo "monitor rc $?"
[ "${FILL:-1}" = 1 ] && bash "$WT/analysis/d1x/jobs/submit.sh" fill
echo "## squeue"; squeue -u "$USER" -o "%.10i %.10j %.8T %.10M %.6C %.30E %.20R"
echo "## workers alive: $(ls /gpfs/tmp_cpu2/yeseo1ee/d1x/scratch/queue/workers/*.alive 2>/dev/null | wc -l) · claims: $(ls /gpfs/tmp_cpu2/yeseo1ee/d1x/scratch/queue/claims 2>/dev/null | grep -c '^TX')"
echo "## done $(ls /gpfs/tmp_cpu2/yeseo1ee/d1x/scratch/queue/done 2>/dev/null | wc -l) · failed $(ls /gpfs/tmp_cpu2/yeseo1ee/d1x/scratch/queue/failed 2>/dev/null | wc -l)"
echo "## du d1x $(du -s -BG /gpfs/tmp_cpu2/yeseo1ee/d1x 2>/dev/null | cut -f1)"
echo "end $(date)"
