#!/bin/bash
#SBATCH --job-name=d1x_st
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/status.slurm — one-shot status snapshot (login node runs only sbatch + git). Writes $X/status/status.txt.
# Optional: TAIL="file1 file2" (logs to tail), EXTRA="shell snippet" (extra read-only checks).
set -uo pipefail
X=/gpfs/tmp_cpu2/yeseo1ee/d1x
O=$X/status
mkdir -p "$O"
T=$(mktemp "$O/.status.XXXX")
{
  echo "## $(date) $(hostname)"
  echo "## squeue"; squeue -u "$USER" -o "%.10i %.12j %.9P %.8T %.10M %.6C %.20R" 2>&1
  echo "## tasks counted: $(squeue -u "$USER" -h | wc -l)"
  echo "## sinfo"; sinfo -p cpu1,cpu2 -o "%.9P %.6t %C" 2>&1
  echo "## recent d1x jobs (sacct, today)"; sacct -X -u "$USER" -S "$(date +%F)" -o JobID,JobName%14,State,Elapsed,ExitCode 2>&1 | tail -30
  for f in ${TAIL:-}; do echo "## tail $f"; tail -40 "$f" 2>&1; done
  if [ -n "${EXTRA:-}" ]; then echo "## extra"; bash -c "$EXTRA" 2>&1; fi
  echo "## done $(date)"
} > "$T"
mv -f "$T" "$O/status.txt"
