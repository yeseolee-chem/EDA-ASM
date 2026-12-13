#!/bin/bash
#SBATCH --job-name=d1x_wait
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/resume_after.slurm — DECISIONS D-28. Runs on a compute node (never the login node): waits until no
# job of the user whose name contains $PAT (default "abl", case-insensitive) is pending or running, then lifts the
# abl pause ($Q/STOP written 12-10 07:53; only a STOP that mentions "abl" is moved aside) and fills D1X to W_RUN
# workers with fill_excl.slurm (D-27: --exclude=n116). Usage: sbatch -p cpu1,cpu2 analysis/d1x/jobs/resume_after.slurm
set -uo pipefail
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; Q=$X/scratch/queue
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PAT=${PAT:-abl}; POLL=${POLL:-120}; W_RUN=${W_RUN:-10}
echo "host $(hostname) start $(date) PAT=$PAT POLL=$POLL W_RUN=$W_RUN"
squeue -u "$USER" -o "%.10i %.24j %.9T %.10M %R" 2>&1
while :; do
    n=$(squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -ci -- "$PAT")
    [ "${n:-0}" -eq 0 ] && break
    echo "$(date '+%F %T') jobs matching '$PAT' still queued/running: $n"
    sleep "$POLL"
done
echo "$(date '+%F %T') no '$PAT' job left"
squeue -u "$USER" -o "%.10i %.24j %.9T %.10M %R" 2>&1
if [ -f "$Q/STOP" ]; then
    if grep -qi abl "$Q/STOP"; then
        mv -f "$Q/STOP" "$X/work/M/STOP.abl.removed_$(date +%m%d%H%M)" && echo "abl-pause STOP moved aside"
    else
        echo "STOP is not the abl pause — left in place, no fill: $(head -1 "$Q/STOP")"; exit 0
    fi
fi
W_RUN=$W_RUN bash "$WT/analysis/d1x/jobs/fill_excl.slurm"
echo "end $(date)"
