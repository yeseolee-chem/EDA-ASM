#!/bin/bash
#SBATCH --job-name=wl_pool
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_pool.slurm — Phase F worker: runs CREST / ORCA calc folders of one task list (precise.py) one
# after another until the list is done or less than MIN_LEFT_H of the 48 h wall is left.
#   sbatch -p cpu1,cpu2 --export=ALL,TASKS=$WP/tasks/probe_crest.txt analysis/wetlab/jobs/wl_pool.slurm
# A calc folder is claimed with mkdir .claim (atomic on GPFS); its run.sh gets the time left minus 10 min; markers:
# .done (rc 0), .fail (rc != 0), .fail_wall (killed by the time limit: precise.py reset restarts it);
# .cost = "cores seconds host". Nothing runs while $WP/STOP exists.
set -uo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
TASKS=${TASKS:?TASKS needed}; MIN_LEFT_H=${MIN_LEFT_H:-2}
export NC=${SLURM_CPUS_PER_TASK:-16} WL_ENV=$WL/env/precise_env.sh
T_END=$(( $(date +%s) + 48 * 3600 - 300 ))
echo "[wl_pool] host=$(hostname) job=${SLURM_JOB_ID:-?} cores=$NC tasks=$TASKS start $(date '+%F %T')"
n=0
while read -r d; do
    [ -n "$d" ] || continue
    [ -e "$WP/STOP" ] && { echo "STOP file — stop"; break; }
    left=$(( T_END - $(date +%s) ))
    [ "$left" -gt $(( MIN_LEFT_H * 3600 )) ] || { echo "less than $MIN_LEFT_H h left — stop"; break; }
    [ -e "$d/.done" ] || [ -e "$d/.fail" ] || [ -e "$d/.fail_wall" ] && continue
    mkdir "$d/.claim" 2>/dev/null || continue
    echo "${SLURM_JOB_ID:-?} $(hostname) $(date +%s)" > "$d/.claim/owner"
    t0=$(date +%s)
    timeout --signal=TERM --kill-after=60 $(( left - 600 )) bash "$d/run.sh" < /dev/null > "$d/run.log" 2>&1
    rc=$?
    echo "$NC $(( $(date +%s) - t0 )) $(hostname)" > "$d/.cost"
    if [ $rc -eq 0 ]; then touch "$d/.done"; elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then touch "$d/.fail_wall"; else echo "$rc" > "$d/.fail"; fi
    n=$((n + 1)); echo "$(date '+%F %T') rc=$rc $d"
done < "$TASKS"
echo "[wl_pool] $n calcs, end $(date '+%F %T')"
