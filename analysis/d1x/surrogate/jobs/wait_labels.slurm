#!/bin/bash
#SBATCH --job-name=d1xs_wait
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# D1XS start trigger (user 12-17 "라벨링 작업 모두 끝나면 자동 진행"): on a compute node, every 10 min count the first
# submission rows (d1x_tasks.csv) without a done / failed queue marker and the running D1X workers; when both are 0,
# write $SS/LABELS_DONE (time + counts). Reads queue markers only (no label value). Resubmit after a 48 h wall.
set -uo pipefail
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; Q=$X/scratch/queue; SS=$X/surrogate
mkdir -p "$SS"
while :; do
  open=$(awk -F, 'NR>1{print $1}' "$X/run/d1x_tasks.csv" | while read -r t; do
           [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done)
  n=$(printf '%s' "$open" | grep -c . || true)
  w=$(squeue -h -u "$USER" -n d1xw -t R | wc -l)
  echo "$(date '+%F %T') unfinished $n [$(echo $open | tr '\n' ' ')] running_workers $w"
  if [ "$n" -eq 0 ]; then
    printf '%s unfinished 0 running_workers %s\n' "$(date '+%F %T')" "$w" > "$SS/LABELS_DONE"
    break
  fi
  sleep 600
done
