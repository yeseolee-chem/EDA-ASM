#!/bin/bash
# ubai/topup1.slurm — 세대 도중 worker 하나 보충 (누리온 main_submit.sh topup 그대로, D1_TOPUP_MAX=1).
#   2026-10-14: 라벨 묶음(snapshot)에 자리를 내느라 worker 1007901 을 취소했다 → 하나를 다시 낸다.
#   벽시계(SLURM)는 48h 그대로 (qsub shim), worker 의 자기 마감 WALL_H 는 이 세대 worker 들의 마감까지 남은 시간으로 —
#   새 48h 를 주면 나머지 worker 가 끝난 뒤 이 하나만 홀로 돌고 다음 relay 가 그만큼 늦어진다.
#   기록: gen/<세대>/topup_jobs.tsv · submissions.log (누리온 topup 과 같은 곳)
#SBATCH --job-name=d1top
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; Q=$B/d1_scratch/queue
cd "$R" || exit 1
source "$R/nurion/env.sh" || exit 2
g=$(cat "$Q/gen/current"); now=$(date +%s); dl=""
for j in $(cut -f1 "$Q/gen/$g/jobs.tsv"); do
    [ -f "$Q/workers/$j.alive" ] || continue
    d=$(grep -o 'deadline=[0-9]*' "$Q/workers/$j" 2>/dev/null | cut -d= -f2)
    [[ "$d" =~ ^[0-9]+$ ]] && { [ -z "$dl" ] || [ "$d" -lt "$dl" ]; } && dl=$d
done
[ -n "$dl" ] || { echo "세대 $g 의 살아 있는 worker 마감을 찾지 못했다"; exit 1; }
wh=$(( (dl - now) / 3600 ))
echo "세대 $g · 이 세대 worker 마감 $(date -d @"$dl" '+%F %T') · 보충 worker WALL_H=$wh"
[ "$wh" -ge 4 ] || { echo "남은 시간이 4시간보다 적다 — 내지 않는다"; exit 1; }
D1_TOPUP_MAX=1 WALL_H=$wh D1_RUN_DIR=$R bash "$R/nurion/main_submit.sh" topup; rc=$?
tail -2 "$Q/gen/$g/topup_jobs.tsv" 2>/dev/null
exit $rc
