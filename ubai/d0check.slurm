#!/bin/bash
# ubai/d0check.slurm — P5: D0 대조 재계산을 UBAI 에서 다시 한다 (SPEC_D1_FIX1 §4.2; 누리온 main_submit.sh d0check 그대로).
#   1. 누리온의 8코어 결과 jobs/C0020 · jobs/C0105 → jobs_d0v_nurion/ (지우지 않는다; SPEED 를 잴 때 누리온 시간으로 쓴다)
#      누리온 results/D0_RECHECK.{json,md} → *.nurion.*  (1코어 결과 jobs_pilot_v1/ 은 그대로 — 판정 기준)
#   2. D1_RUN_DIR=$R nurion/main_submit.sh d0check   → preflight --d0check → d1v worker (qsub shim, cpu2 에서: 2칸 × 8코어)
#   3. ubai/d0judge.slurm 을 d1v 뒤에 (afterany): d0_recheck.py → results/D0_RECHECK.*  · 단계 시간 비교 (SPEED)
#   lfs shim 기준(ubai/quota_base.txt)이 생긴 뒤에 시작한다 (ubai/check.slurm 맨 앞이 만든다).
#   sbatch -p <idle> --dependency=after:<check> -o $Q/relaylog/d0check_%j.out ubai/d0check.slurm
#SBATCH --job-name=d1d0p
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai; S=$B/d1_scratch; Q=$S/queue
cd "$R" || exit 1
source "$R/nurion/env.sh" || exit 2
for i in $(seq 1 60); do [ -s "$U/quota_base.txt" ] && break; sleep 10; done
[ -s "$U/quota_base.txt" ] || { echo "ubai/quota_base.txt 가 없다 — check.slurm 을 먼저"; exit 1; }
mkdir -p "$S/jobs_d0v_nurion"
stamp=$(date +%Y%m%dT%H%M%S)
for j in C0020 C0105; do
    if [ -d "$S/jobs/$j" ] && [ ! -e "$S/jobs_d0v_nurion/$j" ]; then mv "$S/jobs/$j" "$S/jobs_d0v_nurion/$j" && echo "누리온 8코어 결과 $j → jobs_d0v_nurion/"
    elif [ -d "$S/jobs/$j" ]; then                    # 이전 UBAI 시도 — 지우지 않고 옮긴다 (빈 폴더에서 다시)
        mkdir -p "$S/jobs_d0v_ubai_try$stamp" && mv "$S/jobs/$j" "$S/jobs_d0v_ubai_try$stamp/$j" && echo "이전 UBAI 시도 $j → jobs_d0v_ubai_try$stamp/"
    fi
done
for f in D0_RECHECK.json D0_RECHECK.md; do
    [ -f "$R/results/$f" ] && [ ! -e "$R/results/${f%.*}.nurion.${f##*.}" ] && cp -p "$R/results/$f" "$R/results/${f%.*}.nurion.${f##*.}"
done
export QSUB_PARTITION=cpu2
D1_RUN_DIR=$R bash "$R/nurion/main_submit.sh" d0check; rc=$?
[ $rc -eq 0 ] || { echo "main_submit.sh d0check rc=$rc"; exit $rc; }
v=$(tail -1 "$Q/gen/V/jobs.tsv" | cut -f1)
[[ "$v" =~ ^[0-9]+$ ]] && [ "$v" != 24044393 ] || { echo "d1v 잡 번호를 못 읽었다: $v"; exit 1; }
env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
    sbatch --parsable -J d1d0j -p cpu1,cpu2 --dependency=afterany:"$v" -o "$Q/relaylog/d0judge_%j.out" "$U/d0judge.slurm" \
    && echo "d0judge 를 d1v $v 뒤에 냈다"
