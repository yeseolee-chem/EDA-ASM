#!/bin/bash
# ubai/d0judge.slurm — P5 판정: d0_recheck.py (누리온 코드 그대로) + 단계 시간 (누리온 KNL ÷ UBAI) → SPEED 근거.
#   S0 시간도 같이 본다 (ubai/s0.slurm 이 끝났으면): 누리온 jobs_stale/S0_* 대 UBAI jobs/S0.
#SBATCH --job-name=d1d0j
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; S=$B/d1_scratch
cd "$R" || exit 1
source "$R/nurion/env.sh" || exit 2
"$D1_PY" d0_recheck.py; rc=$?
echo "d0_recheck.py rc=$rc · $(grep -o '"pass": [a-z]*' results/D0_RECHECK.json | head -1)"
echo; echo "단계 시간 (초): 누리온 KNL 8코어 / UBAI 8코어 = 비"
tm() { awk -F'\t' -v s="$2" '$1==s {t=$3-$2} END{print t+0}' "$1/timing.tsv" 2>/dev/null; }
part() { sacct -n -X -j "$1" -o Partition%12 2>/dev/null | head -1 | tr -d ' '; }
for j in C0020 C0105; do
    for st in ref sp; do
        a=$(tm "$S/jobs_d0v_nurion/$j" $st); b=$(tm "$S/jobs/$j" $st)
        awk -v j=$j -v s=$st -v a="$a" -v b="$b" 'BEGIN{printf "  %s %-4s %6d / %6d = %s\n", j, s, a, b, (b>0 ? sprintf("%.2f", a/b) : "-")}'
    done
done
s0n=$S/jobs_stale/S0_20261013T093230      # 누리온의 마지막 S0 (PASS, 10-06). UBAI 첫 시도(실패)가 S0 를 옮길 때 이 이름이 됐다
if [ -n "$s0n" ] && [ -f "$S/jobs/S0/.done_label" ]; then
    for st in ts ref sp; do
        a=$(tm "$s0n" $st); b=$(tm "$S/jobs/S0" $st)
        awk -v s=$st -v a="$a" -v b="$b" 'BEGIN{printf "  S0    %-4s %6d / %6d = %s\n", s, a, b, (b>0 ? sprintf("%.2f", a/b) : "-")}'
    done
else
    echo "  S0: 아직 안 끝났거나 누리온 기록이 없다"
fi
exit $rc
