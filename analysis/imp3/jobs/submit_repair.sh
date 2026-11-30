#!/bin/bash
# jobs/submit_repair.sh — IMP3 repair chain after the DEC-18 re-registration (DECISIONS.md DEC-18 / DEC-19), submitted
# once from the login node (from analysis/imp3/):   bash jobs/submit_repair.sh [<AP array job id, default 1105250>]
#   R0' (EQ selftest ::: CTRL fold 4 --replace-stale: the re-registered code must still be bit-identical to GNN3R2)
#   -> EQ' and LC' arrays 0-4 with --replace-stale (afterok R0') -> collect (afterok AP : EQ' : LC') -> compare -> figures ::: report
# 1 + 5 + 5 + 1 + 1 + 1 = 14 tasks; the AP array of the first submission keeps running (its units were made by the previous
# code sha, numerically identical: DEC-18). Check `squeue -u $USER -h | wc -l` + 14 <= 20 (done below).
set -euo pipefail
cd "$(dirname "$0")/../../.."                             # repository root ($WT)
AP=${1:-1105250}
IM=${IMP3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/imp3}
L=$IM/logs
T="--time=48:00:00"
G="-p ${IMP3_GPU_PARTITION:-gpu1} --gres=gpu:rtx3090:1 --cpus-per-task=4"
CPU="-p ${IMP3_CPU_PARTITION:-cpu1,cpu2}"
K="--kill-on-invalid-dep=yes"
X="--export=ALL,GNN3_SCRATCH=$IM,IMP3_SCRATCH=$IM"
RUN=analysis/imp3/jobs/run.slurm
n=$(squeue -u "$USER" -h | wc -l)
[ $((n + 14)) -le 20 ] || { echo "queue holds $n tasks; 14 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
r0=$(sbatch --parsable $G --mem=32G $T $K -J imp3_r0b --output=$L/%x_%j.out $X $RUN \
      analysis/imp3/train_unit.py --arm EQ --selftest ::: analysis/imp3/train_unit.py --arm CTRL --fold 4 --replace-stale)
eq=$(sbatch --parsable --array=0-4 --dependency=afterok:$r0 $K $G --mem=48G $T -J imp3_eq --output=$L/%x_%A_%a.out $X $RUN \
      analysis/imp3/train_unit.py --arm EQ --fold-from-array --replace-stale)
lc=$(sbatch --parsable --array=0-4 --dependency=afterok:$r0 $K $G --mem=32G $T -J imp3_lc --output=$L/%x_%A_%a.out $X $RUN \
      analysis/imp3/train_unit.py --arm LC --fold-from-array --replace-stale)
col=$(sbatch --parsable --dependency=afterok:$AP:$eq:$lc $K $CPU --cpus-per-task=4 --mem=32G $T -J imp3_collect \
      --output=$L/%x_%j.out $X $RUN analysis/imp3/collect.py)
cmp=$(sbatch --parsable --dependency=afterok:$col $K $CPU --cpus-per-task=4 --mem=32G $T -J imp3_compare \
      --output=$L/%x_%j.out $X $RUN analysis/imp3/compare.py)
rep=$(cd analysis/imp3 && sbatch --parsable --dependency=afterok:$cmp $K $CPU --cpus-per-task=2 --mem=16G $T -J imp3_report \
      --output=$L/%x_%j.out --export=ALL,PYENV=reactot,IMP3_SCRATCH=$IM jobs/py.slurm figures.py ::: report.py)
echo "r0b=$r0 eq=$eq lc=$lc collect=$col compare=$cmp report=$rep (ap=$AP)"
