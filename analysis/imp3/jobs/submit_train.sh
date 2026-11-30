#!/bin/bash
# jobs/submit_train.sh — IMP3 (docs/specs/IMP3.md 12): one-shot submission of R0 -> AP / EQ / LC arrays -> C collect ->
# E compare -> F figures + R report as a SLURM dependency chain (no login-node poller). Run once on the login node from
# analysis/imp3/ after commit 1 (pre-registration):   bash jobs/submit_train.sh
# (check `squeue -u $USER -h | wc -l` + 19 <= 20 first). Tasks: R0 1 + AP 5 + EQ 5 + LC 5 + collect 1 + compare 1 +
# figures/report 1 = 19. Every training task is idempotent at the fit level (resubmit the same command after a 48 h wall);
# collect exits 2 while units are missing. A stopped arm (exit 3) invalidates the collect dependency: resubmit collect,
# compare and report by hand with `collect.py --arms <remaining>` (spec 12-5).
set -euo pipefail
cd "$(dirname "$0")/../../.."                             # repository root ($WT): run.slurm paths are repo-relative
IM=${IMP3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/imp3}
L=$IM/logs
T="--time=48:00:00"
G="-p ${IMP3_GPU_PARTITION:-gpu1} --gres=gpu:rtx3090:1 --cpus-per-task=4"
CPU="-p ${IMP3_CPU_PARTITION:-cpu1,cpu2}"
K="--kill-on-invalid-dep=yes"
X="--export=ALL,GNN3_SCRATCH=$IM,IMP3_SCRATCH=$IM"
RUN=analysis/imp3/jobs/run.slurm
n=$(squeue -u "$USER" -h | wc -l)                          # spec 12-3: queued tasks + 19 <= 20 (MaxSubmit counts array elements)
[ $((n + 19)) -le 20 ] || { echo "queue holds $n tasks; 19 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
r0=$(sbatch --parsable $G --mem=32G $T $K -J imp3_r0 --output=$L/%x_%j.out $X $RUN \
      analysis/imp3/train_unit.py --arm EQ --selftest ::: analysis/imp3/train_unit.py --arm CTRL --fold 4)
ap=$(sbatch --parsable --array=0-4 --dependency=afterok:$r0 $K $G --mem=32G $T -J imp3_ap --output=$L/%x_%A_%a.out $X $RUN \
      analysis/imp3/train_unit.py --arm AP --fold-from-array)
eq=$(sbatch --parsable --array=0-4 --dependency=afterok:$r0 $K $G --mem=48G $T -J imp3_eq --output=$L/%x_%A_%a.out $X $RUN \
      analysis/imp3/train_unit.py --arm EQ --fold-from-array)
lc=$(sbatch --parsable --array=0-4 --dependency=afterok:$r0 $K $G --mem=32G $T -J imp3_lc --output=$L/%x_%A_%a.out $X $RUN \
      analysis/imp3/train_unit.py --arm LC --fold-from-array)
col=$(sbatch --parsable --dependency=afterok:$ap:$eq:$lc $K $CPU --cpus-per-task=4 --mem=32G $T -J imp3_collect \
      --output=$L/%x_%j.out $X $RUN analysis/imp3/collect.py)
cmp=$(sbatch --parsable --dependency=afterok:$col $K $CPU --cpus-per-task=4 --mem=32G $T -J imp3_compare \
      --output=$L/%x_%j.out $X $RUN analysis/imp3/compare.py)
rep=$(cd analysis/imp3 && sbatch --parsable --dependency=afterok:$cmp $K $CPU --cpus-per-task=2 --mem=16G $T -J imp3_report \
      --output=$L/%x_%j.out --export=ALL,PYENV=reactot,IMP3_SCRATCH=$IM jobs/py.slurm figures.py ::: report.py)
echo "r0=$r0 ap=$ap eq=$eq lc=$lc collect=$col compare=$cmp report=$rep"
