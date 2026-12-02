#!/bin/bash
# jobs/submit.sh — ESPF (docs/specs/ESPF.md 12): one-shot submission of R -> A -> C -> E -> F -> W as a SLURM dependency chain (no
# login-node poller). Run once on the login node from analysis/espf/:   bash jobs/submit.sh
# Tasks (MaxSubmit 20 counts array elements): R 2 + Ridge/S-1 1 + KRR 2 + SVR 4 + NN 4 + S-2 2 + (R merge + collect) 1 + compare 1 +
# (figures + report) 1 = 18. Resources per spec 12 (ESPB submit_train.sh); KRR / SVR tuning n_jobs 24 for memory (DECISIONS).
# Every training task is idempotent (finished units are cached and skipped): a task clipped by the 48 h wall is resubmitted with the
# same command; collect exits 2 while units are missing and the chain stops there.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${ESPF_PARTITION:-cpu1,cpu2}
L=/gpfs/tmp_cpu2/yeseo1ee/espf/logs
E="ALL,PYENV=espley"
T="--time=48:00:00"
n=$(squeue -r -u "$USER" -h | wc -l)
[ $((n + 18)) -le 20 ] || { echo "queue holds $n tasks; 18 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
r=$(sbatch --parsable --array=0-1 -p $P $T -J espf_r --cpus-per-task=48 --mem=160G --output=$L/%x_%A_%a.out \
    --export=$E,ESPF_WORKERS=8 jobs/py.slurm ref_tfam.py run @I 2)
rg=$(sbatch --parsable -p $P $T -J espf_ridge --cpus-per-task=48 --mem=160G --output=$L/%x_%j.out \
     --export=$E,ESPF_GROUP=main+s1,ESPF_MODELS=Ridge,ESPF_WORKERS=1,ESPF_NJOBS=48 jobs/py.slurm ef_train.py run 0 1)
kr=$(sbatch --parsable --array=0-1 -p $P $T -J espf_krr --cpus-per-task=48 --mem=240G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=KRR,ESPF_WORKERS=1,ESPF_NJOBS=24 jobs/py.slurm ef_train.py run @I 2)
sv=$(sbatch --parsable --array=0-3 -p $P $T -J espf_svr --cpus-per-task=48 --mem=400G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=SVR,ESPF_WORKERS=1,ESPF_NJOBS=24 jobs/py.slurm ef_train.py run @I 4)
nn=$(sbatch --parsable --array=0-3 -p $P $T -J espf_nn --cpus-per-task=48 --mem=180G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=NN2+NN4,ESPF_WORKERS=24,ESPF_NJOBS=1 jobs/py.slurm ef_train.py run @I 4)
s2=$(sbatch --parsable --array=0-1 --dependency=afterok:$kr:$sv --kill-on-invalid-dep=yes -p $P $T -J espf_s2 --cpus-per-task=48 --mem=400G \
     --output=$L/%x_%A_%a.out --export=$E,ESPF_GROUP=s2,ESPF_WORKERS=1,ESPF_NJOBS=24 jobs/py.slurm ef_train.py run @I 2)
col=$(sbatch --parsable --dependency=afterok:$r:$rg:$kr:$sv:$nn:$s2 --kill-on-invalid-dep=yes -p $P $T -J espf_collect \
      --cpus-per-task=4 --mem=128G --output=$L/%x_%j.out --export=$E jobs/py.slurm ref_tfam.py merge ::: collect.py)
cmp=$(cd ../.. && sbatch --parsable --dependency=afterok:$col --kill-on-invalid-dep=yes -p $P $T -J espf_compare \
      --cpus-per-task=4 --mem=96G --output=$L/%x_%j.out gnn3/jobs/run.slurm analysis/espf/compare.py)
rep=$(sbatch --parsable --dependency=afterok:$cmp --kill-on-invalid-dep=yes -p $P $T -J espf_report \
      --cpus-per-task=2 --mem=32G --output=$L/%x_%j.out --export=ALL,PYENV=reactot jobs/py.slurm figures.py ::: report.py)
echo "r=$r ridge=$rg krr=$kr svr=$sv nn=$nn s2=$s2 collect=$col compare=$cmp report=$rep"
