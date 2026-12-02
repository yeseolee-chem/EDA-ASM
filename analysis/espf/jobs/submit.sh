#!/bin/bash
# jobs/submit.sh — ESPF (docs/specs/ESPF.md 12): one-shot submission of R -> A -> C -> E -> F -> W as a SLURM dependency chain (no
# login-node poller). Run once on the login node from analysis/espf/:   bash jobs/submit.sh
# Layout (DECISIONS DEC-25, 2026-12-02): the first layout asked 48 cores per task (a whole cpu1 node) and sat in the queue; the user
# asked for <= 24 cores, lower if 24 still waits. sbatch --test-only: 16-24 cores start later than 6-12 cores, 2-4 cores earliest. So:
#   SVR    7 tasks x 12 cores, joblib n_jobs 12 (~13 GB per worker)                     180G
#   NN     4 tasks x 10 cores, 5 unit workers x 2 TF threads                              48G
#   KRR    2 tasks x 12 cores, joblib n_jobs 12 (~8 GB per worker)                       120G
#   rr     1 task  x  2 cores: ref_tfam run 0 1 (60 refits + E-A, sequential) ::: Ridge main + S-1 (sequential)   32G
#   S-2    2 tasks x  4 cores, 2 unit workers (m = 2N fits, ~30 GB each), afterok KRR + SVR                 80G
#   merge+collect, compare, figures+report: 1 each
# = 19 tasks (MaxSubmit 20 counts array elements). Submission order = priority among our own jobs: the longest (SVR) first.
# Results do not depend on n_jobs / workers (unit fingerprints exclude them; joblib keeps the task order). Every training task is
# idempotent (finished units are cached and skipped): a task clipped by the 48 h wall is resubmitted with the same command; collect
# exits 2 while units are missing and the chain stops there.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${ESPF_PARTITION:-cpu1,cpu2}
L=/gpfs/tmp_cpu2/yeseo1ee/espf/logs
E="ALL,PYENV=espley"
T="--time=48:00:00"
n=$(squeue -r -u "$USER" -h | wc -l)
[ $((n + 19)) -le 20 ] || { echo "queue holds $n tasks; 19 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
sv=$(sbatch --parsable --array=0-6 -p $P $T -J espf_svr --cpus-per-task=12 --mem=180G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=SVR,ESPF_WORKERS=1,ESPF_NJOBS=12 jobs/py.slurm ef_train.py run @I 7)
nn=$(sbatch --parsable --array=0-3 -p $P $T -J espf_nn --cpus-per-task=10 --mem=48G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=NN2+NN4,ESPF_WORKERS=5,ESPF_NJOBS=1 jobs/py.slurm ef_train.py run @I 4)
kr=$(sbatch --parsable --array=0-1 -p $P $T -J espf_krr --cpus-per-task=12 --mem=120G --output=$L/%x_%A_%a.out \
     --export=$E,ESPF_GROUP=main,ESPF_MODELS=KRR,ESPF_WORKERS=1,ESPF_NJOBS=12 jobs/py.slurm ef_train.py run @I 2)
rr=$(sbatch --parsable -p $P $T -J espf_rr --cpus-per-task=2 --mem=32G --output=$L/%x_%j.out \
     --export=$E,ESPF_GROUP=main+s1,ESPF_MODELS=Ridge,ESPF_WORKERS=1,ESPF_NJOBS=1 jobs/py.slurm ref_tfam.py run 0 1 ::: ef_train.py run 0 1)
s2=$(sbatch --parsable --array=0-1 --dependency=afterok:$kr:$sv --kill-on-invalid-dep=yes -p $P $T -J espf_s2 --cpus-per-task=4 --mem=80G \
     --output=$L/%x_%A_%a.out --export=$E,ESPF_GROUP=s2,ESPF_WORKERS=2,ESPF_NJOBS=1 jobs/py.slurm ef_train.py run @I 2)
col=$(sbatch --parsable --dependency=afterok:$rr:$kr:$sv:$nn:$s2 --kill-on-invalid-dep=yes -p $P $T -J espf_collect \
      --cpus-per-task=4 --mem=64G --output=$L/%x_%j.out --export=$E jobs/py.slurm ref_tfam.py merge ::: collect.py)
cmp=$(cd ../.. && sbatch --parsable --dependency=afterok:$col --kill-on-invalid-dep=yes -p $P $T -J espf_compare \
      --cpus-per-task=4 --mem=64G --output=$L/%x_%j.out gnn3/jobs/run.slurm analysis/espf/compare.py)
rep=$(sbatch --parsable --dependency=afterok:$cmp --kill-on-invalid-dep=yes -p $P $T -J espf_report \
      --cpus-per-task=2 --mem=32G --output=$L/%x_%j.out --export=ALL,PYENV=reactot jobs/py.slurm figures.py ::: report.py)
echo "svr=$sv nn=$nn krr=$kr rr=$rr s2=$s2 collect=$col compare=$cmp report=$rep"
