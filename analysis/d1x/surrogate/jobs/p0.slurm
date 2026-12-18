#!/bin/bash
#SBATCH --job-name=d1xs_p0
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# D1XS Phase 0 (docs/specs/D1XS.md 4): 4-1 git state (fetch is done on the login node before submitting), 4-2 sample.py
# check (reactot, as py.slurm), 4-3/4-4 row classes and T_skipped.csv (surrogate/p0_status.py, D1 venv as l_x.py), 4-5 slots.
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date)"
echo "== 4-1 git"
h=$(git -C "$WT" rev-parse HEAD); o=$(git -C "$WT" rev-parse origin/d1x)
tr=$(git -C "$WT" status --porcelain --untracked-files=no | wc -l)
git -C "$WT" status --short
echo "HEAD $h origin/d1x $o tracked_changes $tr"
if [ "$h" = "$o" ] && [ "$tr" -eq 0 ]; then echo "4-1 PASS"; else echo "4-1 STOP"; exit 3; fi
echo "== 4-2 sample.py check (reactot)"
( source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; python "$WT/analysis/d1x/sample.py" check )
rc=$?
echo "4-2 rc $rc"
[ $rc -eq 0 ] || { echo "4-2 STOP"; exit 3; }
echo "== 4-3 / 4-4 (D1 venv)"
/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python "$WT/analysis/d1x/surrogate/p0_status.py"
rc=$?
echo "4-3 rc $rc"
echo "== 4-5 slots"
run=$(squeue -h -u "$USER" -t R | wc -l); all=$(squeue -h -u "$USER" | wc -l)
echo "running $run total $all free_run $((10 - run)) free_submit $((20 - all))"
echo "end $(date) rc $rc"
exit $rc
