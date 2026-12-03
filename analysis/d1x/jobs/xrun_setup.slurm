#!/bin/bash
#SBATCH --job-name=d1x_xrun
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/xrun_setup.slurm — spec 2-1/2-2: $XRUN copy of the D1 run tree + path-only edits, D1 dataset in $XS/d1,
# lfs-shim quota baseline (DECISIONS D-19). Idempotent: rsync only adds/updates, edits are exact replacements with counts.
set -euo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x; XRUN=$X/run; XS=$X/scratch
D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
"$PY" -c "import json,sys; d=json.load(open('$WT/analysis/d1x/results/S0_start.json')); print('S0 all_ok', d['all_ok']); sys.exit(0 if d['all_ok'] else 1)"

# 2-2: the copy (spec command) and the queue folders the D1 worker expects
mkdir -p "$XRUN" "$XS/jobs" "$XS/queue" "$XS/logs" "$XS/queue/pbslog" "$XS/queue/log" "$X/work"
if [ ! -e "$X/work/xrun_setup.done" ]; then          # once only: a second rsync would put D1's RETRIES.md etc. back
    rsync -a --exclude results/ --exclude '.git/' "$D1RUN/" "$XRUN/"
    "$PY" "$WT/analysis/d1x/runtree_edit.py" apply
    date -Is > "$X/work/xrun_setup.done"
fi

# 2-1: D1 dataset files from origin/d1-dataset into $XS/d1, checked against SHA256SUMS
mkdir -p "$XS/d1"
git -C "$WT" archive origin/d1-dataset D1_build/dataset | tar -x -C "$XS/d1" --strip-components=2
( cd "$XS/d1" && sha256sum -c SHA256SUMS | tail -3 )

# D-19: quota baseline for ubai/bin/lfs from block counts (GPFS quota cannot be read on compute nodes, mmlsquota is not run
# on the login node). kb_used/f_used = both user trees (/gpfs/home1/yeseo1ee + /gpfs/tmp_cpu2/yeseo1ee), du_* = the d1x tree.
if ! grep -q "src=find_blocks_job_" "$XRUN/ubai/quota_base.txt"; then
    t=$(date +%s)
    read -r kb f < <(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    read -r dkb df < <(find "$X" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    echo "kb_used=$kb kb_soft=314572800 kb_hard=325058560 f_used=$f f_soft=10240000 t=$t src=find_blocks_job_$SLURM_JOB_ID du_kb=$dkb du_f=$df t_du=$t" > "$XRUN/ubai/quota_base.txt.tmp"
    mv "$XRUN/ubai/quota_base.txt.tmp" "$XRUN/ubai/quota_base.txt"
fi
cat "$XRUN/ubai/quota_base.txt"
LFS_OUT=$(USER=$USER "$XRUN/ubai/bin/lfs" quota -u "$USER" /scratch) && echo "$LFS_OUT"
"$PY" "$WT/analysis/d1x/runtree_edit.py" check
echo "end $(date)"
