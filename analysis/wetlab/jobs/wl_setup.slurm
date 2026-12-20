#!/bin/bash
#SBATCH --job-name=wl_setup
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/wetlab/logs/%x_%j.out
# analysis/wetlab/jobs/wl_setup.slurm — Phase E-1: copy of analysis/d1x/jobs/xrun_setup.slurm for $WD (= D1X_BASE):
# $WD/run = rsync of the D1 run tree + analysis/d1x/runtree_edit.py apply (path edits only, D1X_BASE=$WD),
# D1 dataset files into $WD/scratch/d1 (refs_cr.py), lfs-shim quota baseline, runtree_edit.py check.
# Differences to xrun_setup: start condition = results/E_install.json (instead of D1X S0_start.json); paths from wl_env.sh.
set -euo pipefail
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-wetlab}/analysis/wetlab/jobs/wl_env.sh"
X=$WD; XRUN=$X/run; XS=$X/scratch
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
test -s "$WT/analysis/wetlab/results/E_install.json" || { echo "STOP: E_install.json missing (dft_tasks.py install)"; exit 3; }
mkdir -p "$XRUN" "$XS/jobs" "$XS/queue" "$XS/logs" "$XS/queue/pbslog" "$XS/queue/log" "$X/work" "$D1X_RESULTS"
if [ ! -e "$X/work/xrun_setup.done" ]; then
    keep=$(mktemp -d); cp "$XRUN/d1x_manifest.csv" "$XRUN/d1x_tasks.csv" "$keep"/   # dft_tasks.py install wrote these
    rsync -a --exclude results/ --exclude '.git/' "$D1RUN/" "$XRUN/"
    cp "$keep"/d1x_manifest.csv "$keep"/d1x_tasks.csv "$XRUN"/; rm -rf "$keep"
    "$D1PY" "$WT/analysis/d1x/runtree_edit.py" apply
    date -Is > "$X/work/xrun_setup.done"
fi
mkdir -p "$XS/d1"
git -C "$WT" archive origin/d1-dataset D1_build/dataset | tar -x -C "$XS/d1" --strip-components=2
( cd "$XS/d1" && sha256sum -c SHA256SUMS | tail -3 )
if ! grep -q "src=find_blocks_job_" "$XRUN/ubai/quota_base.txt"; then
    t=$(date +%s)
    read -r kb f < <(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    read -r dkb df < <(find "$X" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    echo "kb_used=$kb kb_soft=314572800 kb_hard=325058560 f_used=$f f_soft=10240000 t=$t src=find_blocks_job_$SLURM_JOB_ID du_kb=$dkb du_f=$df t_du=$t" > "$XRUN/ubai/quota_base.txt.tmp"
    mv "$XRUN/ubai/quota_base.txt.tmp" "$XRUN/ubai/quota_base.txt"
fi
cat "$XRUN/ubai/quota_base.txt"
"$D1PY" "$WT/analysis/d1x/runtree_edit.py" check
"$D1PY" "$WT/analysis/wetlab/dft_tasks.py" check
echo "end $(date)"
