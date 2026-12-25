#!/bin/bash
#SBATCH --job-name=d1rc_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/prep.slurm - docs/specs/D1XRC.md 4: run tree, row list and registration of D1XRC (nothing is submitted here).
# v2/jobs/setup.slurm with the D1XRC paths (copy of the D1 run tree with path-only edits, D1 dataset, quota baseline, engine
# versions), then rc_run.py plan and prereg. Idempotent until the registration is committed. D1, D1X v1 and v2 are only read.
set -euo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; XRUN=$X/run; XS=$X/scratch
D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/rc/results PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
mkdir -p "$XRUN" "$XS/jobs" "$XS/logs" "$XS/queue/pbslog" "$XS/queue/log" "$XS/d1" "$X/work/M" "$X/home01/d1_ledger" "$D1X_RESULTS"

# engine and package versions: the D1X start conditions 1-4 and 1-5 (s0_start.py, unchanged)
"$PY" - "$WT/analysis/d1x" <<'PYEOF'
import json, sys
sys.path.insert(0, sys.argv[1])
import s0_start as S
r = {"1-4": S.c14(), "1-5": S.c15()}
S.C.write_json(S.C.RES / "S0_env.json", r)
print(json.dumps({k: v["ok"] for k, v in r.items()}))
sys.exit(0 if all(v["ok"] for v in r.values()) else 3)
PYEOF

if [ ! -e "$X/work/xrun_setup.done" ]; then          # once only: a second rsync would put D1's RETRIES.md etc. back
    rsync -a --exclude results/ --exclude '.git/' "$D1RUN/" "$XRUN/"
    "$PY" "$WT/analysis/d1x/runtree_edit.py" apply
    date -Is > "$X/work/xrun_setup.done"
fi
git -C "$WT" archive origin/d1-dataset D1_build/dataset | tar -x -C "$XS/d1" --strip-components=2
( cd "$XS/d1" && sha256sum -c SHA256SUMS | tail -3 )

# quota baseline for ubai/bin/lfs from block counts (D1X DECISIONS D-19, D-20)
if ! grep -q "src=find_blocks_job_" "$XRUN/ubai/quota_base.txt"; then
    t=$(date +%s)
    read -r kb f < <(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    read -r dkb df < <(find "$X" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    echo "kb_used=$kb kb_soft=314572800 kb_hard=325058560 f_used=$f f_soft=10240000 t=$t src=find_blocks_job_$SLURM_JOB_ID du_kb=$dkb du_f=$df t_du=$t" > "$XRUN/ubai/quota_base.txt.tmp"
    mv "$XRUN/ubai/quota_base.txt.tmp" "$XRUN/ubai/quota_base.txt"
fi
cat "$XRUN/ubai/quota_base.txt"
kb=$(grep -o 'kb_used=[0-9]*' "$XRUN/ubai/quota_base.txt" | cut -d= -f2)
[ "$kb" -le 283115520 ] || { echo "STOP: used $((kb / 1048576)) GiB > 270 GiB (workers stop claiming at 280 GiB)"; exit 3; }
"$PY" "$WT/analysis/d1x/runtree_edit.py" check
echo "SETUP OK $(date)"
set +eu; source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; set -eu
python "$WT/analysis/d1x/rc/rc_run.py" plan
python "$WT/analysis/d1x/rc/rc_run.py" prereg
echo "PREP OK $(date)"
