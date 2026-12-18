#!/bin/bash
#SBATCH --job-name=d1xs_A
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# D1XS Phase A steps that read no D1X label (docs/specs/D1XS.md 5-2..5-4): script sha256 (16), the spec's section 16
# code blocks appended from the files, $PGS HEAD, test_synthetic.py, anchor_map.py, a_check.py (A-1, A-2).
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
SUR=$WT/analysis/d1x/surrogate
SS=/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate
PGS=/gpfs/tmp_cpu2/yeseo1ee/d1x/g2/pairgnn-share
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$SS" "$SUR/results"
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse --short HEAD) python $(python -V 2>&1)"
echo "== 16 sha256"
rc=0
while read -r f want; do
  got=$(sha256sum "$SUR/$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] && echo "ok   $f" || { echo "DIFF $f $got != $want"; rc=3; }
done <<'EOF'
anchor_map.py bdbfb88a3596d53da5ce02e49e0edcaefdfcddf727863d4ed723568c2e213fcb
evaluate_d1x.py c37c50e75b7d30f01978c2c8e4d355be99998923e4056ccdca519a99d3f5dbd2
test_synthetic.py 3d02df064d7a6e7be9e02e75caa4bf618b1fed8f9920e527dbddf6620b111f92
EOF
[ $rc -eq 0 ] || { echo "STOP: script sha256"; exit 3; }
echo "== spec section 16 code blocks"
SPEC=$WT/docs/specs/D1XS.md
if ! grep -q '^### `analysis/d1x/surrogate/anchor_map.py`' "$SPEC"; then
  T=$(mktemp)
  sed '/^각 코드 블록에서 여는 줄/q' "$SPEC" | sed '$ s/ (스크립트 본문은.*$//' > "$T"
  for f in anchor_map.py evaluate_d1x.py test_synthetic.py; do
    printf '\n\n### `analysis/d1x/surrogate/%s`\n\n```python\n' "$f" >> "$T"
    cat "$SUR/$f" >> "$T"
    printf '```\n' >> "$T"
  done
  mv "$T" "$SPEC"
fi
grep -c '^```python' "$SPEC"
echo "== PGS HEAD $(git -C "$PGS" rev-parse --short HEAD)"
echo "== test_synthetic"
python "$SUR/test_synthetic.py" "$SS/synth" 2>&1 | tail -4
echo "== anchor_map"
cd "$WT" && python "$SUR/anchor_map.py" --manifest analysis/d1x/results/interior_manifest.csv.gz \
  --plan analysis/d1x/results/S_plan.json --d1 "$PGS/upstream_data/cr2/X_targets.csv" \
  --dataset "$PGS/pipeline/model/data/reactions.csv" --out "$SUR/results/anchors_d1x.csv"
echo "== A-1 / A-2"
python "$SUR/a_check.py" | tail -40
echo "rc end $(date)"
