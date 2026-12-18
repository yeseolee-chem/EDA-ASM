#!/bin/bash
#SBATCH --job-name=d1xs_pa
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# D1XS Phase A-1 (docs/specs/D1XS.md 5-1): append "## Phase X …", the table head and the spec's section 15 rows D-31, D-32,
# D-33 byte for byte to analysis/d1x/results/DECISIONS.md; D-33's "값:" text is replaced by P0_status.json D33_values
# (T_skipped.csv). STOP (exit 3) if a D-31 or higher row is already there or the spec rows are not found exactly once.
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
D=$WT/analysis/d1x/results/DECISIONS.md
SPEC=$WT/docs/specs/D1XS.md
P0=$WT/analysis/d1x/surrogate/results/P0_status.json
echo "host $(hostname) start $(date)"
if grep -qE '^\| D-(3[1-9]|[4-9][0-9])[^0-9a-z]' "$D"; then echo "STOP: a D-31+ row is already in DECISIONS.md"; exit 3; fi
n=$(grep -cE '^\| D-3[123] \|' "$SPEC")
[ "$n" -eq 3 ] || { echo "STOP: spec section 15 rows found $n (want 3)"; exit 3; }
VALS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["D33_values"])' "$P0") || { echo "STOP: no D33_values"; exit 3; }
OLD='값: `<쌍극자> ok_d / t_d (부족분, k_d)`를 쌍극자 다섯 개에 대해 쉼표로 이어 적는다.'
NEW="값: $VALS."
echo "D-33 값: $VALS"
TMP=$(mktemp)
{ printf '\n## Phase X (surrogate, docs/specs/D1XS.md)\n\n| # | 상황 | 결정 |\n|---|---|---|\n'
  grep -E '^\| D-3[123] \|' "$SPEC" | python3 -c 'import os,sys
o, n = os.fsencode(sys.argv[1]), os.fsencode(sys.argv[2])
s = sys.stdin.buffer.read()
if s.count(o) != 1:
    sys.exit("STOP: D-33 value placeholder found %d times" % s.count(o))
sys.stdout.buffer.write(s.replace(o, n))' "$OLD" "$NEW"
} > "$TMP" || { echo "STOP: building the rows failed"; rm -f "$TMP"; exit 3; }
cat "$TMP" >> "$D"
rm -f "$TMP"
grep -nE '^(## |\| D-3)' "$D" | cut -c1-90
echo "end $(date)"
