#!/bin/bash
# ubai/snapshot_labels.slurm — 지금까지 끝난 D1 행의 라벨을 하나로 묶는다 (사용자 2026-10-14).
#   누리온 코드 그대로: aggregate_run.py --final (거두어 간 행은 장부의 요약 묶음에서, 아직 안 거둔 UBAI 행은 jobs/ 에서 읽는다)
#   → $B/d1_results/snapshot_<시각>/ : labels_d1.json · d1_status.csv · geometries/ · RUN_REPORT.md · RETRIES.md
#   → D1_build/results_d1/snapshot_<시각>/ : labels_all.json (= labels_d1.json) · d1_status.csv · RUN_REPORT.md · SUMMARY.txt
#   읽기만 한다 (--out 밖에는 쓰지 않는다 — aggregate_run.py 의 --final 분기). 도는 worker 와 겹쳐도 된다.
#   sbatch -p cpu1,cpu2 -o $Q/relaylog/snapshot_%j.out ubai/snapshot_labels.slurm
#SBATCH --job-name=d1snap
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=32G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai
D=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction/D1_build/results_d1
cd "$R" || exit 1
source "$R/nurion/env.sh" || exit 2
stamp=$(date +%Y%m%d_%H%M)
OUT=$B/d1_results/snapshot_$stamp; DEL=$D/snapshot_$stamp
mkdir -p "$OUT" "$DEL" || exit 1
echo "$(hostname) $(date -Is) → $OUT"
"$D1_PY" aggregate_run.py --final --out "$OUT" || { echo "aggregate_run.py --final 실패"; exit 1; }
cp -p "$OUT/labels_d1.json" "$DEL/labels_all.json" && cp -p "$OUT/d1_status.csv" "$OUT/RUN_REPORT.md" "$DEL/"
"$D1_PY" - "$DEL/labels_all.json" "$OUT/d1_status.csv" "$U/rows190.txt" > "$DEL/SUMMARY.txt" <<'PY'
import csv, json, math, sys, collections
recs = json.load(open(sys.argv[1]))
st = list(csv.DictReader(open(sys.argv[2])))
r190 = set(open(sys.argv[3]).read().split())
ids = [r.get("job_id") for r in recs]
need = ("barrier_kcal", "d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft")
bad = [r.get("job_id") for r in recs if any(not isinstance(r.get(k), (int, float)) or not math.isfinite(r.get(k)) for k in need)]
cls = collections.Counter(r.get("class") for r in st)
harv = {r["job_id"] for r in st if r.get("harvested")}
skel = collections.Counter(r.get("skeleton") for r in recs)
print(f"labels_all.json: {len(recs)} 행 (job_id 중복 {len(ids) - len(set(ids))}) · status ok {sum(r.get('status') == 'ok' for r in recs)}")
print(f"  9개 타깃(barrier · d1 · d2 · EDA 6채널) 숫자 아닌 행: {len(bad)} {bad[:10]}")
print(f"  출처: 누리온에서 거둔 행 {sum(i in harv for i in ids)} · UBAI 에서 끝난 행 {sum(i not in harv for i in ids)} (그중 잘린 190행 {sum(i in r190 for i in ids)})")
print(f"  D'' (DppC · DppT): {skel.get('DppC', 0) + skel.get('DppT', 0)} 행 — 누리온 메모: 기준 구조(d2) 다시 계산 전에는 쓰지 말 것")
print(f"  골격별: " + " · ".join(f"{k} {v}" for k, v in sorted(skel.items(), key=lambda x: str(x[0]))))
print(f"d1_status.csv: {len(st)} 행 · 분류 " + " · ".join(f"{k} {v}" for k, v in cls.most_common()))
PY
cat "$DEL/SUMMARY.txt"; ls -la "$DEL"; date -Is
