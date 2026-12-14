#!/bin/bash
# ubai/check.slurm — P2 + P3 (한 번만): 누리온 시험 묶음을 이 서버에서 한 번 돌리고, 190행의 체크포인트를 읽어 본다.
#   0. lfs shim 기준 (ubai/quota_base.sh) — 로그인에서 쿼터를 읽은 뒤 B 에 쓰는 첫 잡이므로 맨 앞에서
#   1. tests/ (QM 없음, 가짜 스케줄러 · $TMPDIR 안에서): 누리온 것 그대로. test_pack_job.sh 는 누리온 반응 폴더
#      (/scratch/e1977a01/d1_scratch/jobs/T00879)가 있어야 해서 뺀다 (pack_job.sh 는 바뀌지 않았다)
#   2. 190행: ts.tar · sp.tar 목록을 ubai/premigration/lst/<T>.{ts,sp}.lst 에 남기고 (첫 세대 뒤 비교용),
#      checkpoints/*.chk 를 노드 /tmp 에 풀어 이 서버의 venv 로 unpickle 한다 (반응 폴더는 읽기만)
#   sbatch -p <idle> -o $Q/relaylog/check_%j.out ubai/check.slurm
#SBATCH --job-name=d1chk
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai; J=$B/d1_scratch/jobs
cd "$R" || exit 2
source "$R/nurion/env.sh" || exit 2
export TMPDIR=/tmp/d1chk.$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR" || exit 2; trap 'rm -rf "$TMPDIR"' EXIT
FAIL=0; say() { echo; echo "===== $* ($(date +%T)) ====="; }
hostname; date -Is

say "0. 쿼터 기준 · lfs shim"
bash "$U/quota_base.sh" || FAIL=$((FAIL+1))
"$LFS" quota -u "$USER" /scratch || FAIL=$((FAIL+1))

say "1. 누리온 시험 묶음"
# 시험은 저마다 가짜 qstat · qsub · lfs 를 쓴다. 혹시 빠뜨려도 진짜 잡이 나가지 않게 바깥 환경의 제출 명령은 막아 둔다.
G=$TMPDIR/guard; mkdir -p "$G"
for c in qsub sbatch scancel; do printf '#!/bin/sh\necho "check.slurm: 시험 중에는 %s 를 쓰지 않는다" >&2; exit 1\n' "$c" > "$G/$c"; chmod +x "$G/$c"; done
export PATH="$G:${PATH//$U\/bin:/}" QSUB=$G/qsub QSTAT=/bin/false LFS=/bin/false
for t in tests/test_method_lines_gates.py tests/test_aggregate_interim.py tests/test_fix1_aggregate.py; do
    echo "--- $t"; "$D1_PY" "$t" 2>&1 | tail -4; [ "${PIPESTATUS[0]}" -eq 0 ] && echo "  [OK] $t" || { echo "  [FAIL] $t"; FAIL=$((FAIL+1)); }
done
for t in tests/test_run_env.sh tests/test_run_task_local.sh tests/test_run_task_retry.sh tests/test_worker_pool.sh tests/test_main_submit.sh; do
    echo "--- $t"; bash "$t" > "$TMPDIR/t.log" 2>&1; rc=$?; tail -6 "$TMPDIR/t.log"
    [ $rc -eq 0 ] && echo "  [OK] $t" || { echo "  [FAIL] $t rc=$rc"; FAIL=$((FAIL+1)); cp "$TMPDIR/t.log" "$U/premigration/$(basename "$t").fail.log"; }
done

say "2. 190행 체크포인트"
mkdir -p "$U/premigration/lst"
nck=0; nbad=0; nrow=0
while read -r T; do
    jd=$J/$T; nrow=$((nrow+1))
    for st in ts sp; do
        [ -f "$jd/$st.tar" ] && tar -tvf "$jd/$st.tar" > "$U/premigration/lst/$T.$st.lst" 2>&1
    done
    [ -f "$jd/ts.tar" ] || continue
    d=$TMPDIR/ck/$T; mkdir -p "$d"
    tar -xf "$jd/ts.tar" -C "$d" --wildcards '*checkpoints/*.chk' 2>/dev/null
done < "$U/rows190.txt"
"$D1_PY" - "$TMPDIR/ck" <<'PY' || FAIL=$((FAIL+1))
import pickle, sys, pathlib, collections
import autode  # noqa: F401  (the pickles hold autodE objects)
root = pathlib.Path(sys.argv[1]); n = 0; bad = []; per = collections.Counter()
for f in sorted(root.rglob("*.chk")):
    n += 1; per[f.name.rsplit("_", 1)[-1] if "_" in f.name else f.name] += 0
    try:
        with open(f, "rb") as fh:
            d = dict(pickle.load(fh))
        per[f.relative_to(root).parts[0]] += 1
    except Exception as e:
        bad.append(f"{f.relative_to(root)}: {type(e).__name__}: {e}")
rows = len({p.relative_to(root).parts[0] for p in root.rglob("*.chk")})
print(f"  checkpoints {n} in {rows} rows · unpickle failures {len(bad)}")
for b in bad[:20]:
    print("   ", b)
sys.exit(1 if bad else 0)
PY
echo "  rows $nrow · listings $(ls "$U/premigration/lst" | wc -l)"

say "result"
echo "FAIL=$FAIL"
exit $FAIL
