#!/bin/bash
# ubai/check2.slurm — P2 다시 (check.slurm 의 실패 3건 뒤): 시험이 누리온 기본 경로에 기대던 부분을 환경으로 채운 뒤 한 번.
#   A. 실제 d1_run (UBAI 설정): env.sh 가 RUN_DIR · D1_RUN_DIR 를 내보낸다 (누리온에선 기본값이 곧 실제 경로였다).
#      test_run_env.sh 는 SLURM_JOB_ID 없이 (누리온 PBS 잡처럼) — run_env.sh 는 SLURM_JOB_ID 를 PBS_JOBID 보다 먼저 쓴다.
#   B. 노드 /tmp 의 d1_run 사본에 누리온 호스트 파일(config_run.yaml · env.sh · worker.pbs · preflight.py)을 되돌려 놓고
#      같은 시험 묶음 — 누리온 설정의 기대값(구간 8·8·6·4, long · SKL 풀)을 그대로 보는 시험(test_main_submit)용.
#   test_pack_job.sh 는 누리온 반응 폴더가 있어야 해서 둘 다 뺀다.
#SBATCH --job-name=d1chk2
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai
source "$R/nurion/env.sh" || exit 2
export TMPDIR=/tmp/d1chk2.$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR" || exit 2; trap 'rm -rf "$TMPDIR"' EXIT
G=$TMPDIR/guard; mkdir -p "$G"
for c in qsub sbatch scancel; do printf '#!/bin/sh\necho "check2: 시험 중에는 %s 를 쓰지 않는다" >&2; exit 1\n' "$c" > "$G/$c"; chmod +x "$G/$c"; done
export PATH="$G:${PATH//$U\/bin:/}" QSUB=$G/qsub QSTAT=/bin/false LFS=/bin/false
FAIL=0; LOGD=$U/premigration/check2; mkdir -p "$LOGD"
suite() {   # $1 = 이름, $2 = d1_run 폴더
    local name=$1 dir=$2 t rc
    echo; echo "===== $name ($dir) $(date +%T)"
    cd "$dir" || return
    for t in tests/test_method_lines_gates.py tests/test_aggregate_interim.py tests/test_fix1_aggregate.py; do
        "$D1_PY" "$t" > "$TMPDIR/t.log" 2>&1; rc=$?
        [ $rc -eq 0 ] && echo "  [OK]   $t ($(grep -E '결과|통과' "$TMPDIR/t.log" | tail -1))" || { echo "  [FAIL] $t rc=$rc"; FAIL=$((FAIL+1)); cp "$TMPDIR/t.log" "$LOGD/$name.$(basename "$t").log"; }
    done
    for t in tests/test_run_env.sh tests/test_run_task_local.sh tests/test_run_task_retry.sh tests/test_worker_pool.sh tests/test_main_submit.sh; do
        env -u SLURM_JOB_ID bash "$t" > "$TMPDIR/t.log" 2>&1; rc=$?
        cp "$TMPDIR/t.log" "$LOGD/$name.$(basename "$t").log"
        [ $rc -eq 0 ] && echo "  [OK]   $t ($(grep -E '결과' "$TMPDIR/t.log" | tail -1))" \
                       || { echo "  [FAIL] $t rc=$rc ($(grep -E '결과' "$TMPDIR/t.log" | tail -1))"; grep -F '[FAIL]' "$TMPDIR/t.log" | head -8 | sed 's/^/      /'; FAIL=$((FAIL+1)); }
    done
}
suite ubai "$R"
C=$TMPDIR/d1_run_nurioncfg
cp -a "$R" "$C" && for f in config_run.yaml preflight.py; do cp -p "$R/nurion/orig_nurion/$f" "$C/$f"; done \
    && cp -p "$R/nurion/orig_nurion/env.sh" "$R/nurion/orig_nurion/worker.pbs" "$C/nurion/"
export RUN_DIR=$C D1_RUN_DIR=$C
suite nurioncfg "$C"
echo; echo "FAIL=$FAIL (시험 출력: $LOGD/)"
exit $FAIL
