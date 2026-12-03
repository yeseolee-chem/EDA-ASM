#!/bin/bash
# =====================================================================
# d1x_verify_only.sh <job_id> — D1X 의 PACK (worker_pool.sh 가 rc=0 뒤에 부른다; PACK 환경 변수로 지정).
# D1 pack_job.sh 의 1 · 0 · 2 · 2b 단계(끝났는지 확인, 잠금, 독립 검사 verify.json, TS 실패의 engine_scan.json)를
# 그대로 하고, 3 · 4 · 5 단계(*.gbw 삭제, archive.tgz 묶기, .packed)는 하지 않는다.
# 이유: docs/specs/D1X.md 7-1 "sp/ 의 출력과 .gbw, autodE 작업 트리는 지우지 않는다" (DECISIONS D-2).
# rc: 0 검사 완료(또는 이미 됨) · 1 오류 · 2 아직 안 끝난 반응 · 3 다른 검사가 진행 중 (pack_job.sh 와 같은 뜻)
# =====================================================================
set -uo pipefail
export LC_ALL=C
JOB=${1:?job_id 필요}
RUN_DIR=${RUN_DIR:?RUN_DIR 필요}
CONFIG=${D1P_CONFIG:-$RUN_DIR/config_run.yaml}
PY=${D1_PY:-python3}
SCRATCH=${SCRATCH_OVERRIDE:-$("$PY" -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['scratch'])")}
JD=$SCRATCH/jobs/$JOB
LOCK_STALE_S=${PACK_LOCK_STALE_S:-7200}
say() { echo "[verify-only $JOB] $*"; }

[ -d "$JD" ] || { say "폴더 없음: $JD"; exit 1; }
[ -f "$JD/.verified" ] && { say "이미 검사함"; exit 0; }
if [ ! -f "$JD/.done_label" ] && ! compgen -G "$JD/.fail_*" > /dev/null; then
    say "아직 끝나지 않았다 — 손대지 않음"; exit 2
fi

LOCK=$JD/.packlock
lock_note() { echo "${PBS_JOBID:-pid$$} $(hostname -s 2>/dev/null || uname -n) $$ $(date +%s)" > "$LOCK/owner"; }
if mkdir "$LOCK" 2>/dev/null; then
    lock_note
else
    age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
    if [ "$age" -ge "$LOCK_STALE_S" ] && mv "$LOCK" "$LOCK.stale.$$" 2>/dev/null && mkdir "$LOCK" 2>/dev/null; then
        say "오래된 잠금 ${age}s 를 넘겨받음: $(cat "$LOCK.stale.$$/owner" 2>/dev/null)"; rm -rf "$LOCK.stale.$$"; lock_note
    else
        rm -rf "$LOCK.stale.$$" 2>/dev/null
        say "다른 검사가 진행 중 — 손대지 않음 ($(cat "$LOCK/owner" 2>/dev/null))"; exit 3
    fi
fi
trap 'rm -rf "$LOCK"' EXIT

# ---- 독립 검사 (pack_job.sh 2단계 그대로)
if [ -f "$JD/.done_label" ] && [ ! -f "$JD/verify.json" ]; then
    if [ -d "$JD/sp" ]; then
        ( cd "$RUN_DIR" && "$PY" "${VERIFY_PY:-verify_job.py}" "$JD" > "$JD/verify.json.part" 2>"$JD/verify.err" )
        if [ -s "$JD/verify.json.part" ]; then
            mv "$JD/verify.json.part" "$JD/verify.json" || { say "verify.json 을 쓰지 못했다"; exit 1; }
            rm -f "$JD/verify.err"
            say "독립 검사: $(cd "$RUN_DIR" && "$PY" -c "import json,sys,verify_job as v; print(v.summary(json.load(open(sys.argv[1]))))" "$JD/verify.json")"
        else
            rm -f "$JD/verify.json.part"
            say "독립 검사 스크립트가 실패했다 (verify.err 참조)"; exit 1
        fi
    else
        say "sp/ 가 없다 — 독립 검사를 건너뛴다"
    fi
fi

# ---- TS 실패면 engine_scan.json (pack_job.sh 2b단계 그대로)
if [ -f "$JD/.fail_ts" ] && [ ! -f "$JD/engine_scan.json" ]; then
    if [ -d "$JD/ts" ]; then
        if ( cd "$RUN_DIR" && "$PY" -c "import json,sys; import orca_parse as op; print(json.dumps(op.engine_scan(sys.argv[1])))" "$JD/ts" ) \
             > "$JD/engine_scan.json.part" 2>/dev/null && [ -s "$JD/engine_scan.json.part" ]; then
            mv "$JD/engine_scan.json.part" "$JD/engine_scan.json"
            say "TS 트리 ORCA 점검: $(cut -c1-120 "$JD/engine_scan.json")"
        else
            rm -f "$JD/engine_scan.json.part"; say "TS 트리 점검 실패"; exit 1
        fi
    fi
fi

printf '{"date": "%s", "gbw_kept": %s, "packed": false}\n' "$(date -Is)" "$(find "$JD" -name '*.gbw' -type f | wc -l)" > "$JD/.verified.part" \
    && mv "$JD/.verified.part" "$JD/.verified" || { say ".verified 를 쓰지 못했다"; exit 1; }
say "완료 (gbw · sp · ts.tar 그대로 둠)"
exit 0
