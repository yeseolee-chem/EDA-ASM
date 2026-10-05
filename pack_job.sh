#!/bin/bash
# =====================================================================
# pack_job.sh <job_id> — 끝난 반응 폴더를 검사하고 정리한다. worker_pool.sh 와 main_submit.sh cycle 이 부른다.
#
#   1. 끝났는지 확인 (.done_label 또는 .fail_* 이 있어야 한다). 아니면 아무것도 하지 않고 rc=2.
#   2. 라벨이 있으면 독립 검사 (verify_job.py) → verify.json
#        gates.evaluate()       G1–G3, bond reference, 기하 동일성, SMD 균일성
#        method_lines.check_job SMD(water) 3회 · %cpcm 없음 · 단독 4개 smd true · 전하 합
#        label.json 대조        저장소가 쓴 숫자 12개 = 출력에서 직접 다시 읽은 숫자 (|Δ| ≤ 1e-6 kcal/mol)
#      (묶기 전에 해야 한다. 이 검사들은 sp/ 의 입출력을 읽는다.)
#   3. *.gbw 삭제 (사용자 지시: 라벨이 끝나면 필요 없다)
#   4. 하위 폴더 전부(ts/ ref/ sp/ stereo/ inputs/ label/ audit_view/ …)와 노드 로컬 단계의 ts.tar · sp.tar 를
#      archive.tgz 하나로 묶는다.
#      압축 안의 목록이 원본과 정확히 같으면 .archive_ok 를 쓰고, 그 뒤에만 원본을 지운다.
#   5. .packed 에 기록. 맨 위의 작은 결과 파일(label.json, *_result.json, *.xyz, timing.tsv,
#      .done_*/.fail_* 표시)은 그대로 둔다 — aggregate_run.py 는 이것만 읽는다.
#
#   한 반응에 정리하는 프로세스는 하나뿐이다 (.packlock). 어디서 끊겨도 다시 부르면 이어서 끝낸다.
#   archive.tgz 는 절대 지우지 않는다: 원본보다 모자라면 옆으로 치우고(archive.stale.*) 새로 묶는다.
#   되돌리기: tar -xzf archive.tgz
#   rc: 0 정리 완료(또는 이미 됨) · 1 오류(원본은 지우지 않았다) · 2 아직 안 끝난 반응 · 3 다른 정리가 진행 중
# =====================================================================
set -uo pipefail
export LC_ALL=C                 # find 와 tar 목록을 같은 순서로 정렬한다
JOB=${1:?job_id 필요}
RUN_DIR=${RUN_DIR:-/scratch/e1977a01/d1_run}
CONFIG=${D1P_CONFIG:-$RUN_DIR/config_run.yaml}
PY=${D1_PY:-python3}
SCRATCH=${SCRATCH_OVERRIDE:-$("$PY" -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['scratch'])")}
JD=$SCRATCH/jobs/$JOB
LOCK_STALE_S=${PACK_LOCK_STALE_S:-7200}
say() { echo "[pack $JOB] $*"; }

[ -d "$JD" ] || { say "폴더 없음: $JD"; exit 1; }
[ -f "$JD/.packed" ] && { say "이미 정리됨"; exit 0; }
if [ ! -f "$JD/.done_label" ] && ! compgen -G "$JD/.fail_*" > /dev/null; then
    say "아직 끝나지 않았다 — 손대지 않음"; exit 2
fi

# ---- 0. 잠금: 이 반응을 정리하는 프로세스는 하나뿐이다.
#      오래된 잠금(LOCK_STALE_S 이상)은 이름을 바꿔(원자적) 넘겨받는다 — 둘이 동시에 넘겨받을 수 없다.
LOCK=$JD/.packlock
lock_note() { echo "${PBS_JOBID:-pid$$} $(hostname -s 2>/dev/null || uname -n) $$ $(date +%s)" > "$LOCK/owner"; }
if mkdir "$LOCK" 2>/dev/null; then
    lock_note
else
    age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
    if [ "$age" -ge "$LOCK_STALE_S" ] && mv "$LOCK" "$LOCK.stale.$$" 2>/dev/null && mkdir "$LOCK" 2>/dev/null; then
        say "오래된 잠금 ${age}s 를 넘겨받음: $(cat "$LOCK.stale.$$/owner" 2>/dev/null)"; rm -rf "$LOCK.stale.$$"; lock_note
    else
        rm -rf "$LOCK.stale.$$" 2>/dev/null       # 이름은 바꿨는데 다른 프로세스가 먼저 새 잠금을 잡은 경우
        say "다른 정리가 진행 중 — 손대지 않음 ($(cat "$LOCK/owner" 2>/dev/null))"; exit 3
    fi
fi
trap 'rm -rf "$LOCK"' EXIT
[ -f "$JD/.packed" ] && { say "이미 정리됨"; exit 0; }     # 잠금을 기다리는 사이 다른 정리가 끝냈을 수 있다

# ---- 2. 독립 검사 (라벨이 있을 때만, 그리고 sp/ 가 아직 풀려 있을 때만)
if [ -f "$JD/.done_label" ] && [ ! -f "$JD/verify.json" ]; then
    if [ -d "$JD/sp" ]; then
        ( cd "$RUN_DIR" && "$PY" "${VERIFY_PY:-verify_job.py}" "$JD" > "$JD/verify.json.part" 2>"$JD/verify.err" )
        if [ -s "$JD/verify.json.part" ]; then
            mv "$JD/verify.json.part" "$JD/verify.json" || { say "verify.json 을 쓰지 못했다"; exit 1; }
            rm -f "$JD/verify.err"
            say "독립 검사: $(cd "$RUN_DIR" && "$PY" -c "import json,sys,verify_job as v; print(v.summary(json.load(open(sys.argv[1]))))" "$JD/verify.json")"
        else
            rm -f "$JD/verify.json.part"
            say "독립 검사 스크립트가 실패했다 — 묶지 않는다 (verify.err 참조)"; exit 1
        fi
    else
        say "sp/ 가 없다 (이미 묶였나?) — 독립 검사를 건너뛴다"
    fi
fi

# ---- 2b. TS 실패면 TS 트리의 ORCA 출력 점검 결과를 남긴다 (§10.2 engine_abnormal 판정용 — 묶은 뒤에는 트리가 없다)
if [ -f "$JD/.fail_ts" ] && [ ! -f "$JD/engine_scan.json" ]; then
    if [ -d "$JD/ts" ]; then
        if ( cd "$RUN_DIR" && "$PY" -c "import json,sys; import orca_parse as op; print(json.dumps(op.engine_scan(sys.argv[1])))" "$JD/ts" ) \
             > "$JD/engine_scan.json.part" 2>/dev/null && [ -s "$JD/engine_scan.json.part" ]; then
            mv "$JD/engine_scan.json.part" "$JD/engine_scan.json"
            say "TS 트리 ORCA 점검: $(cut -c1-120 "$JD/engine_scan.json")"
        else
            rm -f "$JD/engine_scan.json.part"; say "TS 트리 점검 실패 — 묶지 않는다"; exit 1
        fi
    fi
fi

# ---- 3. gbw 삭제
n_gbw=$(find "$JD" -name '*.gbw' -type f | wc -l)
find "$JD" -name '*.gbw' -type f -delete
[ "$n_gbw" -gt 0 ] && say "gbw $n_gbw 개 삭제"

# ---- 4. 묶기
cd "$JD" || exit 1
rm -f .archive.partial.*.tgz .archive.partial.tgz          # 끊긴 지난 시도의 조각 (진짜 압축은 이름이 다르다)
# 노드 로컬 작업 폴더(run_task.sh)의 흔적: ts/sp 링크는 지운다 (내용은 ts.tar · sp.tar 에 있다).
# 링크가 아직 살아 있고 tar 가 없으면(드묾) 먼저 링크를 따라가 tar 로 남긴다.
for st in ts sp; do
    if [ -L "$st" ]; then
        if [ -d "$st/" ] && [ ! -f "$st.tar" ]; then
            tar -chf ".$st.tar.part.$$" "$st" && mv ".$st.tar.part.$$" "$st.tar" || { rm -f ".$st.tar.part.$$"; say "$st 링크를 tar 로 남기지 못했다"; exit 1; }
        fi
        rm -f "$st"
    fi
done
# 맨 위의 점(.)으로 시작하는 폴더(.packlock 등)는 묶지 않는다. 노드 로컬 단계의 tar(ts.tar · sp.tar)는 함께 묶는다.
mapfile -t DIRS < <(find . -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | sort)
for f in ts.tar sp.tar; do [ -f "$f" ] && DIRS+=("$f"); done
list_disk() { find "${DIRS[@]}" \( -type f -o -type l \) | sort; }
list_arc()  { tar -tzf "$1" | grep -v '/$' | sed 's|^\./||' | sort; }
note_ok()   {   # $1 = 파일 수, $2 = 목록 md5
    printf '{"date": "%s", "n_files": %s, "listing_md5": "%s"}\n' "$(date -Is)" "$1" "$2" > .archive_ok.part \
        && mv .archive_ok.part .archive_ok
}

if [ "${#DIRS[@]}" -gt 0 ]; then
    if [ -f archive.tgz ] && [ ! -f .archive_ok ]; then
        # 압축은 있는데 검증 표시가 없다: (a) mv 와 검증 사이에서 끊김 (b) 예전 판에서 원본 삭제 중 끊김.
        # 원본에 남은 파일이 모두 압축 안에 있으면 그 압축은 완전하다. 하나라도 빠졌으면 옆으로 치운다.
        if gzip -t archive.tgz 2>/dev/null && arc=$(list_arc archive.tgz) && disk=$(list_disk); then
            extra=$(comm -23 <(echo "$disk") <(echo "$arc") | grep -c . || true)
            if [ "$extra" -eq 0 ]; then
                note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" \
                    || { say ".archive_ok 를 쓰지 못했다"; exit 1; }
                say "지난번 압축이 남은 원본을 모두 담고 있다 — 이어서 정리"
            else
                s="archive.stale.$(date +%s).tgz"; mv archive.tgz "$s" || { say "mv 실패"; exit 1; }
                say "지난번 압축에 원본 $extra 개가 없다 — $s 로 치우고 새로 묶는다"
            fi
        else
            s="archive.bad.$(date +%s).tgz"; mv archive.tgz "$s" || { say "mv 실패"; exit 1; }
            say "지난번 압축을 읽을 수 없다 — $s 로 치우고 새로 묶는다"
        fi
    fi
    if [ ! -f archive.tgz ]; then
        P=.archive.partial.$$.tgz
        tar -czf "$P" "${DIRS[@]}" || { rm -f "$P"; say "tar 실패"; exit 1; }
        gzip -t "$P" || { rm -f "$P"; say "새 압축이 깨졌다"; exit 1; }
        mv "$P" archive.tgz || { rm -f "$P"; say "mv 실패"; exit 1; }
        disk=$(list_disk); arc=$(list_arc archive.tgz) || { say "압축 목록을 읽지 못했다 — 원본을 지우지 않는다"; exit 1; }
        if [ "$disk" != "$arc" ]; then
            s="archive.mismatch.$(date +%s).tgz"; mv archive.tgz "$s"
            say "압축 목록이 원본과 다르다 — 원본을 지우지 않는다 ($s)"; exit 1
        fi
        note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" \
            || { say ".archive_ok 를 쓰지 못했다 — 원본을 지우지 않는다"; exit 1; }
    fi
    # 여기서는 반드시 .archive_ok 가 있다: 압축이 원본(의 남은 것)을 모두 담고 있음이 확인됐다
    [ -f .archive_ok ] || { say "내부 오류: .archive_ok 없음 — 원본을 지우지 않는다"; exit 1; }
    rm -rf "${DIRS[@]}" || { say "원본 삭제 실패 — 다음에 이어서"; exit 1; }
    say "묶음: 폴더·tar ${#DIRS[@]}개 (${DIRS[*]}) → archive.tgz ($(du -h archive.tgz | cut -f1))"
elif [ -f archive.tgz ] && [ ! -f .archive_ok ]; then
    # 폴더는 이미 없고 검증 표시도 없다: 예전 판이 검증 → 원본 삭제까지 마치고 .packed 직전에 끊긴 경우뿐이다
    gzip -t archive.tgz 2>/dev/null || { say "archive.tgz 를 읽을 수 없고 원본도 없다 — 손으로 볼 것"; exit 1; }
    arc=$(list_arc archive.tgz) || { say "압축 목록을 읽지 못했다"; exit 1; }
    note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" || exit 1
fi
nfiles=0; md5=""
if [ -f .archive_ok ]; then
    nfiles=$("$PY" -c "import json; print(json.load(open('.archive_ok'))['n_files'])" 2>/dev/null || echo 0)
    md5=$("$PY" -c "import json; print(json.load(open('.archive_ok'))['listing_md5'])" 2>/dev/null || echo "")
fi
printf '{"date": "%s", "n_files_packed": %s, "listing_md5": "%s", "n_gbw_deleted": %s, "archive": %s}\n' \
    "$(date -Is)" "$nfiles" "$md5" "$n_gbw" "$( [ -f archive.tgz ] && echo '"archive.tgz"' || echo null)" > .packed.part \
    && mv .packed.part .packed || { say ".packed 를 쓰지 못했다"; exit 1; }
rm -f .archive_ok
say "완료 — 남은 파일 $(find . -type f ! -path './.packlock/*' | wc -l) 개"
exit 0
