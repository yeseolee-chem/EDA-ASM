#!/bin/bash
# run_task.sh — 반응 한 건의 사슬을 돈다 (SPEC_D1_RUN §4.6, §6, §9.3).
#
#   bash run_task.sh <job_id> <manifest> [stages]
#   예: bash run_task.sh T00019 pilot_manifest.csv ts;stereo;ref;inputs;sp;label
#
# 종료 코드 (스펙: 원본 규칙 그대로)
#   0  마지막 단계까지 끝났거나, 과학적 실패(.fail_*)가 기록되어 더 갈 수 없음
#      (§9.3 재실행이 과학적 실패로 끝난 것도 여기 — 분류는 표시 파일이 정한다)
#   1  그 밖 (인프라 실패 등 — worker 가 failed 로 센다)
#   4  이미 거두어 간(harvest) 반응이거나, 정리된 반응인데 단계 표시가 빠졌다 — 아무것도 돌리지 않는다
#
# 노드 로컬 작업 폴더 (config run.local_trees, 기본 ts·sp — 2026-10-05 nodelocal_probe: TMPDIR = tmpfs 84.7 GB)
#   TS 단계의 autodE 트리(반응당 파일 400~800개)와 SP 단계의 ORCA 작업 폴더(도는 동안 임시 파일 포함 ~150개)를
#   노드 메모리($TMPDIR/d1loc/<job>/)에 두고 $JD/ts · $JD/sp 는 그곳을 가리키는 링크로 둔다. 저장소 코드는 그대로다
#   (run_ts.py 는 jd/"ts" 로 chdir 해서 autodE 를 돌리고, run_sp 는 jd/sp 로 cd 해서 ORCA 를 돌린다).
#   /scratch 에는 단계마다 tar 한 파일($JD/ts.tar · $JD/sp.tar)을 CKPT_S(10분)마다, 트리가 바뀌었을 때만 갱신한다.
#   단계가 끝나면: TS 트리는 ts.tar 로만 남기고(정리 때 archive.tgz 에 들어감), SP 결과는 /scratch 의 진짜 폴더로
#   되돌린다 (label 단계와 독립 검사가 읽는다). 잡이 잘리면 다음 시도가 tar 에서 되살려 이어 간다.
#
# ※ 저장소에 검증된 D1_build/validation/run_task.sh 가 있으면 그것을 사본으로 가져와
#   stages 목록에 stereo 를 추가하는 편이 낫다. 이 파일은 그 사본을 만들 수 없는 환경에서
#   스펙만 보고 쓴 동작 동등물이다. 과학 코드는 전부 저장소 것을 호출한다.
set -uo pipefail

JOB="${1:?job_id 필요}"
MANIFEST="${2:?manifest 경로 필요}"
STAGES="${3:-ts;stereo;ref;inputs;sp;label}"

RUN_DIR="${RUN_DIR:-$(cd "$(dirname "$0")" && pwd)}"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
# 시스템 python3(3.6.8)에는 pyyaml 이 없다. venv 파이썬을 쓴다.
PY="${D1_PY:-python}"
command -v "$PY" >/dev/null || PY=python3
REPO="${REPO_ROOT:-$("$PY" -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['repo_root'])")}"
SCRATCH="${SCRATCH_DIR:-$("$PY" -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['scratch'])")}"
if [ -z "$REPO" ] || [ -z "$SCRATCH" ]; then
    echo "config 를 못 읽었다 ($CONFIG). D1_PY=$PY 에 pyyaml 이 있는지 볼 것." >&2
    exit 3
fi
LOCAL_TREES="${LOCAL_TREES-$("$PY" -c "import yaml;r=(yaml.safe_load(open('$CONFIG')).get('run') or {});print(' '.join(r.get('local_trees') or []))")}"
CKPT_S="${CKPT_S:-600}"
# 노드 로컬 폴더: PBS 의 $TMPDIR (누리온: tmpfs). 쓸 수 없으면 /scratch 로 몰래 돌리지 않고 멈춘다 —
# 동시 진행 수(cycle 계획 · worker 의 파일 문턱)가 반응당 /scratch 파일 ~70개를 전제로 정해져 있다.
LOCAL_BASE="${TMPDIR:-/tmp}"
if [ -n "${LOCAL_TREES// /}" ]; then
    if ! { [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] && mkdir -p "$LOCAL_BASE/d1loc" 2>/dev/null; }; then
        echo "노드 로컬 폴더를 쓸 수 없다: $LOCAL_BASE (config run.local_trees=$LOCAL_TREES) — 돌리지 않는다" >&2
        exit 3
    fi
fi
PILOT="$REPO/D1_build/d1_autode_pilot"
# pilot_env.sh 는 PILOT_DIR 이 없으면 source 즉시 죽는다 (`${PILOT_DIR:?}`).
export PILOT_DIR="${PILOT_DIR:-$PILOT}"
JD="$SCRATCH/jobs/$JOB"
# 거두어 간 반응(폴더가 outbox 로 옮겨지고 지워짐)을 다시 돌리면 autodE 를 처음부터 한 번 더 돌리게 된다 (§2 위반).
# worker 가 후보에서 이미 빼지만, 두 번째 안전장치로 여기서도 막는다. 목록은 main_submit.sh cycle 이 쓴다.
if [ -n "${Q:-}" ] && [ -f "$Q/harvested.list" ] && grep -qxF "$JOB" "$Q/harvested.list"; then
    echo "[$JOB] 이미 거두어 간 반응이다 ($Q/harvested.list) — 아무것도 돌리지 않는다" >&2
    exit 4
fi
mkdir -p "$JD"

export D1P_CONFIG="$CONFIG"
export D1P_MANIFEST="$MANIFEST"
export AUTODE_LOG_LEVEL="${AUTODE_LOG_LEVEL:-WARNING}"

log() { echo "[$(date +%H:%M:%S)] $JOB $*"; }

# ── 단계 한 개 실행 ──────────────────────────────────────────────────
# 환경은 run_env.sh 가 만든다 (SPEC_D1_FIX1 §3): 저장소 pilot_env.sh 를 source 한 뒤 run_stage(시도 기록 attempts.tsv)와
# run_sp(조각 단독 4개 → EDA 순서)만 다시 정의한다. s0_host.sh 도 같은 파일을 쓴다.
# 없으면 run_stage 가 정의되지 않아 모든 단계가 rc=127 로 조용히 깨진다. 먼저 막는다.
RUN_ENV="${RUN_ENV:-$RUN_DIR/run_env.sh}"
if [ ! -f "$RUN_ENV" ]; then
    echo "run_env.sh 가 없다: $RUN_ENV" >&2
    echo "  저장소 $REPO 의 D1_build/d1_autode_pilot 내용을 확인할 것:" >&2
    ls "$PILOT" 2>&1 | sed 's/^/    /' >&2
    exit 3
fi
# shellcheck disable=SC1090
source "$RUN_ENV"
for fn in run_stage run_sp; do
    declare -F "$fn" >/dev/null || { echo "$RUN_ENV 가 $fn 을 정의하지 않는다" >&2; exit 3; }
done
# 코어 수 검사 (SPEC_D1_FIX1 §2): 사슬을 시작하기 전에. 다르면 표식을 남기지 않고 종료 코드 1.
# (스펙의 cfgget cpus_per_task 와 같은 값을 config 에서 읽는다)
CPT=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['cpus_per_task'])" 2>/dev/null)
[ "${SLURM_CPUS_PER_TASK:-0}" -eq "${CPT:-x}" ] 2>/dev/null || { echo "cores mismatch: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"; exit 1; }

# pilot_env.sh 는 OMPI_MCA_btl=self,vader,tcp 로 못 박는다. 이 노드의 vader 는
# libxpmem.so.0 이 없어 열리지 않고, 요구된 컴포넌트가 안 열리면 ORCA 병렬이 죽는다.
# nurion/mpi_solve.pbs 가 되는 조합을 찾아 적어 두면 여기서 덮어쓴다.
if [ -f "$RUN_DIR/nurion/mpi_btl.txt" ]; then
    # shellcheck disable=SC1091
    . "$RUN_DIR/nurion/mpi_btl.txt"
    # 빈 값은 "지정하지 않는다" 는 뜻이다 (OpenMPI 가 스스로 고르게 둔다).
    if [ -z "${OMPI_MCA_btl:-}" ]; then unset OMPI_MCA_btl; else export OMPI_MCA_btl; fi
    # op/avx 는 KNL 에서 AVX-512BW 명령을 내 SIGILL 을 일으킬 수 있다 (mpi_solve.pbs 참조).
    [ -n "${OMPI_MCA_op:-}" ] && export OMPI_MCA_op
    [ -n "${EXTRA_LD:-}" ] && export LD_LIBRARY_PATH="$EXTRA_LD:${LD_LIBRARY_PATH:-}"
    export OMPI_MCA_btl_base_warn_component_unused=0
fi

stage_cmd() {
    case "$1" in
        ts)     echo "python $PILOT/run_ts.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        stereo) echo "python $RUN_DIR/stereo_check.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        ref)    echo "python $PILOT/make_reference.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        inputs) echo "python $PILOT/build_sp_inputs.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        sp)     echo "RUN_SP" ;;
        label)  echo "python $PILOT/assemble.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        *)      echo "" ;;
    esac
}

# §9.3 인프라 실패 판정 (ts, ref): .fail_<stage> 가 'autodE exception' 으로 시작하고,
# 그 단계 폴더(재귀)의 *_orca.out 중 autodE 정상 종료 규칙(_orca_ok)을 통과하지 못한 파일이 있으며,
# 그 파일이나 autode.log 에 'error termination' 이 있을 때만. 판정은 orca_parse.infra_evidence
# (저장소 validation_report._orca_ok 를 그대로 옮긴 것; 파일럿 ORCA 출력 99개로 원본과 대조함).
# sp 는 이 판정 없이 1회 다시 돌린다 (run_sp 는 비정상 출력만 다시 돌리는 멱등 함수).
is_infra_failure() {
    local st="$1" f="$JD/.fail_$st"
    [ -f "$f" ] || return 1
    case "$st" in
        sp) return 0 ;;
        ts|ref) ;;
        *) return 1 ;;
    esac
    grep -q '^autodE exception' "$f" || return 1
    "$PY" "$RUN_DIR/orca_parse.py" --infra "$JD/$st" >/dev/null 2>&1
}

# §9.3 재실행이 끝난 뒤의 종료 코드: 성공 0 · 과학적 실패로 끝남 10 · 또 인프라 실패 11
after_retry() {
    local st="$1"
    [ -f "$JD/.done_$st" ] && { log "$st 재실행 성공"; return 0; }
    if [ -f "$JD/.fail_$st" ] && [ "$st" != sp ] && ! grep -q '^autodE exception' "$JD/.fail_$st"; then
        log "$st 재실행이 과학적 실패로 끝남: $(head -c 160 "$JD/.fail_$st")"; return 10
    fi
    log "$st 재실행도 실패 (infra_fail)"; return 11
}

retry_once() {   # §9.3: .fail_<st> → .retry1_<st>, 기록, 1회 다시
    local st="$1" cmd="$2"
    log "$st: 인프라 실패로 판정 — 1회 재실행"
    mv "$JD/.fail_$st" "$JD/.retry1_$st" || { log "$st: .fail 이름을 바꾸지 못했다"; return 11; }
    {   echo "$(date -Is) $JOB $st"
        echo "  사유: $(head -c 300 "$JD/.retry1_$st")"
        echo "  노드: $(uname -n)"
        echo "  조치: §9.3 1회 재실행 ($( [ "$st" = sp ] && echo '비정상 출력만 다시' || echo 'autodE checkpoint 에서 이어 감'))"
    } >> "${RETRIES_LOG:-$RUN_DIR/RETRIES.md}"
    if [ "$cmd" = "RUN_SP" ]; then timed_sp; else run_stage "$JOB" "$st" $cmd; fi
    after_retry "$st"
}

# sp 도 run_stage 로 부른다 (SPEC_D1_FIX1 §3): 다른 단계와 같은 코드가 attempts.tsv · timing.tsv 에 sp 행을 쓴다.
# 예전에는 run_sp 를 run_stage 밖에서 불러 timing.tsv 에 sp 행이 없었다.
timed_sp() {
    local rc
    run_stage "$JOB" sp run_sp "$JOB"; rc=$?
    # 노드 로컬이면 run_sp 의 표시가 $LOC 에 있다. 성공이면 결과를 /scratch 로 다 옮긴 뒤에만 .done_sp 를 옮긴다
    # (표시만 있고 결과가 노드 메모리에만 있는 상태로 잡이 끊기면 다음 시도가 SP 를 건너뛰고 label 이 깨진다).
    if [ -n "$LOC" ] && [ -f "$LOC/.done_sp" ]; then
        local_stop_loop                                     # SP 는 끝났다 — 체크포인트가 되돌리기와 겹치지 않게
        sp_materialize || { log "sp: 결과를 /scratch 로 되돌리지 못해 완료로 적지 않는다"; rm -f "$LOC/.done_sp"; return 1; }
    fi
    sp_markers
    return $rc
}

retry_ok() {   # 재실행 대상인가: 설정이 켜져 있고, 아직 재실행하지 않았고, §9.3 판정이 인프라
    [ "${RETRY_INFRA_ONCE:-1}" = 1 ] && [ ! -f "$JD/.retry1_$1" ] && is_infra_failure "$1"
}

# ── 노드 로컬 작업 폴더 ──────────────────────────────────────────────
LOC=""; CKPT_PID=""
use_local() {   # $1 단계 — 설정(run.local_trees)에 있는 단계만. 노드 로컬 폴더는 시작할 때 이미 확인했다.
    case " $LOCAL_TREES " in *" $1 "*) return 0 ;; esac
    return 1
}
ckpt_now() {    # $1 단계 → 노드 로컬 트리를 $JD/<단계>.tar 로 (원자적 이름 바꾸기). tar rc 1(읽는 동안 바뀐 파일)은 괜찮다
    local st=$1 rc part="$JD/.$1.tar.part.$BASHPID"   # 체크포인트 루프(서브셸)와 마지막 체크포인트가 같은 파일에 쓰지 않게
    local ex=()
    [ "$st" = sp ] && ex=(--exclude='*.tmp' --exclude='*.tmp.*' --exclude='*.densities*' --exclude='*.gbw')
    tar -C "$LOC" -cf "$part" ${ex[@]+"${ex[@]}"} "$st" 2>>"$LOC/.ckpt.err"; rc=$?   # (bash 4.2: 빈 배열 + set -u)
    if [ $rc -le 1 ] && [ -s "$part" ] && mv "$part" "$JD/$st.tar"; then touch "$LOC/.ckpt_$st"; return 0; fi
    rm -f "$part"; log "$st: 체크포인트 실패 (tar rc=$rc)"; return 1
}
ckpt_loop() {   # 단계가 도는 동안 CKPT_S 마다, 트리가 바뀌었을 때만
    local st=$1
    while sleep "$CKPT_S"; do
        [ -n "$(find "$LOC/$st/" -newer "$LOC/.ckpt_$st" -print -quit 2>/dev/null)" ] && ckpt_now "$st"
    done
}
local_begin() { # $1 단계: 노드 로컬 트리를 준비하고 $JD/<단계> 를 그곳을 가리키는 링크로 만든다
    local st=$1 tarf="$JD/$1.tar" part
    LOC="$LOCAL_BASE/d1loc/$JOB"; mkdir -p "$LOC" || return 1
    if [ -L "$JD/$st" ]; then
        if [ "$(readlink "$JD/$st")" = "$LOC/$st" ] && [ -d "$LOC/$st" ]; then
            :                                                    # 같은 잡에서 다시 (§9.3 재실행 등)
        else
            rm -f "$JD/$st"                                      # 다른 노드 · 지난 세대가 남긴 링크
        fi
    fi
    if [ ! -L "$JD/$st" ]; then
        rm -rf "${LOC:?}/$st"
        if [ -d "$JD/$st" ]; then
            # /scratch 의 진짜 폴더 (예전 방식으로 돌던 TS · inputs 단계가 쓴 SP 입력): 먼저 tar 로 남긴 뒤 옮긴다
            part="$JD/.$st.tar.part.$$"
            tar -C "$JD" -cf "$part" "$st" && mv "$part" "$tarf" || { rm -f "$part"; log "$st: /scratch 폴더를 tar 로 남기지 못했다"; return 1; }
            tar -C "$LOC" -xf "$tarf" || { log "$st: tar 를 노드에 풀지 못했다"; return 1; }
            rm -rf "${JD:?}/$st" || return 1
            log "$st: /scratch 폴더를 노드 로컬로 옮김 ($(tar -tf "$tarf" | wc -l) 항목)"
        elif [ -f "$tarf" ]; then
            tar -C "$LOC" -xf "$tarf" || { log "$st: 체크포인트 $tarf 를 풀지 못했다"; return 1; }
            log "$st: 체크포인트에서 이어 감 ($(tar -tf "$tarf" | wc -l) 항목)"
        else
            mkdir -p "$LOC/$st" || return 1
        fi
        [ -d "$LOC/$st" ] || mkdir -p "$LOC/$st" || return 1
        ln -s "$LOC/$st" "$JD/$st" || { log "$st: 링크를 만들지 못했다"; return 1; }
    fi
    touch "$LOC/.ckpt_$st"
    ckpt_loop "$st" & CKPT_PID=$!
    return 0
}
local_stop_loop() { [ -n "$CKPT_PID" ] && { kill "$CKPT_PID" 2>/dev/null; wait "$CKPT_PID" 2>/dev/null; CKPT_PID=""; }; return 0; }
local_end() {   # $1 단계: 마지막 체크포인트 → (TS) tar 만 남김 · (SP) /scratch 의 진짜 폴더로 되돌림
    local st=$1
    local_stop_loop
    [ -L "$JD/$st" ] && [ -d "$LOC/$st" ] || return 0
    ckpt_now "$st" || return 1
    rm -f "$JD/.$st.tar.part."*                            # 멈춘 루프가 남긴 조각 (그 tar 가 아직 쓰고 있어도 지워도 된다)
    if [ "$st" = ts ]; then
        # TS 실패면 §10.2 engine_abnormal 판정용 ORCA 점검을 트리가 있을 때 남긴다 (정리 때는 트리가 없다)
        if [ -f "$JD/.fail_ts" ] && [ ! -f "$JD/engine_scan.json" ]; then
            ( cd "$RUN_DIR" && "$PY" -c "import json,sys; import orca_parse as op; print(json.dumps(op.engine_scan(sys.argv[1])))" "$LOC/ts" ) \
                > "$JD/engine_scan.json.part" 2>/dev/null && [ -s "$JD/engine_scan.json.part" ] \
                && mv "$JD/engine_scan.json.part" "$JD/engine_scan.json" || rm -f "$JD/engine_scan.json.part"
        fi
        rm -f "$JD/ts" && rm -rf "${LOC:?}/ts"
    else
        sp_materialize || return 1
        sp_markers || return 1
    fi
    return 0
}
sp_materialize() {   # 노드 로컬 SP 폴더 → /scratch 의 진짜 $JD/sp (임시 파일은 뺀다). 노드 쪽 폴더와 sp.tar 는 지운다
    [ -L "$JD/sp" ] && [ -d "$LOC/sp" ] || return 0
    rm -rf "$JD/.sp.new"; mkdir -p "$JD/.sp.new" || return 1
    ( tar -C "$LOC/sp" -cf - --exclude='*.tmp' --exclude='*.tmp.*' --exclude='*.densities*' . | tar -C "$JD/.sp.new" -xf - ) \
        || { log "sp: 결과를 /scratch 로 되돌리지 못했다"; rm -rf "$JD/.sp.new"; return 1; }
    rm -f "$JD/sp" && mv "$JD/.sp.new" "$JD/sp" || return 1
    rm -f "$JD/sp.tar"; rm -rf "${LOC:?}/sp"
    log "sp: 결과를 /scratch 로 되돌림 ($(find "$JD/sp" -type f | wc -l) 파일)"
}
sp_markers() {       # run_sp 는 표시를 ../.done_sp 로 쓴다 → 노드 로컬이면 $LOC 에 생긴다. $JD 로 옮긴다.
    local m
    for m in .fail_sp .done_sp; do
        [ -n "$LOC" ] && [ -f "$LOC/$m" ] && { mv -f "$LOC/$m" "$JD/$m" || return 1; }
    done
    return 0
}

run_one() {
    local st="$1" rc
    [ -f "$JD/.done_$st" ] && { log "$st: 이미 완료"; return 0; }
    if use_local "$st" && [ ! -f "$JD/.packed" ] && [ ! -f "$JD/archive.tgz" ]; then
        if ! local_begin "$st"; then
            local_stop_loop; log "$st: 노드 로컬 작업 폴더를 준비하지 못했다"; return 12
        fi
        run_one_inner "$st"; rc=$?
        if ! local_end "$st"; then
            log "$st: 노드 로컬 작업 폴더를 /scratch 로 정리하지 못했다"; [ "$rc" -eq 0 ] && rc=12
        fi
        return $rc
    fi
    run_one_inner "$st"
}

run_one_inner() {
    local st="$1" cmd
    [ -f "$JD/.done_$st" ] && { log "$st: 이미 완료"; return 0; }
    cmd="$(stage_cmd "$st")"
    [ -n "$cmd" ] || { log "$st: 알 수 없는 단계"; return 2; }
    if [ -f "$JD/.fail_$st" ]; then
        # 앞선 실행이 실패를 쓰고 §9.3 판정 전에 끊겼을 수 있다 → 다시 들어와도 같은 판정을 한다
        if retry_ok "$st"; then retry_once "$st" "$cmd"; return $?; fi
        if [ -f "$JD/.retry1_$st" ]; then
            log "$st: 이미 재실행했고 실패 기록이 있다"; after_retry "$st"; return $?
        fi
        log "$st: 이미 실패 기록 — 중단"; return 10
    fi
    # 정리(pack)까지 끝난 반응인데 이 단계 표시가 없다: 하위 폴더가 묶여 지워졌으므로 여기서 돌리면
    # autodE 를 처음부터 다시 돌리게 된다. 아무것도 하지 않고 사람에게 넘긴다.
    if [ -f "$JD/.packed" ] || [ -f "$JD/archive.tgz" ]; then
        log "$st: 정리된 반응인데 단계 표시가 없다 — 돌리지 않는다 (손으로 볼 것)"; return 4
    fi
    export AUTODE_LOG_FILE="$JD/$st/autode.log"; mkdir -p "$JD/$st"
    log "$st 시작"
    if [ "$cmd" = "RUN_SP" ]; then
        timed_sp; rc=$?
    else
        run_stage "$JOB" "$st" $cmd ; rc=$?
    fi
    if [ -f "$JD/.done_$st" ]; then log "$st 완료"; return 0; fi
    if [ -f "$JD/.fail_$st" ]; then
        if retry_ok "$st"; then retry_once "$st" "$cmd"; return $?; fi
        # 재실행 도중 끊겨 다시 들어온 경우: 이번 실패가 곧 재실행의 결과다
        if [ -f "$JD/.retry1_$st" ]; then after_retry "$st"; return $?; fi
        log "$st 실패(과학적): $(head -c 160 "$JD/.fail_$st")"; return 10
    fi
    log "$st: done/fail 표시가 없다 (rc=$rc) — pipeline 오류"; return 12
}

# ── 사슬 ─────────────────────────────────────────────────────────────
IFS=';' read -r -a LIST <<< "$STAGES"
for st in "${LIST[@]}"; do
    run_one "$st"; rc=$?
    case $rc in
        0)  ;;                                  # 다음 단계로
        10) exit 0 ;;                           # 과학적 실패 — 정상 종료로 센다
        4)  exit 4 ;;                           # 정리된 반응인데 표시가 빠짐 — 돌리지 않음
        *)  exit 1 ;;                           # 인프라/파이프라인 실패
    esac
done
log "사슬 완료"
exit 0
