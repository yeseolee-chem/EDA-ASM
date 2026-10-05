#!/bin/bash
# =====================================================================
# worker_pool.sh — D1 본실험 작업 풀 (SPEC_D1_RUN §9.2), 누리온 PBS 판 · 세대 방식.
#
#   PBS 잡 하나 = KNL 노드 하나(68코어). 그 안에 SLOTS 개의 칸이 각자 작업 풀을 돈다.
#   칸 하나 = 반응 하나, 반응당 코어 NC (→ SLURM_CPUS_PER_TASK → autodE n_cores).
#   직접 부르지 않는다. nurion/worker.pbs 가 부르고, worker.pbs 는 main_submit.sh 가 제출한다.
#
# 세대 방식 (2026-10-05 사용자 결정 — §9.2 "이어 가기"를 대신한다)
#   - worker 는 아무것도 제출하지 않는다. 한 세대(벽시계 48시간)의 잡이 모두 끝나면 사용자가 로그인
#     노드에서 main_submit.sh cycle 을 친다: 지난 세대 정리 → 끝난 반응 거두기(outbox) → 미완료분만 다시 제출.
#   - 48시간에 잘린 반응은 claim 이 남는다. cycle 이 시도 기록(attempts)에 적고 claim 을 지운다.
#     다음 세대가 그 반응을 다시 잡으면 autodE 가 끝난 계산을 건너뛰고 이어 간다.
#
# 검증된 원본: D1_build/validation/worker.sh (UBAI 검증, SLURM, 잡당 작업 1개)
#   claim_is_stale · try_claim · heartbeat 은 원본 그대로. 바뀐 것은 아래뿐이다.
#   - heartbeat: 칸(서브셸)이 죽으면 스스로 멈춘다 (칸이 죽은 뒤 홀로 남은 하트비트가 owner 를 계속 새로 고쳐
#     claim 이 영영 stale 이 되지 않는 일을 막는다). 진척(.progress)도 PROGRESS_EVERY_S 마다 적는다.
#   - squeue → qstat (PBS). 살아 있는 잡 목록에 자기 잡이 있어야 목록을 믿는 규칙도 그대로.
#   - 잡당 칸 SLOTS 개. owner 파일에 "잡ID 칸번호 노드 시각" (원본과 같은 열 순서).
#   - 후보는 done/failed/parked/claims 목록과 harvested.list 를 한 번씩 읽어 거른다.
#     새 claim 단계에서는 이미 누가 잡은 작업을 건드리지 않는다 (메타데이터 폭주 방지).
#   - 세대 안에서 worker 가 죽으면(노드 고장 · qdel) 하트비트(workers/<잡>.alive)가 끊긴다. 그때만
#     "인계 단계"가 그 worker 의 claim 을 넘겨받는다. 인계는 문턱보다 먼저 한다 — 죽은 claim 이
#     상한을 채워 전체가 멈추는 것을 막는다 (인계는 진행 중 반응 수를 늘리지 않는다).
#   - 새 claim 의 문턱: (1) claim 수 < max_inflight
#                       (2) /scratch 파일 수: 지금 사용량 + (진행 중 반응 + 1) × 한 반응이 더 늘 수 있는 몫
#                           < 한도 × QUOTA_FILES_FRAC.  용량도 같은 식 (한도 × QUOTA_KB_FRAC).
#                           'all' 세대(max_inflight = 10^6)는 계획이 모든 반응의 몫을 잡아 두었으므로 지금 사용량 + 몫 하나만 본다.
#     D0 캠페인은 동시 5,200건이 파일 100만 개 한도에 걸려 EDQUOT 으로 죽었다.
#   - 끝난 작업(rc=0)은 pack_job.sh 로 검사·정리(gbw 삭제, 나머지 묶기)한 뒤 done 으로 적는다.
#   - 중간 점검(§9.4): 끝난 작업이 300건, 그 뒤 2,000건마다 aggregate_run.py --interim.
#     점검이 실패하면 done 으로 적지 않고 다음에 다시 한다 (같은 점검이 3번 실패하면 STOP).
#   - long 풀 (POOL=long, long 큐 120시간): TASKS = $Q/long/tasks.csv (가장 큰 분자 + parked). normal 풀은 그 목록
#     ($Q/long.list)과 parked 를 건너뛴다. 두 풀이 같은 반응을 잡을 수 없다 (claim 이 같다).
#   - STOP: 새 작업을 잡지 않는다. STOP_NOW: 도는 계산까지 멈추고 내려온다 (claim 은 남긴다 → 다음 세대).
#   - 차단기: 칸 하나가 연속 3건 rc≠0 이면 그 칸은 멈춘다. 노드에서 rc≠0 이 3건이면 노드를 멈춘다.
#     전체 failed 가 50건 이상이고 끝난 것의 20% 를 넘으면 $Q/STOP (자원 보호용).
#   - 로그는 $Q/log/worker.<잡번호>.log 에 바로 쓴다 (PBS 는 stdout 을 잡이 끝날 때만 옮긴다).
# =====================================================================
set -uo pipefail

RUN_DIR=${RUN_DIR:-/scratch/e1977a01/d1_run}
CONFIG=${CONFIG:-$RUN_DIR/config_run.yaml}
MANIFEST=${MANIFEST:-$RUN_DIR/d1_manifest.csv}
TASKS=${TASKS:-$RUN_DIR/tasks.csv}
SLOTS=${SLOTS:-16}
NC=${NC:-4}
WALL_H=${WALL_H:-48}
GEN=${GEN:-0}                            # 세대 번호 (cycle 이 준다)
POOL=${POOL:-normal}                     # normal (normal 큐, 세대 방식) · long (long 큐 120시간, long 목록만)
SIZE_MIN=${SIZE_MIN:-0}                  # 이 잡이 맡을 n_heavy 범위 (cycle 이 크기별로 나눠 준다)
SIZE_MAX=${SIZE_MAX:-999}
RUN_TASK=${RUN_TASK:-$RUN_DIR/run_task.sh}
PACK=${PACK:-$RUN_DIR/pack_job.sh}
QSTAT=${QSTAT:-qstat}                    # 시험에서는 가짜로 바꾼다
LFS=${LFS:-lfs}
PYBIN=${D1_PY:-python3}

cfgget() { "$PYBIN" -c "import yaml,sys; c=yaml.safe_load(open('$CONFIG')); v=c$1; print(v if v is not None else '')"; }
SCRATCH=${SCRATCH_OVERRIDE:-$(cfgget "['scratch']")}
[ -n "$SCRATCH" ] || { echo "config 에서 scratch 를 못 읽었다"; exit 2; }
# 모든 하위 프로세스(run_task.sh, pack_job.sh, aggregate_run.py)가 **같은** 반응 폴더를 보게 명시적으로 넘긴다.
export D1P_CONFIG="$CONFIG" SCRATCH_OVERRIDE="$SCRATCH" SCRATCH_DIR="$SCRATCH"
RESULTS_DIR=${RESULTS_DIR:-$RUN_DIR/results}
export Q=${Q:-$SCRATCH/queue}
mkdir -p "$Q/claims" "$Q/done" "$Q/failed" "$Q/log" "$Q/interim" "$Q/pack_failed" "$Q/attempts" \
         "$Q/parked" "$Q/workers" || exit 2

JOB_ID=${PBS_JOBID:-manual-$$}
JOB_NUM=${JOB_ID%%.*}                     # qstat 표기(24038698.pbs)와 환경변수 표기가 달라도 숫자로 비교
exec >> "$Q/log/worker.$JOB_NUM.log" 2>&1
TMPW=${TMPDIR:-/tmp}/d1w.$JOB_NUM        # 칸별 임시 파일은 노드 로컬에 둔다 (/scratch 파일 수 절약)
mkdir -p "$TMPW" || exit 2
ME=${USER:-$(id -un)}
NODE=$(hostname -s 2>/dev/null || uname -n)
JOB_START=$(date +%s)
WALL_S=$(( WALL_H * 3600 ))
DEADLINE=$(( JOB_START + WALL_S ))
SAFETY_H=${SAFETY_H:-$(cfgget "['run']['worker_safety_h']")}
SAFETY_S=$(awk -v h="${SAFETY_H:-2}" 'BEGIN{printf "%d", h*3600}')
HEARTBEAT_S=${HEARTBEAT_S:-120}          # 원본 값
STALE_AGE_S=${STALE_AGE_S:-900}          # 원본 값
EMPTY_OWNER_AGE_S=${EMPTY_OWNER_AGE_S:-$((6*3600))}
MARKER_AGE_S=${MARKER_AGE_S:-7200}
QUOTA_FILES_FRAC=${QUOTA_FILES_FRAC:-0.85}
QUOTA_KB_FRAC=${QUOTA_KB_FRAC:-0.85}
ROW_GROWTH_FILES=${ROW_GROWTH_FILES:-$(cfgget "['run'].get('row_growth_files', 1300)")}   # 한 반응이 더 늘 수 있는 파일 수
QUOTA_WAIT_S=${QUOTA_WAIT_S:-600}
QUOTA_CACHE_S=${QUOTA_CACHE_S:-300}     # lfs quota 를 다시 읽는 간격 (칸마다)
IDLE_WAIT_S=${IDLE_WAIT_S:-600}          # 잡을 것이 없을 때 다시 볼 간격
IDLE_TRIES=${IDLE_TRIES:-$(( (STALE_AGE_S + 120 + IDLE_WAIT_S - 1) / IDLE_WAIT_S ))}   # 노드 전체가 한가할 때 더 기다리는 횟수
PROGRESS_EVERY_S=${PROGRESS_EVERY_S:-600}    # 반응 폴더의 진척(.progress)을 적는 간격
WATCH_S=${WATCH_S:-120}                 # 하트비트(workers/<잡>.alive) · 노드 상태 기록 간격
INTERIM_FIRST=${INTERIM_FIRST:-300}; INTERIM_EVERY=${INTERIM_EVERY:-2000}    # §9.4
SPEED=${SPEED:-1}                       # 이 노드의 속도 (KNL = 1, SKL ≈ 5.5 — config run.skl_pool.speed)
PRED_MARGIN=${PRED_MARGIN:-$(cfgget "['run'].get('pred_margin', 1.3)")}   # pred_h / SPEED × 이 값이 남은 시간보다 길면 잡지 않는다
INTERIM_EARLY=${INTERIM_EARLY:-10}      # SPEC_D1_FIX1 §8: 끝난 작업 10건에서 초기 점검 한 번 (0 이면 하지 않는다)
INTERIM_LOCK_STALE_S=${INTERIM_LOCK_STALE_S:-10800}
INTERIM_WAIT_S=${INTERIM_WAIT_S:-900}; INTERIM_POLL_S=${INTERIM_POLL_S:-20}
KILL_GRACE_S=${KILL_GRACE_S:-60}

log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- 원본 v5 함수 (squeue → qstat)
alive_jobs() {   # 내 잡 번호 목록 (상태 무관: Q R H E … 모두 살아 있는 것으로 본다)
    "$QSTAT" -u "$ME" 2>/dev/null | awk '$1 ~ /^[0-9]+/ {sub(/\..*/, "", $1); sub(/\[.*/, "", $1); print $1}'
}
claim_is_stale() {
    local c=$1 own=$2 ref age alive
    ref="$c/owner"; [ -f "$ref" ] || ref="$c"
    age=$(( $(date +%s) - $(stat -c %Y "$ref" 2>/dev/null || date +%s) ))
    [ "$age" -ge "$STALE_AGE_S" ] || return 1
    [ -n "$own" ] || [ "$age" -ge "$EMPTY_OWNER_AGE_S" ] || return 1
    alive=$(alive_jobs) || return 1
    echo "$alive" | grep -qxF "$JOB_NUM" || return 1          # 목록에 내가 없으면 목록을 믿지 않는다
    if [ -n "$own" ] && echo "$alive" | grep -qxF "${own%%.*}"; then return 1; fi
    return 0
}
try_claim() {    # 성공하면 0. 남이 버린 claim 을 넘겨받았으면 TOOK_OVER="<옛 owner> <옛 하트비트 시각>"
    local c=$1 own mt m omt
    TOOK_OVER=""
    mkdir "$c" 2>/dev/null && return 0
    [ -d "$c" ] || return 1
    own=$(awk '{print $1}' "$c/owner" 2>/dev/null)
    mt=$(stat -c %Y "$c" 2>/dev/null) || return 1
    omt=$(stat -c %Y "$c/owner" 2>/dev/null || echo "$mt")
    claim_is_stale "$c" "$own" || return 1
    m="$c.takeover.${own:-none}.$mt"
    if ! mkdir "$m" 2>/dev/null; then
        if [ $(( $(date +%s) - $(stat -c %Y "$m" 2>/dev/null || date +%s) )) -ge $MARKER_AGE_S ]; then
            rmdir "$m" 2>/dev/null
        fi
        return 1
    fi
    if [ "$(awk '{print $1}' "$c/owner" 2>/dev/null)" != "$own" ] || \
       [ "$(stat -c %Y "$c" 2>/dev/null)" != "$mt" ]; then
        rmdir "$m" 2>/dev/null; return 1
    fi
    log "  stale claim 인계: $(basename "$c") (owner ${own:-none})"
    if ! rm -rf "$c" || ! mkdir "$c" 2>/dev/null; then
        rmdir "$m" 2>/dev/null; return 1
    fi
    TOOK_OVER="${own:-none} $omt"
}
heartbeat() {    # $1 = claim 폴더, $2 = 반응 폴더 (진척을 PROGRESS_EVERY_S 마다 적는다), $3 = 이 claim 을 쥔 칸의 PID
    local sp= n=0 every=$(( PROGRESS_EVERY_S / HEARTBEAT_S ))
    [ "$every" -ge 1 ] || every=1
    trap '[ -n "$sp" ] && kill $sp 2>/dev/null; exit 0' TERM
    while :; do
        sleep "$HEARTBEAT_S" & sp=$!
        wait $sp
        # 칸이 죽었으면 하트비트도 멈춘다 — 주인 잃은 claim 이 '살아 있는' 것처럼 남아 아무도 못 넘겨받는 일을 막는다
        [ -n "${3:-}" ] && ! kill -0 "$3" 2>/dev/null && exit 0
        touch -c "$1/owner" 2>/dev/null
        n=$((n+1)); [ $((n % every)) -eq 0 ] && progress_note "$2"
    done
}
# ---------------------------------------------------------------- 원본 함수 끝

# 반응의 진척 = 끝난 계산의 개수 (시각이 아니라 개수로 센다: SP 의 ORCA 는 도는 동안 .out 을 계속 고쳐 쓴다).
#   끝난 단계 × 100000 + TS·ref 트리의 *.out (autodE 는 끝난 계산의 출력만 트리로 옮긴다; ts/ 는 노드 로컬 링크일 수 있다)
#   + SP 출력 중 정상 종료한 것. 한 줄씩 덧붙인다 ("시각 값"). cycle 이 시도 기간 안의 첫 줄과 마지막 줄을 비교한다.
progress_note() {
    local jd=$1 d o s f
    [ -d "$jd" ] || return 0
    d=$(find "$jd" -maxdepth 1 -name '.done_*' 2>/dev/null | wc -l)
    o=$(find "$jd/ts/" "$jd/ref/" -name '*.out' 2>/dev/null | wc -l)
    s=0
    for f in "$jd"/sp/*.out; do
        [ -f "$f" ] && tail -c 400 "$f" 2>/dev/null | grep -q 'TERMINATED NORMALLY' && s=$((s+1))
    done
    echo "$(date +%s) $(( d * 100000 + o + s ))" >> "$jd/.progress" 2>/dev/null
    return 0
}

n_entries() { find "$1" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' 2>/dev/null | wc -l; }

# /scratch 쿼터 (QUOTA_CACHE_S 캐시, 기본 5분). 계산 노드에서 lfs 가 안 되면 cycle 이 로그인 노드에서 적어 둔 값($Q/quota.txt,
# 72시간 이내)을 쓴다. 둘 다 없으면 claim 하지 않는다 — 안전한 쪽으로 실패한다.
QCACHE_T=0; QCACHE_OK=0; QCACHE_MSG=""; Q_F=0; Q_FL=0; Q_KB=0; Q_KBL=0; Q_SRC=""
quota_read() {
    local now line kb kbl f fl t src cf="$TMPW/quota.cache" age
    now=$(date +%s)
    [ $(( now - QCACHE_T )) -lt "$QUOTA_CACHE_S" ] && return $(( QCACHE_OK ? 0 : 1 ))
    QCACHE_T=$now
    # 같은 노드의 칸들은 한 번 읽은 값을 같이 쓴다: lfs quota 는 노드당 QUOTA_CACHE_S 에 한 번 (칸 11,600개가
    # 한꺼번에 뜨는 세대에서 쿼터 서버에 수천 번 묻지 않게)
    if [ -f "$cf" ]; then
        age=$(( now - $(stat -c %Y "$cf" 2>/dev/null || echo 0) ))
        if [ "$age" -lt "$QUOTA_CACHE_S" ] && read -r f fl kb kbl src < "$cf" \
           && [[ "${f:-}" =~ ^[0-9]+$ && "${fl:-}" =~ ^[0-9]+$ && "${kb:-}" =~ ^[0-9]+$ && "${kbl:-}" =~ ^[0-9]+$ ]] \
           && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
            Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="$src·노드 공유 ${age}s 전"; QCACHE_OK=1; return 0
        fi
    fi
    line=$("$LFS" quota -u "$ME" /scratch 2>/dev/null | awk '$1=="/scratch"{print; exit} NF==1 && $1=="/scratch"{getline; print "/scratch " $0; exit}')
    # OST 가 응답하지 않으면 lfs 는 숫자를 [ ] 로 감싼다 (하한값). 그대로 써도 문턱 판단에는 안전하다.
    read -r _ kb _ kbl _ f _ fl _ <<< "$(echo "$line" | tr -d '*[]')"
    if [[ "${kb:-}" =~ ^[0-9]+$ && "${kbl:-}" =~ ^[0-9]+$ && "${f:-}" =~ ^[0-9]+$ && "${fl:-}" =~ ^[0-9]+$ ]] && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
        Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="lfs"; QCACHE_OK=1
        echo "$f $fl $kb $kbl lfs" > "$cf.$BASHPID" 2>/dev/null && mv "$cf.$BASHPID" "$cf" 2>/dev/null
        return 0
    fi
    if [ -f "$Q/quota.txt" ] && read -r f fl kb kbl t < "$Q/quota.txt" && [[ "${t:-}" =~ ^[0-9]+$ ]] \
       && [ $(( now - t )) -lt 259200 ] && [[ "$f" =~ ^[0-9]+$ && "$fl" =~ ^[0-9]+$ && "$kb" =~ ^[0-9]+$ && "$kbl" =~ ^[0-9]+$ ]] \
       && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
        Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="quota.txt($(( (now - t) / 3600 ))h 전)"; QCACHE_OK=1
        echo "$f $fl $kb $kbl quota.txt" > "$cf.$BASHPID" 2>/dev/null && mv "$cf.$BASHPID" "$cf" 2>/dev/null
        return 0
    fi
    QCACHE_OK=0; QCACHE_MSG="lfs quota 를 읽지 못했고 quota.txt 도 없다/오래됐다: '$line'"; return 1
}
ALL_CAP=1000000   # cycle_tools plan 이 'all' 세대(남은 반응 전부를 한꺼번에)에 적는 max_inflight (= 10**6)
quota_ok() {   # $1 = 지금 진행 중 claim 수, $2 = 동시 진행 상한 (max_inflight)
    quota_read || return 1
    local proj how
    if [ "${2:-0}" -ge "$ALL_CAP" ]; then
        # 'all' 세대: cycle 이 계획할 때 남은 반응 전부에 반응당 몫을 이미 잡아 두었다 (사용량 + 반응 수 × 몫 ≤ 한도 × 비율
        # 일 때만 'all'). 진행 중 반응이 이미 만든 파일은 Q_F 에 들어 있으므로 (진행+1)×몫 을 또 더하면 두 번 센다 —
        # 11,600건이 한꺼번에 뜨면 마지막 ~900칸(가장 큰 분자)이 빈손으로 기다린다. 실제 사용량 + 새 반응 하나의 몫만 본다.
        proj=$(( Q_F + ROW_GROWTH_FILES )); how="새 반응 1×$ROW_GROWTH_FILES (all 세대: 진행 중 반응 몫은 계획이 잡아 둠)"
    else
        proj=$(( Q_F + ($1 + 1) * ROW_GROWTH_FILES )); how="(진행 $1+1)×$ROW_GROWTH_FILES"
    fi
    if awk -v a="$proj" -v b="$Q_FL" -v r="$QUOTA_FILES_FRAC" 'BEGIN{exit !(a > b*r)}'; then
        QCACHE_MSG="파일 $Q_F + $how = $proj > $Q_FL×$QUOTA_FILES_FRAC [$Q_SRC]"; return 1
    fi
    if awk -v a="$Q_KB" -v b="$Q_KBL" -v r="$QUOTA_KB_FRAC" 'BEGIN{exit !(a > b*r)}'; then
        QCACHE_MSG="용량 $Q_KB / $Q_KBL KB > $QUOTA_KB_FRAC [$Q_SRC]"; return 1
    fi
    QCACHE_MSG="파일 $Q_F / $Q_FL [$Q_SRC]"; return 0
}

max_inflight() { local v; v=$(cat "$Q/max_inflight" 2>/dev/null); [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || echo 0; }

# 이 잡이 맡을 후보 작업 (우선순위 순 = tasks.csv 순). done/failed/parked/거두어 간 것/이 칸이 해 본 것은 뺀다.
# 출력: "task_id job_id stages claimed(0/1)"
candidates() {   # $1 = 이 칸이 이미 해 본 task 목록 파일
    # normal 풀은 parked(48시간 안에 안 끝나는 반응)와 long 목록(long 큐가 맡은 반응)을 건너뛴다.
    # long 풀은 TASKS 가 곧 long 목록이고, parked 반응도 맡는다.
    local tried=$1
    awk -F, -v smin="$SIZE_MIN" -v smax="$SIZE_MAX" -v qd="$Q" -v tried="$tried" -v nh="$Q/n_heavy.tsv" \
        -v hv="$Q/harvested.list" -v pool="$POOL" -v ll="$Q/long.list" -v sl="$Q/skl.list" -v mp="$(cat "$Q/max_priority" 2>/dev/null)" -v lp="$(cat "$Q/long_prio" 2>/dev/null)" \
        -v remh="$(( (DEADLINE - SAFETY_S - $(date +%s)) / 60 ))" -v spd="$SPEED" -v mg="$PRED_MARGIN" '
        BEGIN {
            while ((("ls " qd "/done")   | getline x) > 0) skip[x] = 1
            while ((("ls " qd "/failed") | getline x) > 0) skip[x] = 1
            if (pool != "long") {
                while ((("ls " qd "/parked") | getline x) > 0) skip[x] = 1
                while ((getline x < ll) > 0) skip[x] = 1
            }
            if (pool != "skl")
                while ((getline x < sl) > 0) skip[x] = 1               # SKL 풀(norm_skl)이 맡은 가장 큰 행
            while ((getline x < hv) > 0) skip[x] = 1
            while ((("ls " qd "/claims") | getline x) > 0) if (x !~ /\.takeover\./) held[x] = 1
            while ((getline x < tried) > 0) skip[x] = 1
            while ((getline x < nh) > 0) { split(x, a, "\t"); heavy[a[1]] = a[2] + 0 }
        }
        NR > 1 {
            t = $1; if (t in skip) next
            if (mp ~ /^[0-9]+$/ && ($3 + 0) > (mp + 0)) next     # FIX1 §9: 보류 판정 전의 우선순위 2·3
            if (pool != "long" && lp ~ /^[0-9]+$/ && ($3 + 0) == (lp + 0)) next   # long 전용 우선순위 (run.long_priority)
            if (($8 + 0) > 0 && ($8 / spd) * mg * 60 > remh) next  # 남은 시간 안에 못 끝낼 행은 잡지 않는다 (pred_h, 분 단위)
            h = (($5) in heavy) ? heavy[$5] : -1
            if (h >= 0 && (h < smin || h > smax)) next
            print t, $5, $6, ((t in held) ? 1 : 0)
        }' "$TASKS"
}

# 이번 세대에 하트비트가 끊긴 worker (정상 종료한 worker 는 .alive 를 지운다). 이 크기 범위에서 이미
# 다 넘겨받은 worker(.cleared.<범위>)는 뺀다.
# 노드의 칸들이 한 번 찾은 목록을 DEAD_CACHE_S 동안 같이 쓴다 (기본 STALE_AGE_S/3, 최대 300초): 노는 칸 수천 개가
# 저마다 10분마다 등록부의 .alive 수백 개를 stat 하면 /scratch 메타데이터 서버에 초당 수천 번 묻게 된다.
DEAD_CACHE_S=${DEAD_CACHE_S:-$(( STALE_AGE_S / 3 < 300 ? STALE_AGE_S / 3 : 300 ))}
dead_workers() {
    local d cf="$TMPW/dead.cache" now part="$TMPW/dead.cache.$BASHPID"   # (파이프 안의 $BASHPID 는 다른 값이다 — 미리 정한다)
    now=$(date +%s)
    if [ ! -f "$cf" ] || [ $(( now - $(stat -c %Y "$cf" 2>/dev/null || echo 0) )) -ge "$DEAD_CACHE_S" ]; then
        find "$Q/workers" -maxdepth 1 -name '*.alive' ! -newermt "@$(( now - STALE_AGE_S ))" -printf '%f\n' 2>/dev/null \
            | sed 's/\.alive$//' > "$part" && mv "$part" "$cf"
        rm -f "$part"
    fi
    [ -f "$cf" ] || return 0
    while read -r d; do
        [ -n "$d" ] && [ "$d" != "$JOB_NUM" ] || continue
        [ -e "$Q/workers/$d.cleared.$SIZE_MIN-$SIZE_MAX" ] || echo "$d"
    done < "$cf"
}

# 다음 작업: 0 = TID·JOB·STAGES 를 채움 · 1 = 잡을 것 없음 · 2 = 문턱에 막힘 (GATE_MSG)
HELD_N=0; GATE_MSG=""
next_task() {
    local cands t j s h dead d own
    cands=$(candidates "$TRIED_F")
    HELD_N=$(echo "$cands" | awk '$4==1' | grep -c . || true)
    # 1) 인계: 죽은 worker 가 있을 때만. 문턱보다 먼저 한다.
    dead=$(dead_workers)
    if [ -n "$dead" ] && [ "$HELD_N" -gt 0 ]; then
        local theirs left
        theirs=$(for d in $dead; do cat "$Q/workers/$d.claims" 2>/dev/null; done | sort -u)
        left=""
        while read -r t j s h; do
            [ "$h" = 1 ] || continue
            echo "$theirs" | grep -qxF "$t" || continue
            own=$(awk '{print $1}' "$Q/claims/$t/owner" 2>/dev/null); own=${own%%.*}
            echo "$dead" | grep -qxF "$own" || continue                 # 이미 다른 살아 있는 worker 가 넘겨받았다
            left="$left $own"
            if try_claim "$Q/claims/$t"; then TID=$t; JOB=$j; STAGES=$s; return 0; fi
        done <<< "$cands"
        for d in $dead; do                                                # 이 범위에서 그 worker 의 claim 이 더 없다
            case " $left " in *" $d "*) ;; *) touch "$Q/workers/$d.cleared.$SIZE_MIN-$SIZE_MAX" ;; esac
        done
    fi
    # 2) 문턱 (새로 늘어나는 진행 중 반응에만)
    local cap n; cap=$(max_inflight); n=$(n_entries "$Q/claims")
    if [ "$cap" -le 0 ]; then GATE_MSG="max_inflight=$cap"; return 2; fi
    if [ "$n" -ge "$cap" ]; then GATE_MSG="claims $n / 상한 $cap"; return 2; fi
    quota_ok "$n" "$cap" || { GATE_MSG=$QCACHE_MSG; return 2; }
    # 3) 새 claim: 아무도 잡지 않은 것만, 우선순위 순
    while read -r t j s h; do
        [ "$h" = 0 ] || continue
        if mkdir "$Q/claims/$t" 2>/dev/null; then TID=$t; JOB=$j; STAGES=$s; NEW_CLAIM_N=$n; NEW_CLAIM_CAP=$cap; return 0; fi
    done <<< "$cands"
    return 1
}

maybe_interim() {   # §9.4 — 실패하면 done 으로 적지 않는다(다음에 다시). 같은 점검이 3번 실패하면 STOP.
    # 점검은 한 번에 하나만 돈다 (잠금 하나: interim/running). 잡혀 있으면 다음에 끝나는 작업이 다시 본다.
    # 맨 앞에 FIX1 §8 의 초기 점검(끝난 작업 INTERIM_EARLY=10 건, 이름 early10)을 같은 방식으로 한다.
    local total thr lock rc nf age name
    total=$(( $(n_entries "$Q/done") + $(n_entries "$Q/failed") ))
    lock="$Q/interim/running"
    for thr in $( [ "${INTERIM_EARLY:-0}" -gt 0 ] && echo "early$INTERIM_EARLY"; seq "$INTERIM_FIRST" "$INTERIM_EVERY" "$total" 2>/dev/null ); do
        case "$thr" in early*) [ "$total" -ge "$INTERIM_EARLY" ] || continue ;; esac
        if [ ! -e "$Q/interim/$thr.done" ]; then
            if ! mkdir "$lock" 2>/dev/null; then
                age=$(( $(date +%s) - $(stat -c %Y "$lock" 2>/dev/null || date +%s) ))
                if [ "$age" -ge "$INTERIM_LOCK_STALE_S" ] && mv "$lock" "$lock.stale.$$" 2>/dev/null && mkdir "$lock" 2>/dev/null; then
                    log "  중간 점검: 오래된 잠금(${age}s, $(cat "$lock.stale.$$/owner" 2>/dev/null))을 넘겨받음"
                    rm -rf "$lock.stale.$$"
                else
                    return 0
                fi
            fi
            echo "$JOB_ID $NODE $(date +%s) thr=$thr" > "$lock/owner"
            if [ -e "$Q/interim/$thr.done" ]; then rm -rf "$lock"; continue; fi
            log "  중간 점검: 끝난 작업 $total ≥ $thr"
            case "$thr" in
                early*) ( cd "$RUN_DIR" && "$PYBIN" aggregate_run.py --initial "$INTERIM_EARLY" --config "$CONFIG" \
                              --manifest "$MANIFEST" --queue "$Q" --out "$RESULTS_DIR" ) >> "$Q/log/interim_$thr.log" 2>&1 ;;
                *)      ( cd "$RUN_DIR" && "$PYBIN" aggregate_run.py --interim --threshold "$thr" --first "$INTERIM_FIRST" \
                              --every "$INTERIM_EVERY" --config "$CONFIG" \
                              --manifest "$MANIFEST" --queue "$Q" --out "$RESULTS_DIR" ) >> "$Q/log/interim_$thr.log" 2>&1 ;;
            esac
            rc=$?
            if [ $rc -eq 0 ]; then
                touch "$Q/interim/$thr.done"
            else
                nf=$(( $(cat "$Q/interim/$thr.fails" 2>/dev/null || echo 0) + 1 )); echo "$nf" > "$Q/interim/$thr.fails"
                log "  중간 점검 $thr 실패 (rc=$rc, ${nf}번째) — $Q/log/interim_$thr.log"
                if [ "$nf" -ge 3 ] && [ ! -f "$Q/STOP" ]; then
                    echo "중간 점검 $thr 이 3번 실패했다 — $Q/log/interim_$thr.log ($(date -Is), $JOB_ID)" > "$Q/STOP"
                fi
            fi
            rm -rf "$lock"
            [ -f "$Q/STOP" ] && log "  STOP: $(head -3 "$Q/STOP" | tr '\n' ' ')"
        fi
    done
}

interim_pending() {   # 끝난 작업 수로 보아 해야 하는데 아직 안 한 중간 점검이 있는가 (3번 실패한 것은 STOP 이 맡는다)
    local total thr nf
    total=$(( $(n_entries "$Q/done") + $(n_entries "$Q/failed") ))
    for thr in $( [ "${INTERIM_EARLY:-0}" -gt 0 ] && [ "$total" -ge "${INTERIM_EARLY:-0}" ] && echo "early$INTERIM_EARLY"; seq "$INTERIM_FIRST" "$INTERIM_EVERY" "$total" 2>/dev/null ); do
        nf=$(cat "$Q/interim/$thr.fails" 2>/dev/null || echo 0)
        [ ! -e "$Q/interim/$thr.done" ] && [ "${nf:-0}" -lt 3 ] && return 0
    done
    return 1
}
maybe_interim_final() {   # 칸이 일을 마치고 끝나기 전: 남은 점검이 있으면 다른 칸의 점검이 끝나기를 기다렸다 한다
    local t0; t0=$(date +%s)
    while interim_pending; do
        [ -f "$Q/STOP" ] && return 0
        maybe_interim
        interim_pending || return 0
        [ $(( $(date +%s) - t0 )) -ge "$INTERIM_WAIT_S" ] && { log "  중간 점검을 ${INTERIM_WAIT_S}s 기다렸지만 끝나지 않았다 — cycle 이 한다"; return 0; }
        sleep "$INTERIM_POLL_S"
    done
}

breaker_check() {   # 자원 보호용 전역 차단기
    local d f
    d=$(n_entries "$Q/done"); f=$(n_entries "$Q/failed")
    if [ "$f" -ge 50 ] && awk -v f="$f" -v d="$d" 'BEGIN{exit !(f > 0.2*(f+d))}'; then
        [ -f "$Q/STOP" ] || echo "차단기: failed $f / 끝남 $((d+f)) > 20% ($(date -Is), $JOB_ID $NODE)" > "$Q/STOP"
    fi
}

attempt() { local t=$1; shift; echo "$* gen=$GEN job=$JOB_NUM t=$(date +%s)" >> "$Q/attempts/$t"; }   # $1 = TID, 나머지 = 내용

slot_loop() {
    local IDX=$1 TRIED_F="$TMPW/tried.$1" consec=0 processed=0 idle=0 TID JOB STAGES
    local SLOT_PID=$BASHPID    # 이 칸(서브셸)의 PID — '... "$BASHPID" &' 는 자식 쪽에서 펼쳐져 자식 자신이 되므로 미리 받아 둔다
    : > "$TRIED_F"; echo 0 > "$TMPW/busy.$IDX"
    export SLURM_CPUS_PER_TASK=$NC     # 저장소 pilot_common.n_cores() 가 읽는다
    while :; do
        [ -f "$Q/STOP_NOW" ] && { log "[칸$IDX] STOP_NOW — 끝"; break; }
        [ -f "$Q/STOP" ] && { log "[칸$IDX] STOP — claim 하지 않음: $(head -1 "$Q/STOP")"; break; }
        local remain=$(( DEADLINE - $(date +%s) ))
        [ $remain -lt $SAFETY_S ] && { log "[칸$IDX] 벽시계 ${remain}s 남음 < ${SAFETY_S}s — 새 작업을 잡지 않음"; break; }
        [ $consec -ge 3 ] && { log "[칸$IDX] 연속 3건 rc≠0 — 이 칸을 멈춤"; break; }
        if [ "$(cat "$TMPW"/fail.* 2>/dev/null | wc -l)" -ge 3 ]; then
            log "[칸$IDX] 이 노드에서 rc≠0 이 3건 — 노드 차단 ($NODE)"
            echo "$JOB_ID $(date -Is)" > "$Q/log/badnode.$NODE"; break
        fi
        TID=""; TOOK_OVER=""; NEW_CLAIM_N=""; NEW_CLAIM_CAP=""
        next_task; local nt=$?
        if [ $nt -eq 2 ]; then
            log "[칸$IDX] 대기: $GATE_MSG"; sleep "$QUOTA_WAIT_S"; continue
        fi
        if [ $nt -ne 0 ]; then
            # 잡을 것이 없다. 남은 것이 살아 있는 worker 의 claim 뿐이면, 그 worker 가 죽었을 때 넘겨받을 수 있게
            # 기다린다. 같은 노드의 다른 칸이 일하는 동안은 계속 기다리고(노드는 어차피 잡혀 있다),
            # 노드 전체가 한가하면 stale 판정 시간만큼만 더 기다린 뒤 끝낸다(노드를 돌려준다).
            local busy_sib; busy_sib=$(cat "$TMPW"/busy.* 2>/dev/null | grep -c '^1$' || true)
            if [ "$HELD_N" -gt 0 ] && { [ "$busy_sib" -gt 0 ] || [ $idle -lt "$IDLE_TRIES" ]; }; then
                [ "$busy_sib" -gt 0 ] || idle=$((idle+1))
                sleep "$IDLE_WAIT_S"; continue
            fi
            log "[칸$IDX] 잡을 작업이 없다 (다른 worker 가 쥔 것 $HELD_N)"
            maybe_interim_final; break
        fi
        idle=0
        echo "$TID" >> "$TRIED_F"
        local CLAIM_DIR=$Q/claims/$TID JD=$SCRATCH/jobs/$JOB
        if ! echo "$JOB_ID $IDX $NODE $(date -Is)" > "$CLAIM_DIR/owner"; then
            log "[칸$IDX] [SKIP] $TID owner 파일을 쓸 수 없다"; rm -rf "$CLAIM_DIR"; continue
        fi
        if [ -e "$Q/done/$TID" ] || [ -e "$Q/failed/$TID" ] || { [ "$POOL" != long ] && [ -e "$Q/parked/$TID" ]; }; then
            rm -rf "$CLAIM_DIR"; continue
        fi
        # 동시 진행 상한을 엄격하게: claim 한 뒤 전체 claim 을 만든 시각(같으면 이름) 순으로 세워 내 순번이
        # 상한 밖이면 물러난다 ("세고 나서 잡는" 사이의 경합으로 상한을 넘는 것을 막는다). 상한이 작업 수
        # 이상이면(전부 한꺼번에 도는 세대) 넘을 수가 없으니 세지 않는다. 인계는 하나를 하나로 바꾸므로 세지 않는다.
        if [ -z "$TOOK_OVER" ] && [ -n "$NEW_CLAIM_CAP" ] && [ "$NEW_CLAIM_CAP" -lt "$TASKS_N" ]; then
            local rank
            rank=$(find "$Q/claims" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' -printf '%T@ %f\n' 2>/dev/null \
                   | sort -k1,1n -k2,2 | awk -v t="$TID" '{n++} $2==t {print n; exit}')
            if [ -z "$rank" ] || [ "$rank" -gt "$NEW_CLAIM_CAP" ]; then
                rm -rf "$CLAIM_DIR"; sed -i "/^${TID}\$/d" "$TRIED_F"
                log "[칸$IDX] 상한 $NEW_CLAIM_CAP 초과 (순번 ${rank:-?}) — $TID 를 놓고 기다림"
                sleep "$QUOTA_WAIT_S"; continue
            fi
        fi
        if [ -n "$TOOK_OVER" ]; then
            read -r old_own old_t <<< "$TOOK_OVER"
            echo "end gen=$GEN job=${old_own%%.*} t=$old_t reason=dead_owner by=$JOB_NUM" >> "$Q/attempts/$TID"
        fi
        attempt "$TID" "start slot=$IDX node=$NODE deadline=$DEADLINE"
        echo "$TID" >> "$Q/workers/$JOB_NUM.claims"
        heartbeat "$CLAIM_DIR" "$JD" "$SLOT_PID" & local HB=$!
        echo 1 > "$TMPW/busy.$IDX"
        local T0; T0=$(date +%s)
        log "[칸$IDX] [RUN] $TID ($JOB)${TOOK_OVER:+ — 넘겨받음}"
        # 자기 프로세스 그룹으로 띄운다(set -m): STOP_NOW 때 이 반응의 프로세스(python·ORCA·mpirun)만 골라
        # 멈출 수 있게. 세션은 잡의 것 그대로라(setsid 아님) 벽시계에 PBS 가 잡을 끝낼 때 함께 끝난다.
        set -m
        RUN_DIR="$RUN_DIR" D1P_CONFIG="$CONFIG" SCRATCH_DIR="$SCRATCH" SLURM_CPUS_PER_TASK="$NC" \
            bash "$RUN_TASK" "$JOB" "$MANIFEST" "$STAGES" < /dev/null >> "$Q/log/$TID.log" 2>&1 &
        local RP=$!
        set +m
        echo "$RP" > "$TMPW/run.$IDX"
        wait "$RP"; local RC=$?
        rm -f "$TMPW/run.$IDX"
        local EL=$(( $(date +%s) - T0 ))
        if [ -e "$TMPW/killed" ]; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            attempt "$TID" "end reason=stop"
            log "[칸$IDX] [STOP_NOW] $TID 를 멈췄다 (${EL}s) — claim 은 남긴다, 다음 세대가 이어 받는다"; break
        fi
        if [ "$(awk '{print $1, $2}' "$CLAIM_DIR/owner" 2>/dev/null)" != "$JOB_ID $IDX" ]; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            log "[칸$IDX] [LOST] $TID 실행 중에 claim 이 인계됐다 (rc=$RC ${EL}s) — 새 owner 에게 맡김"
            echo 0 > "$TMPW/busy.$IDX"; continue
        fi
        if [ $RC -eq 0 ]; then
            # 끝난 작업: 검사·정리 (gbw 삭제, 묶기). 실패해도 라벨은 그대로이므로 done 으로 적고 따로 표시한다.
            local PRC=0 PSTALE=${PACK_LOCK_STALE_S:-7200}
            # 죽은 worker 에게서 넘겨받은 반응이면, 남은 정리 잠금은 그 worker 의 것이다 (정리는 claim 주인만 한다)
            [ -n "$TOOK_OVER" ] && PSTALE=0
            PACK_LOCK_STALE_S=$PSTALE bash "$PACK" "$JOB" >> "$Q/log/$TID.log" 2>&1 || PRC=$?
            if [ $PRC -ne 0 ]; then
                echo "$JOB_ID $NODE rc=$PRC $(date -Is)" > "$Q/pack_failed/$TID"
                log "[칸$IDX] [PACK 실패 rc=$PRC] $TID — cycle 이 다시 정리한다"
            fi
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            echo "$JOB_ID $NODE $EL $(date -Is)" > "$Q/done/$TID"
            attempt "$TID" "end rc=0"
            processed=$((processed+1)); consec=0
            log "[칸$IDX] [DONE] $TID ${EL}s"
        elif [ $RC -eq 4 ] && [ -f "$Q/harvested.list" ] && grep -qxF "$TID" "$Q/harvested.list"; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            attempt "$TID" "end rc=4 reason=harvested"
            log "[칸$IDX] [SKIP] $TID 는 이미 거두어 갔다 — 표시 없이 놓는다"
        else
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            echo "$JOB_ID $NODE $EL rc=$RC $(date -Is)" > "$Q/failed/$TID"
            attempt "$TID" "end rc=$RC"
            if [ $RC -ne 4 ]; then echo "$TID rc=$RC" >> "$TMPW/fail.$IDX"; consec=$((consec+1)); fi
            log "[칸$IDX] [FAILED] $TID rc=$RC ${EL}s — $Q/log/$TID.log (자동 재시도 없음)"
        fi
        rm -rf "$CLAIM_DIR"
        echo 0 > "$TMPW/busy.$IDX"
        maybe_interim
        breaker_check
    done
    echo 0 > "$TMPW/busy.$IDX"
    echo "$processed" > "$TMPW/processed.$IDX"
}

stop_now() {   # 도는 계산을 모두 멈춘다 (각 반응의 프로세스 그룹 전체: run_task · python · ORCA · mpirun). claim 은 남긴다.
    touch "$TMPW/killed"
    local f p
    for f in "$TMPW"/run.*; do p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -TERM -- "-$p" 2>/dev/null; done
    sleep "$KILL_GRACE_S"
    for f in "$TMPW"/run.*; do p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -KILL -- "-$p" 2>/dev/null; done
}

node_state() {   # 메모리 · 노드 로컬 디스크 · 바쁜 칸 (카나리아에서 칸 수가 맞는지 보는 근거)
    local mem tmp busy
    mem=$(free -m 2>/dev/null | awk '/^Mem:/{printf "사용 %.1fG 가용 %.1fG", $3/1024, $7/1024}')
    tmp=$(df -Pk "${TMPDIR:-/tmp}" 2>/dev/null | awk 'NR==2{printf "사용 %.1fG 남음 %.1fG", $3/1048576, $4/1048576}')
    busy=$(cat "$TMPW"/busy.* 2>/dev/null | grep -c '^1$' || true)
    echo "메모리 $mem · TMPDIR $tmp · 바쁜 칸 $busy/$SLOTS"
    free -m 2>/dev/null | awk '/^Mem:/{print $3}' > "$TMPW/mem.now"
}

# ---------------------------------------------------------------- 시작
log "=== D1 worker JOB=$JOB_ID GEN=$GEN POOL=$POOL NODE=$NODE SLOTS=$SLOTS NC=$NC WALL=${WALL_H}h SIZE=[$SIZE_MIN,$SIZE_MAX] ==="
# 코어 수 검사 (SPEC_D1_FIX1 §2): 반응당 코어 = config cpus_per_task. 다르면 아무것도 잡지 않고 종료 코드 1.
export SLURM_CPUS_PER_TASK=$NC
[ "${SLURM_CPUS_PER_TASK:-0}" -eq "$(cfgget "['cpus_per_task']")" ] || { log "cores mismatch: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset} (config cpus_per_task=$(cfgget "['cpus_per_task']"))"; exit 1; }
[ -f "$Q/n_heavy.tsv" ] || { log "$Q/n_heavy.tsv 가 없다 — main_submit.sh 가 만든다"; exit 2; }
TASKS_N=$(( $(wc -l < "$TASKS") - 1 ))
echo "gen=$GEN pool=$POOL size=$SIZE_MIN-$SIZE_MAX slots=$SLOTS nc=$NC node=$NODE start=$JOB_START deadline=$DEADLINE" > "$Q/workers/$JOB_NUM"
touch "$Q/workers/$JOB_NUM.alive"
log "노드: $(node_state)"
for i in $(seq 1 "$SLOTS"); do
    slot_loop "$i" &
    sleep "${SLOT_STAGGER_S:-2}"            # 칸들이 한꺼번에 같은 작업을 다투지 않게 조금씩 띄운다
done
MEM_PEAK=0
while [ -n "$(jobs -rp)" ]; do
    sleep "$WATCH_S" & wait $! 2>/dev/null
    touch "$Q/workers/$JOB_NUM.alive"
    log "[상태] $(node_state)"
    m=$(cat "$TMPW/mem.now" 2>/dev/null || echo 0); [[ "$m" =~ ^[0-9]+$ ]] && [ "$m" -gt "$MEM_PEAK" ] && MEM_PEAK=$m
    if [ -f "$Q/STOP_NOW" ] && [ ! -e "$TMPW/killed" ]; then
        log "STOP_NOW: $(head -1 "$Q/STOP_NOW") — 도는 계산을 멈춘다"
        stop_now
    fi
done
total=0; for f in "$TMPW"/processed.*; do [ -f "$f" ] && total=$(( total + $(cat "$f") )); done
why="모든 칸 끝"; [ -e "$TMPW/killed" ] && why="STOP_NOW"
echo "end=$(date +%s) processed=$total mem_peak_mb=$MEM_PEAK reason=$why" > "$Q/workers/$JOB_NUM.end"
rm -f "$Q/workers/$JOB_NUM.alive"
log "=== $why. 이 잡이 끝낸 작업 $total 건 · 메모리 최대 $(( MEM_PEAK / 1024 )) GB ==="
rm -rf "$TMPW"
log "=== worker 끝 ==="
