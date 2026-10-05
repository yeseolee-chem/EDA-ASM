#!/bin/bash
#SBATCH --job-name=d1run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.log
# ─────────────────────────────────────────────────────────────────────
# worker.sh — 작업 풀 worker (SPEC_D1_RUN §4.6, §9.2).
#
#   sbatch --array=1-10 worker.sh tasks.csv d1_manifest.csv      # 본실험
#   sbatch worker.sh pilot_tasks.csv pilot_manifest.csv          # 파일럿
#
# 하나의 worker 가 하는 일: 작업 목록을 우선순위 순으로 훑으며 하나를 claim 하고
# (mkdir 의 원자성), run_task.sh 로 사슬을 돌리고, 다음 작업으로 간다. 남은 벽시계가
# worker_safety_h 미만이면 새 작업을 잡지 않는다. $Q/STOP 이 있으면 즉시 멈춘다.
#
# ※ 저장소에 검증된 D1_build/validation/worker.sh 가 있으면 그 파일의 claim/heartbeat/
#   takeover 함수를 **글자 그대로** 가져와 아래 동명 함수를 대체할 것 (스펙 §4.6).
#   이 파일은 그 사본을 만들 수 없는 환경에서 스펙만 보고 쓴 동작 동등물이다.
# ─────────────────────────────────────────────────────────────────────
set -uo pipefail

TASKS="${1:?tasks.csv 경로 필요}"
MANIFEST="${2:?manifest 경로 필요}"
RUN_DIR="${RUN_DIR:-$(cd "$(dirname "$0")" && pwd)}"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
cfg() { python3 -c "import yaml;print(yaml.safe_load(open('$CONFIG'))$1)"; }

SCRATCH="$(cfg "['scratch']")"
SAFETY_H="$(cfg "['run']['worker_safety_h']")"
Q="$SCRATCH/queue"
mkdir -p "$Q"/{claim,done,failed,heartbeat}

WID="${SLURM_JOB_ID:-$$}.${SLURM_ARRAY_TASK_ID:-0}"
HOST="$(uname -n)"
log() { echo "[$(date +%F' '%H:%M:%S)] w$WID $*"; }

# ── 남은 벽시계(초) ──────────────────────────────────────────────────
remaining_s() {
    local l
    l="$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null)" || { echo 999999; return; }
    [ -z "$l" ] && { echo 999999; return; }
    python3 - "$l" <<'PY'
import sys, re
s = sys.argv[1].strip()                      # [DD-]HH:MM:SS | MM:SS
d = 0
if "-" in s: d, s = s.split("-", 1)
p = [int(x) for x in s.split(":")]
while len(p) < 3: p.insert(0, 0)
print(int(d) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])
PY
}

# ── claim / heartbeat / takeover ─────────────────────────────────────
# claim: mkdir 은 원자적이다. 성공한 worker 하나만 그 작업을 갖는다.
claim() {
    local t="$1"
    mkdir "$Q/claim/$t" 2>/dev/null || return 1
    echo "$WID $HOST $(date -Is)" > "$Q/claim/$t/owner"
    return 0
}
heartbeat() { date +%s > "$Q/heartbeat/$1"; }
release() { rm -rf "$Q/claim/$1"; }

# takeover: 죽은 worker 가 쥔 작업을 회수한다. 조건 두 가지를 모두 본다.
#   (1) heartbeat 가 STALE_S 초 넘게 멈춤
#   (2) 그 주인 잡이 더 이상 큐에 없음 (squeue)
STALE_S="${STALE_S:-5400}"
takeover_if_dead() {
    local t="$1" hb owner jid now
    hb="$Q/heartbeat/$t"; [ -f "$hb" ] || return 1
    now=$(date +%s)
    [ $(( now - $(cat "$hb" 2>/dev/null || echo "$now") )) -gt "$STALE_S" ] || return 1
    owner="$(cut -d' ' -f1 "$Q/claim/$t/owner" 2>/dev/null)"; jid="${owner%%.*}"
    [ -n "$jid" ] && squeue -h -j "$jid" >/dev/null 2>&1 && return 1   # 아직 살아 있음
    log "takeover: $t (주인 $owner 응답 없음)"
    release "$t"; claim "$t"
}

# ── 메인 루프 ────────────────────────────────────────────────────────
log "시작  tasks=$TASKS  manifest=$MANIFEST  safety=${SAFETY_H}h"
n_done=0; n_fail=0

while :; do
    [ -f "$Q/STOP" ] && { log "STOP 파일 — 종료"; break; }
    left=$(remaining_s)
    if [ "$left" -lt $(( SAFETY_H * 3600 )) ]; then
        log "남은 벽시계 ${left}s < 안전선 — 새 작업 안 잡고 종료"; break
    fi

    # 우선순위(=부착 단계) 오름차순으로 아직 안 끝난 첫 작업
    TASK="$(python3 - "$TASKS" "$Q" <<'PY'
import csv, os, sys
tasks, q = sys.argv[1], sys.argv[2]
rows = sorted(csv.DictReader(open(tasks)), key=lambda r: (int(r.get("priority") or 0), r["task_id"]))
for r in rows:
    t = r["task_id"]
    if os.path.exists(f"{q}/done/{t}") or os.path.exists(f"{q}/failed/{t}"):
        continue
    if os.path.exists(f"{q}/claim/{t}"):
        print(f"{t}\t{r['job_id']}\t{r['stages']}\tCLAIMED"); break
    print(f"{t}\t{r['job_id']}\t{r['stages']}\tFREE"); break
PY
)"
    [ -z "$TASK" ] && { log "남은 작업 없음"; break; }
    IFS=$'\t' read -r TID JOB STAGES STATE <<< "$TASK"

    if [ "$STATE" = CLAIMED ]; then
        takeover_if_dead "$TID" || { sleep 20; continue; }
    else
        claim "$TID" || { sleep 2; continue; }
    fi

    heartbeat "$TID"
    log "작업 $TID ($JOB) 시작"
    ( while [ -d "$Q/claim/$TID" ]; do heartbeat "$TID"; sleep 120; done ) &
    HB=$!

    RUN_DIR="$RUN_DIR" D1P_CONFIG="$CONFIG" \
        bash "$RUN_DIR/run_task.sh" "$JOB" "$MANIFEST" "$STAGES"
    rc=$?
    kill "$HB" 2>/dev/null

    if [ $rc -eq 0 ]; then
        : > "$Q/done/$TID"; n_done=$((n_done+1)); log "작업 $TID 완료"
    else
        : > "$Q/failed/$TID"; n_fail=$((n_fail+1)); log "작업 $TID 실패 (rc=$rc)"
    fi
    release "$TID"
done

log "종료  done=$n_done failed=$n_fail"

# ── 이어 가기 (§9.2) ─────────────────────────────────────────────────
# 계산 노드에서 sbatch 가 되면 자기 자신을 다시 제출한다. 안 되면 아무것도 하지 않고
# 끝낸다 (그 경우 --dependency=afterany 로 미리 세대를 걸어 두는 방식을 쓸 것).
if [ ! -f "$Q/STOP" ] && command -v sbatch >/dev/null 2>&1; then
    LEFT="$(python3 - "$TASKS" "$Q" <<'PY'
import csv, os, sys
tasks, q = sys.argv[1], sys.argv[2]
n = sum(1 for r in csv.DictReader(open(tasks))
        if not os.path.exists(f"{q}/done/{r['task_id']}") and not os.path.exists(f"{q}/failed/{r['task_id']}"))
print(n)
PY
)"
    if [ "${LEFT:-0}" -gt 0 ]; then
        log "남은 작업 $LEFT — 다음 세대 제출"
        sbatch "$RUN_DIR/worker.sh" "$TASKS" "$MANIFEST" || log "재제출 실패 (계산 노드에서 sbatch 불가?)"
    fi
fi
