#!/bin/bash
# =====================================================================
# test_worker_pool.sh — 세대 방식의 worker_pool.sh · pack_job.sh · cycle_tools.py · harvest.py ·
# aggregate_run --interim 을 가짜 PBS 로 시험한다. QM 없음, 실제 큐·반응 폴더·장부는 건드리지 않는다
# (모든 것이 $T 아래, config 의 scratch 도 $T).
#
#   bash tests/test_worker_pool.sh [worker_pool.sh] [pack_job.sh]      (4~6분)
#
# 시나리오
#   A  worker 3개 × 칸 4개, 작업 40건 (정상 · 과학적 실패 · rc≠0), 도중에 worker 하나를 잡째로 죽임(kill -9)
#      → 남은 worker 가 죽은 worker 의 claim 을 넘겨받아 끝냄, 모두 정확히 한 번, 중복 실행 0, 중간 점검 4회
#   C  동시 진행 상한 3 → 동시에 도는 작업이 3을 넘지 않음 (경합이 실제로 일어남)
#   C2 죽은 worker 의 claim 3개가 상한 3을 다 채운 채 남음 → 새 worker 가 넘겨받는다 (예전 판은 영원히 멈춤)
#   D  쿼터 문턱 (지금 사용량 + 진행 중 반응이 더 늘 몫): 90% → claim 0, 50% → 진행. lfs 가 안 되면 quota.txt
#   E  STOP → 새 claim 없음
#   E2 STOP_NOW → 도는 계산을 멈추고 claim 은 남김, 시도 기록에 reason=stop
#   F  세대 교대: 세대 1 을 벽시계처럼 통째로 죽임 → cycle_tools close → 세대 2 가 이어서 모두 끝냄
#   F2 48시간보다 긴 계산: 진전 없이 두 세대 연달아 잘린 반응 → parked, 세대 3 은 잡지 않음
#   G  rc≠0 만 나는 노드 → 3건 뒤 노드 차단
#   H2 같은 사유 pipeline 3건 → 중간 점검이 STOP (+ STOP_NOW)
#   I  중간 점검이 실패하면 done 으로 적지 않고 다시 하며, 3번 실패하면 STOP
#   J  거두기: 묶음 · sha256 · 장부 · 원본 삭제 → 다음 세대가 거둔 반응을 다시 잡지 않음 · 끊김 복구
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
WORKER=${1:-$RUN_DIR/worker_pool.sh}
PACKER=${2:-$RUN_DIR/pack_job.sh}
T=${TMPDIR:-/tmp}/d1_pooltest.$$
rm -rf "$T"; mkdir -p "$T/bin" "$T/scratch/jobs" "$T/results"
case "$T" in /scratch/e1977a01/d1_scratch*|/scratch/e1977a01/d1_run*|/home01/*) echo "시험 폴더가 실제 경로 안이다: $T"; exit 2;; esac
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1  ($2)"; fi; }

# ---------------------------------------------------------------- 가짜 도구
cat > "$T/bin/qstat" <<'SH'
#!/bin/bash
# 가짜 qstat -u : $FAKE/jobs.txt 의 "번호 이름 상태" 를 PBS 표처럼 출력
echo "pbs:"; echo
echo "Job ID               Username Queue    Jobname    SessID NDS TSK Memory Time  S Time"
echo "-------------------- -------- -------- ---------- ------ --- --- ------ ----- - -----"
[ -f "$FAKE/jobs.txt" ] && awk '{printf "%s.pbs   e1977a01 normal   %-10s  1  1  68  --  48:00 %s 00:01\n", $1, $2, $3}' "$FAKE/jobs.txt"
SH
cat > "$T/bin/lfs" <<'SH'
#!/bin/bash
# 가짜 lfs quota: 파일 사용 수 = $FAKE/files_used (없으면 1000), 한도 100000. $FAKE/lfs_broken 이 있으면 실패
[ -f "$FAKE/lfs_broken" ] && { echo "lfs: error"; exit 1; }
f=$(cat "$FAKE/files_used" 2>/dev/null || echo 1000)
echo "Disk quotas for usr e1977a01 (uid 1):"
echo "     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace"
echo "       /scratch    1000  10000000 10000000       -   $f  100000  100000       -"
SH
# 가짜 run_task.sh: 작업별 행동은 $FAKE/behavior ("T00001 sci" 등). 기본은 정상.
cat > "$T/bin/fake_run_task.sh" <<'SH'
#!/bin/bash
JOB=$1; JD=$SCRATCH_DIR/jobs/$JOB
if [ -n "${Q:-}" ] && [ -f "$Q/harvested.list" ] && grep -qxF "$JOB" "$Q/harvested.list"; then exit 4; fi
mkdir -p "$JD"
# 진짜 run_task.sh 처럼: 이미 끝난 반응(라벨 또는 기록된 과학적 실패)이면 아무것도 하지 않고 rc=0
if [ -f "$JD/.done_label" ] || [ -f "$JD/.fail_ts" ]; then echo "$(date +%s.%N) skip $JOB $$" >> "$FAKE/runlog"; exit 0; fi
beh=$(awk -v j="$JOB" '$1==j {print $2}' "$FAKE/behavior" 2>/dev/null); beh=${beh:-ok}
# 같은 반응을 동시에 두 프로세스가 돌리면 기록한다 (살아 있는 소유자가 있을 때만)
if ! mkdir "$JD/.testlock" 2>/dev/null; then
    other=$(cat "$JD/.testlock/pid" 2>/dev/null)
    if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then echo "CONCURRENT $JOB" >> "$FAKE/violations"; fi
fi
T0=$(date +%s)
# 진짜 run_env.sh 의 run_stage 처럼: 시작할 때 attempts.tsv 에 한 줄 (FIX1 §3 — 초기 점검이 본다)
printf "ts\t%s\tfakenode\t%s\t%s\n" "$T0" "${SLURM_CPUS_PER_TASK:-unset}" "${PBS_JOBID:-none}" >> "$JD/attempts.tsv"
echo $$ > "$JD/.testlock/pid"
echo "$(date +%s.%N) start $JOB $$" >> "$FAKE/runlog"
# 이어 가기 흉내: 앞 시도의 흔적(.half)이 있으면 이어서 (실제로는 autodE 가 끝난 계산을 건너뛴다)
[ -f "$JD/.half" ] && echo "$(date +%s.%N) resume $JOB $$" >> "$FAKE/runlog"
touch "$JD/.half"
case "$beh" in
    infra) sleep 0.5; echo "$(date +%s.%N) end $JOB $$" >> "$FAKE/runlog"; rm -rf "$JD/.testlock"; exit 1 ;;
    hang)  sleep 600 ;;
    slow)  sleep 8 ;;
esac
mkdir -p "$JD/ts/conf" "$JD/sp"
sleep "$(awk -v s="$RANDOM" 'BEGIN{srand(s); printf "%.1f", 1+2*rand()}')"
for i in 1 2 3 4 5; do echo x > "$JD/ts/conf/c$i.xyz"; done
echo gbw > "$JD/sp/eda.gbw"; echo out > "$JD/sp/eda.out"
for st in ts stereo ref inputs sp; do date -Is > "$JD/.done_$st"; printf "%s\t%s\t%s\t0\t%s\tfakenode\n" "$st" "$T0" "$(date +%s)" "${SLURM_CPUS_PER_TASK:-1}" >> "$JD/timing.tsv"; done
if [ "$beh" = sci ]; then
    rm -f "$JD"/.done_*; echo "autodE found no transition state" > "$JD/.fail_ts"
else
    echo '{"barrier_kcal": 1.0, "flags": {}, "gates": {}}' > "$JD/label.json"; date -Is > "$JD/.done_label"
    printf "label\t%s\t%s\t0\t%s\tfakenode\n" "$T0" "$(date +%s)" "${SLURM_CPUS_PER_TASK:-1}" >> "$JD/timing.tsv"
fi
echo "$(date +%s.%N) end $JOB $$" >> "$FAKE/runlog"
rm -rf "$JD/.testlock"
exit 0
SH
# 가짜 독립 검사 (진짜는 ORCA 출력이 있어야 한다 — tests/test_pack_job.sh 가 실제 반응으로 시험한다)
cat > "$T/bin/fake_verify.py" <<'PY'
import json, sys
print(json.dumps({"job_dir": sys.argv[1], "pass": True, "gates_pass": True, "method_lines_ok": True,
                  "label_match_ok": True, "gates": {}}))
PY
chmod +x "$T/bin/"*

export FAKE=$T PATH="$T/bin:$PATH"
python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T/scratch" "$T/ledger" "$T/outbox" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["scratch"] = sys.argv[3]
c["run"]["ledger_dir"] = sys.argv[4]; c["run"]["outbox_dir"] = sys.argv[5]
c["cpus_per_task"] = 1                # 시험 worker 는 NC=1 (FIX1 §2: worker 는 NC = cpus_per_task 일 때만 돈다)
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY
# 시험 작업 40건: tasks.csv 앞쪽에서 파일럿 행은 빼고
python3 - "$RUN_DIR/tasks.csv" "$T/tasks.csv" <<'PY'
import csv, sys
P = {"T00019","T00836","T00879","T01165","T01206","T01914","T01916","T02894","T02935","T10385"}
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["job_id"] not in P][:40]
w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
mapfile -t TIDS < <(awk -F, 'NR>1{print $1}' "$T/tasks.csv")
export D1P_CONFIG=$T/config.yaml SCRATCH_OVERRIDE=$T/scratch STALE_AGE_S=5

reset_queue() {
    for f in "$T"/pid_*; do [ -s "$f" ] && kill_session "$(cat "$f")"; done
    rm -rf "$T/scratch/queue" "$T/scratch/jobs" "$T/results" "$T/ledger" "$T/outbox" \
           "$T"/{runlog,violations,jobs.txt,files_used,behavior,lfs_broken} "$T"/pid_*
    mkdir -p "$T/scratch/jobs" "$T/results" "$T/scratch/queue"
    Q=$T/scratch/queue
    mkdir -p "$Q/claims" "$Q/done" "$Q/failed" "$Q/log" "$Q/interim" "$Q/pack_failed" "$Q/attempts" "$Q/parked" "$Q/workers"
    python3 -c "
import csv; [print(r['job_id']+'\t'+r['n_heavy']) for r in csv.DictReader(open('$RUN_DIR/d1_manifest.csv'))]" > "$Q/n_heavy.tsv"
    echo 1000000 > "$Q/max_inflight"; : > "$Q/harvested.list"
}
start_worker() {   # $1 = 잡 번호, 나머지 = 추가 환경
    local n=$1; shift
    echo "$n d1w R" >> "$T/jobs.txt"
    ( export PBS_JOBID="$n.pbs" TMPDIR="$T/tmp"; mkdir -p "$TMPDIR"
      env "$@" CONFIG="$T/config.yaml" TASKS="$T/tasks.csv" MANIFEST="$RUN_DIR/d1_manifest.csv" \
          RUN_TASK="$T/bin/fake_run_task.sh" PACK="$PACKER" VERIFY_PY="$T/bin/fake_verify.py" \
          QSTAT="$T/bin/qstat" LFS="${LFS_BIN:-$T/bin/lfs}" D1_PY=python3 RESULTS_DIR="${RESULTS:-$T/results}" \
          SLOTS=${SLOTS:-4} NC=${NC:-1} WALL_H=48 GEN=${GEN:-1} SAFETY_H=0 HEARTBEAT_S=1 QUOTA_WAIT_S=1 QUOTA_CACHE_S=1 WATCH_S=1 \
          IDLE_WAIT_S=1 KILL_GRACE_S=1 SLOT_STAGGER_S=0.3 INTERIM_FIRST=10 INTERIM_EVERY=10 INTERIM_LOCK_STALE_S=15 \
          INTERIM_POLL_S=1 PROGRESS_EVERY_S=1 \
          setsid bash -c 'echo $$ > "$1"; exec bash "$2"' _ "$T/pid_$n" "$WORKER" ) &
    local t0=$SECONDS; while [ ! -s "$T/pid_$n" ] && [ $((SECONDS-t0)) -lt 10 ]; do sleep 0.2; done
}
WLOG() { echo "$T/scratch/queue/log/worker.$1.log"; }
kill_session() {   # PBS 가 잡을 끝내는 것처럼: 그 잡의 세션 전체(worker · 칸 · 반응 프로세스 그룹)를 남김없이 죽인다
    local sid=$1 p n
    for n in 1 2 3 4 5 6 7 8 9 10; do            # 죽이는 사이에 새로 생긴 프로세스까지 (PBS 도 세션이 빌 때까지 죽인다)
        p=$(ps -s "$sid" -o pid= 2>/dev/null); [ -n "$p" ] || return 0
        kill -9 $p 2>/dev/null; sleep 0.2
    done
}
kill_job() { kill_session "$(cat "$T/pid_$1")"; sed -i "/^$1 /d" "$T/jobs.txt"; }
alive_workers() { local f n=0; for f in "$T"/pid_*; do [ -s "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && n=$((n+1)); done; echo $n; }
wait_workers() { local t0=$SECONDS; while [ "$(alive_workers)" -gt 0 ] && [ $((SECONDS-t0)) -lt ${1:-180} ]; do sleep 1; done
                 [ "$(alive_workers)" -eq 0 ] || { echo "  (시간 초과 — 남은 worker 를 끈다)"; for f in "$T"/pid_*; do kill_session "$(cat "$f")"; done; }; }
max_overlap() {   # runlog 에서 동시에 돈 작업 수의 최대
    sort -n "$T/runlog" | awk '$2=="start"{c++; if(c>m)m=c} $2=="end"{c--} END{print m+0}'
}
count() { find "$1" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' 2>/dev/null | wc -l; }
cyc() { ( cd "$RUN_DIR" && python3 cycle_tools.py "$@" --config "$T/config.yaml" --tasks "$T/tasks.csv" --queue "$Q" ); }
harvest() { ( cd "$RUN_DIR" && python3 harvest.py --config "$T/config.yaml" --tasks "$T/tasks.csv" --queue "$Q" \
              --outbox "$T/outbox" --ledger "$T/ledger" "$@" ); }

echo "=== A·H. worker 3개 × 칸 4개, 작업 40건, 도중에 worker 하나를 잡째로 kill -9 ==="
reset_queue
printf '%s sci\n' "${TIDS[3]}" "${TIDS[17]}" > "$T/behavior"
printf '%s infra\n' "${TIDS[8]}" "${TIDS[25]}" >> "$T/behavior"
start_worker 101; start_worker 102; start_worker 103
sleep 6
kill_job 102
echo "  (6초 뒤 worker 102 의 세션 전체를 kill -9, qstat 목록에서도 뺐다)"
wait_workers 240
# kill -9 가 "claim 폴더를 만든 직후, owner 를 쓰기 전"에 떨어지면 주인 없는 claim 이 남는다 (검증된 원본 규칙:
# 6시간 뒤에야 넘겨받음). 그 반응은 이 세대 안에서는 돌지 않고, cycle 의 세대 닫기가 정리해 다음 세대가 이어 받는다.
orph=0
for c in "$Q"/claims/T*; do [ -d "$c" ] || continue; case "$c" in *.takeover.*) continue;; esac; [ -f "$c/owner" ] || orph=$((orph+1)); done
ncl0=$(count "$Q/claims")
chk "세대 안에서 남은 claim 은 주인 없는 것뿐 ($ncl0 개 중 주인 없음 $orph)" "[ $ncl0 -eq $orph ]"
if [ "$ncl0" -gt 0 ]; then
    echo "  (주인 없는 claim $ncl0 개 → cycle 의 세대 닫기 + 다음 세대 worker)"
    : > "$T/alive.txt"; ALIVE_AGE_S=0 cyc close --gen 1 --alive "$T/alive.txt" > "$T/closeA.log" 2>&1
    GEN=2 start_worker 104; wait_workers 120
fi
nd=$(count "$Q/done"); nf=$(count "$Q/failed"); ncl=$(count "$Q/claims")
both=$(comm -12 <(ls "$Q/done" | sort) <(ls "$Q/failed" | sort) | wc -l)
chk "40건 모두 끝남 (done $nd + failed $nf)" "[ $((nd+nf)) -eq 40 ]"
chk "done 과 failed 에 동시에 있는 작업 0" "[ $both -eq 0 ]"
chk "rc≠0 작업 2건만 failed" "[ $nf -eq 2 ] && [ -e $Q/failed/${TIDS[8]} ] && [ -e $Q/failed/${TIDS[25]} ]"
chk "남은 claim 0" "[ $ncl -eq 0 ]"
chk "같은 반응 중복 실행 0" "[ ! -s $T/violations ]"
chk "죽은 worker 의 claim 을 넘겨받음 (stale claim 인계)" "grep -q 'stale claim 인계' $(WLOG 101) $(WLOG 103)"
chk "넘겨받은 반응의 시도 기록에 reason=dead_owner" "grep -lq 'reason=dead_owner' $Q/attempts/T* 2>/dev/null"
npk=$(find "$T/scratch/jobs" -name .packed | wc -l)
chk "끝난 38건 모두 정리됨 (.packed $npk)" "[ $npk -eq 38 ]"
chk "gbw 남은 것 0" "[ \$(find $T/scratch/jobs -name '*.gbw' | wc -l) -eq 0 ]"
chk "rc≠0 작업은 정리하지 않음 (${TIDS[8]})" "[ ! -f $T/scratch/jobs/${TIDS[8]}/.packed ]"
chk "중간 점검 4회 (10·20·30·40) · INTERIM_1..4" "[ \$(ls $Q/interim/[0-9]*.done 2>/dev/null | wc -l) -eq 4 ] && [ -f $T/results/INTERIM_4.md ]"
chk "거짓 STOP 없음 (pipeline 2건 < 3)" "[ ! -f $Q/STOP ]"
chk "worker 로그가 \$Q/log 에 바로 쓰임" "grep -q '=== D1 worker JOB=101' $(WLOG 101)"
chk "정상 종료한 worker 는 하트비트를 지우고 .end 를 남김" "[ ! -e $Q/workers/101.alive ] && { [ -f $Q/workers/101.end ] || [ -s $Q/gen/1/workers.tsv ]; }"
chk "실제 큐는 그대로" "[ ! -e /scratch/e1977a01/d1_scratch/queue/done/${TIDS[0]} ]"

chk "FIX1 §8 초기 점검(early10)을 worker 가 한 번 돌렸고 STOP 없음" "[ -f $Q/interim/early10.done ] && [ -f $T/results/INITIAL_10.md ] && ! grep -q '초기 점검' $Q/STOP 2>/dev/null"

echo; echo "=== C. 동시 진행 상한 3 ==="
reset_queue; echo 3 > "$Q/max_inflight"
start_worker 201; start_worker 202
wait_workers 300
chk "40건 모두 끝남" "[ \$(( \$(count $Q/done) + \$(count $Q/failed) )) -eq 40 ]"
mo=$(max_overlap)
chk "동시에 돈 작업의 최대 $mo ≤ 3 (엄격)" "[ $mo -le 3 ]"
chk "상한 때문에 기다린 기록이 있음 (상한이 실제로 묶었다)" "grep -qE '상한 3 초과|claims 3 / 상한 3' $(WLOG 201) $(WLOG 202)"

echo; echo "=== C2. 죽은 worker 의 claim 3개가 상한 3을 다 채움 → 새 worker 가 넘겨받음 ==="
reset_queue; echo 3 > "$Q/max_inflight"
for t in "${TIDS[0]}" "${TIDS[1]}" "${TIDS[2]}"; do
    mkdir -p "$Q/claims/$t"; echo "801.pbs 1 deadnode $(date -Is)" > "$Q/claims/$t/owner"; touch -d '1 hour ago' "$Q/claims/$t/owner"
    echo "$t" >> "$Q/workers/801.claims"
    echo "start slot=1 node=deadnode deadline=0 gen=1 job=801 t=$(( $(date +%s) - 3600 ))" >> "$Q/attempts/$t"
done
echo "gen=1 size=0-999 slots=4 nc=1 node=deadnode start=0 deadline=0" > "$Q/workers/801"
touch -d '1 hour ago' "$Q/workers/801.alive"
start_worker 802
wait_workers 200
chk "40건 모두 끝남 (예전 판은 상한에 막혀 0건)" "[ \$(count $Q/done) -eq 40 ]"
chk "죽은 claim 3개를 넘겨받음" "[ \$(grep -c 'stale claim 인계' $(WLOG 802)) -eq 3 ]"
chk "상한 3 은 지킴" "[ \$(max_overlap) -le 3 ]"

echo; echo "=== D. 쿼터 문턱 ==="
reset_queue; echo 90000 > "$T/files_used"
start_worker 301
sleep 5
chk "파일 90% 일 때 claim 0" "[ \$(count $Q/claims) -eq 0 ] && [ ! -s $T/runlog ]"
chk "대기 사유에 계산이 보임 (all 세대: 사용량 + 새 반응 몫)" "grep -q '새 반응 1×' $(WLOG 301)"
echo 50000 > "$T/files_used"; sleep 8
chk "50% 로 내리면 진행" "[ -s $T/runlog ]"
touch "$Q/STOP"; wait_workers 60; rm -f "$Q/STOP"
reset_queue; touch "$T/lfs_broken"
start_worker 311
sleep 4
chk "lfs 가 안 되고 quota.txt 도 없으면 claim 0 (안전한 쪽)" "[ ! -s $T/runlog ]"
echo "2000 100000 1000 10000000 $(date +%s)" > "$Q/quota.txt"; sleep 8
chk "로그인 노드가 적어 둔 quota.txt 로 진행" "[ -s $T/runlog ] && grep -q 'quota.txt' $(WLOG 311)"
touch "$Q/STOP"; wait_workers 60; rm -f "$Q/STOP"

echo; echo "=== D2. all 세대는 진행 중 반응의 몫을 두 번 세지 않는다 (limited 세대는 그대로 보수적) ==="
reset_queue; echo 80000 > "$T/files_used"; printf '%s slow\n' "${TIDS[@]}" > "$T/behavior"
start_worker 321 ROW_GROWTH_FILES=2000
sleep 6
chk "all: 파일 80% · 몫 2000 이어도 칸 4개 모두 잡음 (예전 식이면 2개)" "[ \$(count $Q/claims) -eq 4 ]"
touch "$Q/STOP_NOW"; wait_workers 60; rm -f "$Q/STOP" "$Q/STOP_NOW"
reset_queue; echo 100 > "$Q/max_inflight"; echo 80000 > "$T/files_used"; printf '%s slow\n' "${TIDS[@]}" > "$T/behavior"
start_worker 331 ROW_GROWTH_FILES=2000
sleep 6
chk "limited: 진행 중 반응 몫까지 더해 2개만" "[ \$(count $Q/claims) -eq 2 ] && grep -q '(진행 2+1)×2000' $(WLOG 331)"
touch "$Q/STOP_NOW"; wait_workers 60; rm -f "$Q/STOP" "$Q/STOP_NOW"

echo; echo "=== E. STOP ==="
reset_queue; echo "시험 STOP" > "$Q/STOP"
start_worker 401
wait_workers 30
chk "STOP 이면 claim 0" "[ ! -s $T/runlog ]"

echo; echo "=== E2. STOP_NOW — 도는 계산을 멈추고 claim 은 남긴다 ==="
reset_queue; for t in "${TIDS[@]}"; do echo "$t slow"; done > "$T/behavior"
start_worker 451
sleep 4
echo "시험 STOP_NOW" > "$Q/STOP_NOW"
wait_workers 60
nrun=$(grep -c ' start ' "$T/runlog")
chk "멈추기 전에 돌던 것이 있었다 ($nrun)" "[ $nrun -ge 1 ]"
chk "멈춘 반응은 끝나지 않음 (end 기록 0)" "[ \$(grep -c ' end ' $T/runlog) -eq 0 ]"
chk "claim 은 남김 ($nrun 개)" "[ \$(count $Q/claims) -eq $nrun ]"
chk "done·failed 0" "[ \$(count $Q/done) -eq 0 ] && [ \$(count $Q/failed) -eq 0 ]"
chk "시도 기록에 reason=stop" "[ \$(grep -l 'reason=stop' $Q/attempts/T* 2>/dev/null | wc -l) -eq $nrun ]"
sleep 1
chk "반응 프로세스가 남지 않음" "! pgrep -f '$T/bin/fake_run_task.sh' >/dev/null"
rm -f "$Q/STOP_NOW"

echo; echo "=== F. 세대 교대: 세대 1 을 벽시계처럼 통째로 죽임 → close → 세대 2 ==="
reset_queue; printf '%s slow\n' "${TIDS[@]:0:12}" > "$T/behavior"
GEN=1 start_worker 501; GEN=1 start_worker 502
sleep 6
kill_job 501; kill_job 502
ncut=$(count "$Q/claims")
chk "세대 1 이 잘렸을 때 claim 이 남음 ($ncut)" "[ $ncut -ge 1 ]"
: > "$T/alive.txt"
ALIVE_AGE_S=0 cyc close --gen 1 --alive "$T/alive.txt" > "$T/close1.log" 2>&1
chk "close: claim 을 모두 지움" "[ \$(count $Q/claims) -eq 0 ]"
chk "close: 잘린 반응마다 시도 기록 reason=killed" "[ \$(grep -l 'reason=killed' $Q/attempts/T* 2>/dev/null | wc -l) -eq $ncut ]"
chk "close: worker 등록부를 gen/1/workers.tsv 로 요약하고 지움" "[ -s $Q/gen/1/workers.tsv ] && [ -z \"\$(ls $Q/workers)\" ]"
GEN=2 start_worker 511; GEN=2 start_worker 512
wait_workers 300
chk "세대 2 가 40건 모두 끝냄" "[ \$(count $Q/done) -eq 40 ]"
chk "중복 실행 0" "[ ! -s $T/violations ]"
chk "잘린 반응을 이어 감 (resume 기록)" "grep -q ' resume ' $T/runlog"

echo; echo "=== F2. 진전 없이 두 세대 연달아 잘린 반응 → parked ==="
reset_queue; echo "${TIDS[0]} hang" > "$T/behavior"          # 나머지는 1~3초짜리 — 잘려도 다음 세대에 바로 끝난다
export D1_PARK_MIN_H=0.0005                       # 시험: 1.8초 이상 돌고 잘리면 센다
for g in 1 2; do
    GEN=$g SLOTS=2 start_worker $((600+g))
    sleep 5; kill_job $((600+g))
    : > "$T/alive.txt"; ALIVE_AGE_S=0 cyc close --gen $g --alive "$T/alive.txt" > "$T/close_f2_$g.log" 2>&1
done
chk "두 번 잘린 hang 반응이 parked" "[ -f $Q/parked/${TIDS[0]} ]"
chk "한 번만 잘린 반응은 parked 아님" "[ \$(count $Q/parked) -eq 1 ]"
chk "parked 사유: 진전 없이 2번 잘림" "grep -q '진전 없이 2번' $Q/parked/${TIDS[0]}"
n0=$(grep -c " start ${TIDS[0]} " "$T/runlog")
GEN=3 SLOTS=2 start_worker 603
sleep 4; kill_job 603
chk "세대 3 은 parked 반응을 잡지 않음" "[ \$(grep -c \" start ${TIDS[0]} \" $T/runlog) -eq $n0 ]"
( cd "$RUN_DIR" && python3 cycle_tools.py attempts "${TIDS[0]}" --config "$T/config.yaml" --queue "$Q" ) > "$T/att.log" 2>&1
chk "attempts 명령이 시도 2번 · 진전 없음을 보여 줌" "grep -q '시도 2번' $T/att.log && grep -q '진전 없음' $T/att.log"
unset D1_PARK_MIN_H

echo; echo "=== G. rc≠0 만 나는 노드 ==="
reset_queue; for t in "${TIDS[@]}"; do echo "$t infra"; done > "$T/behavior"
start_worker 701
wait_workers 60
nf=$(count "$Q/failed")
chk "노드 차단: failed 가 3~6건에서 멈춤 ($nf)" "[ $nf -ge 3 ] && [ $nf -le 6 ]"
chk "badnode 기록" "ls $Q/log/badnode.* >/dev/null 2>&1"

echo; echo "=== H2. 같은 사유 pipeline 3건 → 중간 점검이 STOP (+ STOP_NOW) ==="
reset_queue; for i in 0 1 2; do echo "${TIDS[$i]} infra"; done > "$T/behavior"
SLOTS=2 start_worker 801; start_worker 802
wait_workers 240
chk "STOP 이 생김 (pipeline)" "[ -f $Q/STOP ] && grep -q 'pipeline' $Q/STOP"
chk "STOP_NOW 는 없음 (config run.interim_stop_kills: false — §9.4 대로 도는 계산은 끝까지)" "[ ! -f $Q/STOP_NOW ]"

echo; echo "=== I. 중간 점검이 실패하면 → done 으로 적지 않음, 3번 실패하면 STOP ==="
reset_queue; echo x > "$T/not_a_dir"
RESULTS="$T/not_a_dir/results" start_worker 901
wait_workers 240
chk "10.done 없음 (실패를 통과로 적지 않음)" "[ ! -e $Q/interim/10.done ]"
chk "실패 횟수 기록 ≥ 3" "[ \$(cat $Q/interim/10.fails 2>/dev/null || echo 0) -ge 3 ]"
chk "STOP: 중간 점검 실패" "[ -f $Q/STOP ] && grep -qE '중간 점검 (early10|10) 이 3번 실패' $Q/STOP"
chk "잠금이 남지 않음" "[ ! -e $Q/interim/running ]"

echo; echo "=== J. 거두기 ==="
reset_queue; printf '%s sci\n' "${TIDS[3]}" > "$T/behavior"; printf '%s infra\n' "${TIDS[8]}" >> "$T/behavior"
start_worker 951; start_worker 952
wait_workers 240
nd=$(count "$Q/done")
harvest --dry-run > "$T/h_dry.log" 2>&1
chk "dry-run 은 아무것도 지우지 않음" "[ \$(ls $T/scratch/jobs | wc -l) -eq 40 ] && [ ! -d $T/outbox ] || [ -z \"\$(ls $T/outbox 2>/dev/null)\" ]"
harvest --gen 1 --bundle-size 15 > "$T/h1.log" 2>&1; hrc=$?
chk "rc=0" "[ $hrc -eq 0 ]"
nb=$(ls "$T/outbox"/*.tar 2>/dev/null | wc -l)
chk "묶음 3개 ($nd 건 ÷ 15)" "[ $nb -eq 3 ]"
chk "sha256sum -c 통과" "( cd $T/outbox && for f in *.sha256; do sha256sum -c --quiet \$f || exit 1; done )"
chk "장부: 거둔 반응 $nd 줄 · 묶음 3줄" "[ \$(( \$(wc -l < $T/ledger/harvested.tsv) - 1 )) -eq $nd ] && [ \$(( \$(wc -l < $T/ledger/bundles.tsv) - 1 )) -eq 3 ]"
chk "요약 묶음 3개 (/home01 에 둘 것)" "[ \$(ls $T/ledger/summary/*.small.tar | wc -l) -eq 3 ]"
chk "거둔 반응의 원본·로그·시도 기록은 지움, 실패한 것은 남김" "[ \$(ls $T/scratch/jobs | wc -l) -eq 1 ] && [ -d $T/scratch/jobs/${TIDS[8]} ] && [ ! -e $Q/log/${TIDS[0]}.log ] && [ ! -e $Q/attempts/${TIDS[0]} ]"
chk "harvested.list 에 $nd 개" "[ \$(sort -u $Q/harvested.list | wc -l) -eq $nd ]"
tar -tf "$(ls "$T"/outbox/*.tar | head -1)" > "$T/b1.list"
chk "묶음 안에 archive.tgz · label.json · 반응 로그가 다 있음" "grep -qx 'jobs/${TIDS[0]}/archive.tgz' $T/b1.list && grep -qx 'jobs/${TIDS[0]}/label.json' $T/b1.list && grep -qx 'logs/${TIDS[0]}.log' $T/b1.list"
chk "TS 없음 반응은 no_ts 로 장부에" "grep -P '^${TIDS[3]}\t' $T/ledger/harvested.tsv | grep -q no_ts"
harvest --gen 1 > "$T/h2.log" 2>&1
chk "두 번째 거두기는 거둘 것 0" "grep -q '거둘 반응 0건' $T/h2.log && [ \$(ls $T/outbox/*.tar | wc -l) -eq 3 ]"
# 다음 세대: 장부·harvested.list 가 있어도 done 표시가 지워졌다고 가정 (15일 삭제 흉내)
rm -f "$Q"/done/*; n0=$(grep -c ' start ' "$T/runlog")
GEN=2 start_worker 961
wait_workers 60
chk "done 표시가 지워져도 거둔 반응은 다시 돌리지 않음 (harvested.list)" "[ \$(grep -c ' start ' $T/runlog) -eq $n0 ]"
# 끊김 복구: 장부에 없는 묶음(가짜) · 장부에 있는데 원본이 남은 반응
cp "$(ls "$T"/outbox/*.tar | head -1)" "$T/outbox/d1_19990101_g01_999.tar"
mkdir -p "$T/scratch/jobs/${TIDS[0]}"; echo stale > "$T/scratch/jobs/${TIDS[0]}/x"
harvest --gen 1 > "$T/h3.log" 2>&1
chk "복구: 장부에 없는 묶음을 지움" "[ ! -e $T/outbox/d1_19990101_g01_999.tar ] && grep -q '장부에 없는 묶음' $T/h3.log"
chk "복구: 장부에 있는데 남은 원본을 지움" "[ ! -e $T/scratch/jobs/${TIDS[0]} ] && grep -q '원본만 지운다' $T/h3.log"
mkdir -p "$Q/workers"; touch "$Q/workers/999.alive"
harvest --gen 1 > "$T/h4.log" 2>&1; hrc=$?
chk "살아 있는 worker 하트비트가 있으면 거두지 않음 (rc=2)" "[ $hrc -eq 2 ]"
rm -f "$Q/workers/999.alive"
( cd "$RUN_DIR" && python3 aggregate_run.py --final --config "$T/config.yaml" --manifest "$RUN_DIR/d1_manifest.csv" \
      --queue "$Q" --ledger "$T/ledger" --out "$T/final" ) > "$T/final.log" 2>&1; frc=$?
chk "--final: 장부의 요약으로 집계 (rc=0)" "[ $frc -eq 0 ] && [ -f $T/final/d1_status.csv ] && [ -f $T/final/labels_d1.json ]"
chk "--final: 거둔 반응의 분류가 d1_status.csv 에 (harvested 열)" "[ \$(python3 -c \"import csv; print(sum(1 for r in csv.DictReader(open('$T/final/d1_status.csv')) if r['harvested']))\") -eq $nd ]"
chk "--final: 라벨 $(( nd - 1 ))건 (TS 없음 1건 제외)" "python3 -c \"import json,sys; sys.exit(0 if len(json.load(open('$T/final/labels_d1.json')))==$(( nd - 1 )) else 1)\""

echo; echo "=== L. FIX1 §2 · §9: 코어 수가 다르면 돌지 않음 · 우선순위 상한 ==="
reset_queue
NC=2 start_worker 901
wait_workers 30
chk "NC=2 ≠ cpus_per_task 1 → claim 0 · 'cores mismatch'" "[ \$(count $Q/claims) -eq 0 ] && [ ! -s $T/runlog ] && grep -q 'cores mismatch: SLURM_CPUS_PER_TASK=2' $(WLOG 901)"
reset_queue
python3 - "$T/tasks.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for i, r in enumerate(rows):
    r["priority"] = "1" if i < 10 else "2"          # 앞 10건만 우선순위 1
w = csv.DictWriter(open(sys.argv[1], "w", newline=""), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
echo 1 > "$Q/max_priority"
start_worker 911
wait_workers 120
chk "max_priority=1 → 우선순위 1 인 10건만 돌림" "[ \$(( \$(count $Q/done) + \$(count $Q/failed) )) -eq 10 ]"
chk "  우선순위 2 는 claim 도 하지 않음" "! grep -q ' start ' <(grep -F -f <(awk -F, 'NR>11{print \$5}' $T/tasks.csv) $T/runlog)"
echo 2 > "$Q/max_priority"
start_worker 912
wait_workers 200
chk "max_priority=2 로 풀면 나머지 30건도 돌림" "[ \$(( \$(count $Q/done) + \$(count $Q/failed) )) -eq 40 ]"
python3 - "$T/tasks.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    r["priority"] = "1"
w = csv.DictWriter(open(sys.argv[1], "w", newline=""), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
rm -f "$Q/max_priority"

echo; echo "=== K. long 풀: normal 은 long 목록·parked 를 건너뛰고, long 은 그 목록만 (parked 포함) ==="
reset_queue
printf '%s\n' "${TIDS[0]}" "${TIDS[1]}" "${TIDS[2]}" "${TIDS[3]}" > "$Q/long.list"
echo "시험 park" > "$Q/parked/${TIDS[4]}"
mkdir -p "$Q/long"; python3 - "$T/tasks.csv" "$Q/long/tasks.csv" "${TIDS[0]}" "${TIDS[1]}" "${TIDS[2]}" "${TIDS[3]}" "${TIDS[4]}" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["task_id"] in sys.argv[3:]]
w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
start_worker 1101
wait_workers 240
nlong=0; for t in "${TIDS[0]}" "${TIDS[1]}" "${TIDS[2]}" "${TIDS[3]}" "${TIDS[4]}"; do grep -q " start $t " "$T/runlog" && nlong=$((nlong+1)); done
chk "normal worker 는 long 목록 4건 · parked 1건을 돌리지 않음" "[ $nlong -eq 0 ]"
chk "normal worker 는 나머지 35건을 끝냄" "[ \$(count $Q/done) -eq 35 ]"
chk "worker 등록부에 pool=normal" "grep -q 'pool=normal' $Q/gen/1/workers.tsv 2>/dev/null || grep -q 'pool=normal' $Q/workers/1101"
echo "1102 d1L R" >> "$T/jobs.txt"
( export PBS_JOBID="1102.pbs" TMPDIR="$T/tmp"; mkdir -p "$TMPDIR"
  env CONFIG="$T/config.yaml" TASKS="$Q/long/tasks.csv" MANIFEST="$RUN_DIR/d1_manifest.csv" POOL=long GEN=L \
      RUN_TASK="$T/bin/fake_run_task.sh" PACK="$PACKER" VERIFY_PY="$T/bin/fake_verify.py" QSTAT="$T/bin/qstat" LFS="$T/bin/lfs" \
      D1_PY=python3 RESULTS_DIR="$T/results" SLOTS=4 NC=1 WALL_H=120 SAFETY_H=0 HEARTBEAT_S=1 QUOTA_WAIT_S=1 QUOTA_CACHE_S=1 \
      WATCH_S=1 IDLE_WAIT_S=1 KILL_GRACE_S=1 SLOT_STAGGER_S=0.3 INTERIM_FIRST=1000 INTERIM_EVERY=1000 PROGRESS_EVERY_S=1 \
      setsid bash -c 'echo $$ > "$1"; exec bash "$2"' _ "$T/pid_1102" "$WORKER" ) &
sleep 1; wait_workers 240
nlong=0; for t in "${TIDS[0]}" "${TIDS[1]}" "${TIDS[2]}" "${TIDS[3]}" "${TIDS[4]}"; do [ -e "$Q/done/$t" ] && nlong=$((nlong+1)); done
chk "long worker 가 long 목록 4건 + parked 1건을 끝냄" "[ $nlong -eq 5 ] && [ \$(count $Q/done) -eq 40 ]"
chk "long worker 등록부에 pool=long" "grep -q 'pool=long' $Q/workers/1102"
chk "중복 실행 0" "[ ! -s $T/violations ]"

echo
echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
for f in "$T"/pid_*; do [ -s "$f" ] && kill_session "$(cat "$f")"; done
[ "$FAIL" -eq 0 ] && rm -rf "$T" || echo "시험 폴더를 남겨 둔다: $T"
exit $(( FAIL > 0 ))
