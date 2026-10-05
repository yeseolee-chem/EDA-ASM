#!/bin/bash
# =====================================================================
# test_main_submit.sh — nurion/main_submit.sh (canary · cycle · submit · stop · resume · status) 를
# 가짜 qstat/qsub/lfs 로 시험한다. 실제 큐·반응 폴더·장부·results 는 건드리지 않는다 (모두 $T 아래).
#
#   bash tests/test_main_submit.sh [main_submit.sh 경로]        (1~2분)
#
#   1 canary: 크기 구간마다 노드 1개 (d1c 4개, 구간별 칸 수가 -v 에 들어감), 세대 0
#   2 잡이 남아 있으면 cycle 은 아무것도 바꾸지 않음
#   3 세대 0 이 끝난 뒤 cycle: 잘린 반응 claim 정리 · 끝난 반응 거두기(outbox · 장부) · 세대 1 제출
#   4 다시 cycle (잡이 돌고 있음) → 거부, submit 은 계획을 넘겨 내지 않음
#   5 qsub 이 중간에 실패 → cycle 이 멈추고, submit 이 나머지만 채움 (중복 0)
#   6 STOP 이 있으면: 닫기·거두기는 하고 제출하지 않음. resume 뒤 cycle 이 제출
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
MS=${1:-$RUN_DIR/nurion/main_submit.sh}
T=${TMPDIR:-/tmp}/d1_mstest.$$
rm -rf "$T"; mkdir -p "$T/bin" "$T/scratch/jobs"
case "$T" in /scratch/e1977a01/d1_scratch*|/scratch/e1977a01/d1_run*|/home01/*) echo "시험 폴더가 실제 경로 안이다: $T"; exit 2;; esac
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1  ($2)"; fi; }

cat > "$T/bin/qstat" <<'SH'
#!/bin/bash
[ -f "$FAKE/qstat_down" ] && { echo "qstat: cannot connect to server pbs (errno=111)" >&2; exit 2; }
[ "${1:-}" = "-B" ] && { echo "Server  Max Tot Que Run"; exit 0; }
echo "pbs:"; echo
echo "Job ID               Username Queue    Jobname    SessID NDS TSK Memory Time  S Time"
echo "-------------------- -------- -------- ---------- ------ --- --- ------ ----- - -----"
[ -f "$FAKE/jobs.txt" ] && awk '{printf "%s.pbs   e1977a01 normal   %-10s  1  1  68  --  48:00 %s 00:01\n", $1, $2, $3}' "$FAKE/jobs.txt"
exit 0
SH
cat > "$T/bin/qsub" <<'SH'
#!/bin/bash
# 가짜 qsub: $FAKE/qsub_fail_after 가 있으면 그만큼 성공한 뒤 실패한다
n=$(( $(cat "$FAKE/next_id" 2>/dev/null || echo 900000) + 1 ))
if [ -f "$FAKE/qsub_fail_after" ] && [ "$(wc -l < "$FAKE/qsub_calls.txt" 2>/dev/null || echo 0)" -ge "$(cat "$FAKE/qsub_fail_after")" ]; then
    echo "qsub: Maximum number of jobs already in queue" >&2; exit 38
fi
echo $n > "$FAKE/next_id"
name=d1w; for ((i=1; i<=$#; i++)); do [ "${!i}" = "-N" ] && { j=$((i+1)); name=${!j}; }; done
echo "$n $name Q" >> "$FAKE/jobs.txt"
echo "$*" >> "$FAKE/qsub_calls.txt"
echo "$n.pbs"
SH
cat > "$T/bin/lfs" <<'SH'
#!/bin/bash
f=$(cat "$FAKE/files_used" 2>/dev/null || echo 1000); l=$(cat "$FAKE/files_limit" 2>/dev/null || echo 100000000)
echo "Disk quotas for usr e1977a01 (uid 1):"
echo "     Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace"
echo "       /scratch    1000  10000000 10000000       -   $f  $l  $l       -"
SH
cat > "$T/env.sh" <<'SH'
export D1_PY=python3
SH
chmod +x "$T/bin/"*
python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T/scratch" "$T/ledger" "$T/outbox" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["scratch"] = sys.argv[3]
c["run"]["ledger_dir"] = sys.argv[4]; c["run"]["outbox_dir"] = sys.argv[5]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY
export FAKE=$T PATH="$T/bin:$PATH" D1P_CONFIG=$T/config.yaml D1_ENV_SH=$T/env.sh D1_RESULTS=$T/results \
       D1_PREFLIGHT=true QSTAT=$T/bin/qstat QSUB=$T/bin/qsub LFS=$T/bin/lfs QSUB_PAUSE=0 ALIVE_AGE_S=0 \
       D1_WORKER_PBS=$RUN_DIR/nurion/worker.pbs
mkdir -p "$T/pilot_target"; ln -s "$T/pilot_target" "$T/d1_autode_pilot"; touch -h -d '10 days ago' "$T/d1_autode_pilot"
export D1_PILOT_LINK=$T/d1_autode_pilot
Q=$T/scratch/queue
# 실제 큐·장부가 시험 중에 바뀌지 않았는지: 시험 전후의 목록·내용 요약을 비교한다 (본실험이 도는 중에도 돌릴 수 있게)
real_state() { ( cd /scratch/e1977a01/d1_scratch/queue 2>/dev/null && cat gen/current submissions.log 2>/dev/null; ls gen 2>/dev/null
                 cat /home01/e1977a01/d1_ledger/harvested.tsv /home01/e1977a01/d1_ledger/bundles.tsv 2>/dev/null ) | md5sum; }
REAL0=$(real_state)
ms() { bash "$MS" "$@" > "$T/ms.log" 2>&1; local rc=$?; cat "$T/ms.log" >> "$T/ms_all.log"; return $rc; }
nq() { wc -l < "$T/qsub_calls.txt" 2>/dev/null || echo 0; }

# 끝난 반응 하나를 흉내 낸다 (정리까지 된 상태)
fake_done() {   # $1 = task/job id, $2 = ok|no_ts
    local jd=$T/scratch/jobs/$1; mkdir -p "$jd/x"
    for st in ts stereo ref inputs sp; do echo x > "$jd/.done_$st"; done
    if [ "$2" = ok ]; then echo x > "$jd/.done_label"; echo '{"barrier_kcal": 1}' > "$jd/label.json"
        echo '{"pass": true}' > "$jd/verify.json"; else rm -f "$jd"/.done_*; echo "autodE found no transition state" > "$jd/.fail_ts"; echo '{"orca_abnormal": false}' > "$jd/engine_scan.json"; fi
    echo hello > "$jd/x/a.out"; ( cd "$jd" && tar -czf archive.tgz x && rm -rf x ); echo '{}' > "$jd/.packed"
    echo "900001 node 10 $(date -Is)" > "$Q/done/$1"; echo "log $1" > "$Q/log/$1.log"
}

echo "=== 1. canary"
ms canary; rc=$?
chk "rc=0" "[ $rc -eq 0 ]"
NC0=$(python3 -c "
import csv, math, yaml
c = yaml.safe_load(open('$T/config.yaml')); m = {r['job_id']: int(r['n_heavy']) for r in csv.DictReader(open('$RUN_DIR/d1_manifest.csv'))}
t = [m[r['job_id']] for r in csv.DictReader(open('$RUN_DIR/canary_tasks.csv'))]
print(sum(math.ceil(sum(b['min'] <= h <= b['max'] for h in t) / b['slots']) for b in c['run']['bands']))")
chk "d1c $NC0 개 제출 (구간마다 ⌈8 / 칸⌉)" "[ \$(nq) -eq $NC0 ] && [ \$(grep -c ' d1c Q' $T/jobs.txt) -eq $NC0 ]"
chk "구간별 칸 수가 -v 에 (8·8·6·4, 반응당 8코어 — FIX1 §2)" "grep -q 'SLOTS=8,NC=8,WALL_H=48,SIZE_MIN=0,SIZE_MAX=14' $T/qsub_calls.txt && grep -q 'SLOTS=6,NC=8,WALL_H=48,SIZE_MIN=20' $T/qsub_calls.txt && grep -q 'SLOTS=4,NC=8,WALL_H=48,SIZE_MIN=25' $T/qsub_calls.txt"
chk "카나리아 작업 목록 · 세대 0" "grep -q 'GEN=0' $T/qsub_calls.txt && grep -q 'TASKS=$RUN_DIR/canary_tasks.csv' $T/qsub_calls.txt && [ \"\$(cat $Q/gen/current)\" = 0 ]"
chk "worker.pbs 를 제출" "grep -q 'nurion/worker.pbs' $T/qsub_calls.txt"
ms canary; rc=$?
chk "카나리아를 두 번 낼 수 없음" "[ $rc -ne 0 ] && [ \$(nq) -eq $NC0 ]"

echo "=== 2. 잡이 남아 있으면 cycle 은 아무것도 바꾸지 않음"
mapfile -t CT < <(awk -F, 'NR>1{print $1}' "$RUN_DIR/canary_tasks.csv")
mkdir -p "$Q/claims/${CT[5]}"; echo "900003.pbs 1 n $(date -Is)" > "$Q/claims/${CT[5]}/owner"
fake_done "${CT[0]}" ok; fake_done "${CT[1]}" no_ts
ms cycle; rc=$?
chk "rc≠0 · '아직 worker 잡이' · claim·done 그대로" "[ $rc -ne 0 ] && grep -q '아직 worker 잡이' $T/ms.log && [ -d $Q/claims/${CT[5]} ] && [ -d $T/scratch/jobs/${CT[0]} ] && [ \$(nq) -eq $NC0 ]"

echo "=== 3. 세대 0 이 끝난 뒤 cycle"
: > "$T/jobs.txt"                                        # 카나리아 잡이 모두 끝났다
# 잔재 규칙(FIX1 §2): 세대 0 은 지문이 없다 → 끝나지 않은 폴더는 jobs_stale/ 로. T02935 는 예외, 끝난 폴더는 그대로
mkdir -p "$T/scratch/jobs/${CT[6]}/ts"; echo x > "$T/scratch/jobs/${CT[6]}/ts.tar"; echo "start gen=0" > "$Q/attempts/${CT[6]}"
mkdir -p "$T/scratch/jobs/T02935/ts"
mkdir -p "$T/scratch/jobs/${CT[7]}"; echo "autodE found no transition state" > "$T/scratch/jobs/${CT[7]}/.fail_ts"
echo 1000 > "$T/files_used"; echo 100000000 > "$T/files_limit"
ms cycle; rc=$?
chk "rc=0" "[ $rc -eq 0 ]"
chk "세대 0 닫힘 · 잘린 반응의 claim 지움 · 시도 기록" "[ -f $Q/gen/0/closed ] && [ ! -e $Q/claims/${CT[5]} ] && grep -q 'reason=killed' $Q/attempts/${CT[5]}"
chk "끝난 2건을 거둠 → outbox 묶음 1개 + sha256 통과" "[ \$(ls $T/outbox/*.tar 2>/dev/null | grep -vc workerlogs) -eq 1 ] && ( cd $T/outbox && sha256sum -c --quiet *.sha256 )"
chk "장부 2줄 · 원본 지움" "[ \$(( \$(wc -l < $T/ledger/harvested.tsv) - 1 )) -eq 2 ] && [ ! -e $T/scratch/jobs/${CT[0]} ]"
chk "quota.txt · 코드 백업" "[ -s $Q/quota.txt ] && [ -f $T/ledger/code_backup/worker_pool.sh ]"
n1=$(awk -F'\t' 'NR>1{s+=$6} END{print s+0}' "$Q/gen/1/plan.tsv")
chk "cycle 이 저장소 링크를 새로 만듦 (같은 대상, 15일 삭제 대비)" "[ \"\$(readlink $T/d1_autode_pilot)\" = $T/pilot_target ] && [ \$(stat -c %Y $T/d1_autode_pilot) -gt \$(( \$(date +%s) - 600 )) ]"
chk "큰 분자 구간부터 제출" "[ \"\$(head -1 $Q/gen/1/jobs.tsv | cut -f2)\" = \"\$(awk -F'\\t' 'NR>1 && \$6>0 {m=\$1} END{print m}' $Q/gen/1/plan.tsv)\" ]"
chk "세대 1: 남은 반응 전부 · 모두 한꺼번에 방식 · 노드 $n1 개 제출" "[ \"\$(cat $Q/gen/current)\" = 1 ] && [ \$(( \$(nq) - NC0 )) -eq $n1 ] && [ \$(wc -l < $Q/gen/1/jobs.tsv) -eq $n1 ] && grep -q '방식 all' $T/ms.log"
want1=$(python3 -c "
import csv
t=[r for r in csv.DictReader(open('$RUN_DIR/tasks_m1.csv')) if int(r['priority'])<=1]
print(len([r for r in t if r['task_id'] not in ('${CT[0]}','${CT[1]}')]))")
chk "세대 1 의 남은 반응 = tasks_m1.csv 의 우선순위 0·1 ($want1, 거둔 것 제외)" "[ \$(awk -F'\t' 'NR>1{s+=\$5} END{print s+0}' $Q/gen/1/plan.tsv) -eq $want1 ]"
chk "본실험 잡은 d1w · tasks_m1.csv · GEN=1 · NC=8" "[ \$(grep -c ' d1w Q' $T/jobs.txt) -eq $n1 ] && grep -q 'GEN=1,' $T/qsub_calls.txt && grep -q 'TASKS=$RUN_DIR/tasks_m1.csv' $T/qsub_calls.txt && ! grep 'GEN=1,' $T/qsub_calls.txt | grep -qv 'NC=8,'"
chk "우선순위 상한 1 (보류 판정 전, FIX1 §9)" "[ \"\$(cat $Q/max_priority)\" = 1 ] && grep -q '보류 판정: 대기' $T/ms.log"
chk "잔재 규칙: 끝나지 않은 ${CT[6]} → jobs_stale/ · 시도 기록도 옮김" "[ -d $T/scratch/jobs_stale/${CT[6]}_\$(date +%Y%m%d) ] && [ ! -e $T/scratch/jobs/${CT[6]} ] && [ ! -e $Q/attempts/${CT[6]} ] && [ -f $Q/gen/1/fingerprint.json ]"
chk "  T02935 (FIX1 §2 예외) 와 끝난 ${CT[7]} 은 그대로" "[ -d $T/scratch/jobs/T02935 ] && [ -f $T/scratch/jobs/${CT[7]}/.fail_ts ] && grep -q 'T02935' $T/ms.log"
chk "초기 점검(10건): 새 작업이 아직 없다 (rc 3, 제출은 함)" "grep -q '초기 점검(10건): 새로 끝난 작업이 아직' $T/ms.log"
chk "max_inflight 는 묶지 않는 값" "[ \$(cat $Q/max_inflight) -ge 11596 ]"

echo "=== 4. 다시 cycle → 거부 · submit 은 넘겨 내지 않음"
ms cycle; rc=$?
chk "cycle 거부" "[ $rc -ne 0 ] && grep -q '아직 worker 잡이' $T/ms.log"
n0=$(nq); ms submit; rc=$?
chk "submit: 이미 다 냈으니 0개" "[ $rc -eq 0 ] && [ \$(nq) -eq $n0 ] && grep -q '제출 0 개' $T/ms.log"

echo "=== 5. qsub 이 중간에 실패 → submit 이 나머지만"
: > "$T/jobs.txt"; ms cycle --no-submit > /dev/null; rc=$?
chk "cycle --no-submit: 닫기·거두기만 (제출 0)" "[ $rc -eq 0 ] && [ \$(nq) -eq $n0 ] && [ -f $Q/gen/1/closed ]"
: > "$T/jobs.txt"; echo $(( n0 + 5 )) > "$T/qsub_fail_after"
ms cycle; rc=$?
chk "세대 2: 5개 내고 qsub 실패로 멈춤 (rc≠0)" "[ $rc -ne 0 ] && [ \$(wc -l < $Q/gen/2/jobs.tsv) -eq 5 ] && grep -q '3번 연달아 실패' $T/ms.log"
rm -f "$T/qsub_fail_after"
n2=$(awk -F'\t' 'NR>1{s+=$6} END{print s+0}' "$Q/gen/2/plan.tsv")
ms submit; rc=$?
chk "submit 이 나머지만 채움 (모두 $n2 개, 중복 0)" "[ $rc -eq 0 ] && [ \$(wc -l < $Q/gen/2/jobs.tsv) -eq $n2 ] && [ \$(cut -f1 $Q/gen/2/jobs.tsv | sort -u | wc -l) -eq $n2 ]"
chk "세대 2: 지문이 같으면 잔재 규칙이 아무것도 옮기지 않음" "grep -q '잔재 규칙: 설정·스크립트·환경이 지난 세대와 같다' $T/ms_all.log"

echo "=== 6. STOP 이 있으면 제출하지 않음"
: > "$T/jobs.txt"; ms stop "시험 STOP"
fake_done "${CT[2]}" ok
n3=$(nq); ms cycle; rc=$?
chk "STOP: 닫기·거두기는 함, 제출 0" "[ $rc -eq 0 ] && [ -f $Q/gen/2/closed ] && [ ! -e $T/scratch/jobs/${CT[2]} ] && [ \$(nq) -eq $n3 ] && grep -q 'STOP 이 있다' $T/ms.log"
ms resume; ms cycle; rc=$?
chk "resume 뒤 cycle → 세대 3 제출" "[ $rc -eq 0 ] && [ \"\$(cat $Q/gen/current)\" = 3 ] && [ \$(nq) -gt $n3 ] && [ -s $Q/log/stop_history.log ]"
ms status; rc=$?
chk "status 가 돈다" "[ $rc -eq 0 ] && grep -q '세대 3' $T/ms.log"
chk "실제 큐·장부는 그대로 (시험 전후 비교)" "[ \"\$(real_state)\" = \"$REAL0\" ]"

echo "=== 7. qstat 이 안 되면 아무것도 하지 않음"
: > "$T/jobs.txt"; touch "$T/qstat_down"; n4=$(nq)
ms cycle; rc=$?
chk "qstat 실패 → rc≠0 · 제출 0 · 세대 그대로" "[ $rc -ne 0 ] && [ \$(nq) -eq $n4 ] && [ \"\$(cat $Q/gen/current)\" = 3 ] && grep -q 'qstat' $T/ms.log"
rm -f "$T/qstat_down"

echo "=== 8. long 풀 (long 큐 120시간): 가장 큰 분자 + parked → d1L, normal 세대는 그 목록을 건너뜀"
python3 - "$T/config.yaml" <<'PY'
import sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p)); c["run"]["long_pool"] = {"enabled": True, "jobs": 2, "slots": 8, "walltime_h": 120}
yaml.safe_dump(c, open(p, "w"), sort_keys=False, allow_unicode=True)
PY
: > "$T/jobs.txt"; rm -f "$Q/STOP" "$Q/STOP_NOW"
mapfile -t ALL < <(awk -F, 'NR>1 && $3<=1 {print $1}' "$RUN_DIR/tasks_m1.csv")
P1=${ALL[100]}; P2=${ALL[200]}; echo "시험 park" > "$Q/parked/$P1"; echo "시험 park" > "$Q/parked/$P2"
g0=$(cat "$Q/gen/current"); n5=$(nq)
ms cycle; rc=$?
g1=$(cat "$Q/gen/current")
chk "cycle rc=0 · long 목록 16건 (parked 2 + 큰 분자 14)" "[ $rc -eq 0 ] && [ \$(grep -c . $Q/long.list) -eq 16 ] && grep -qx $P1 $Q/long.list && grep -qx $P2 $Q/long.list"
chk "d1L 잡 2개: -q long · walltime 120 · POOL=long · long/tasks.csv" "[ \$(grep -c -- '-N d1L -q long -l walltime=120:00:00' $T/qsub_calls.txt) -eq 2 ] && grep -q 'POOL=long,SLOTS=8' $T/qsub_calls.txt && grep -q 'TASKS=$Q/long/tasks.csv' $T/qsub_calls.txt"
chk "long 목록은 큰 분자부터 (1단계 최대 24) · 우선순위 2·3 없음" "[ \$(python3 -c \"import csv; m={r['job_id']:int(r['n_heavy']) for r in csv.DictReader(open('$RUN_DIR/d1_manifest.csv'))}; t=[r for r in csv.DictReader(open('$Q/long/tasks.csv'))]; print(max(m[r['job_id']] for r in t[:3]))\") -ge 23 ] && ! awk -F, 'NR>1 && \$3>1' $Q/long/tasks.csv | grep -q ."
nlong=$(grep -c . "$Q/long.list"); np=$(awk -F'\t' 'NR>1{s+=$5} END{print s+0}' "$Q/gen/$g0/plan.tsv"); nn=$(awk -F'\t' 'NR>1{s+=$5} END{print s+0}' "$Q/gen/$g1/plan.tsv")
chk "normal 세대 $g1 의 남은 반응 = 앞 세대 $np − parked 2 − long 14 = $nn" "[ $nn -eq \$(( np - 2 - 14 )) ]"
# normal 잡이 끝나고 d1L 잡은 아직 돈다 → cycle 은 진행, d1L 의 claim 과 하트비트는 건드리지 않는다
awk '$2=="d1L"' "$T/jobs.txt" > "$T/jobs.l" && mv "$T/jobs.l" "$T/jobs.txt"; sed -i 's/ Q$/ R/' "$T/jobs.txt"
L1=$(head -1 "$T/jobs.txt" | cut -d' ' -f1); LT=$(head -1 "$Q/long.list")
mkdir -p "$Q/claims/$LT" "$Q/workers"; echo "$L1.pbs 1 longnode $(date -Is)" > "$Q/claims/$LT/owner"
echo "gen=L pool=long size=0-999 slots=8" > "$Q/workers/$L1"; touch "$Q/workers/$L1.alive"
fake_done "${CT[3]}" ok
n6=$(nq); ms cycle; rc=$?
chk "d1L 이 돌아도 cycle 진행 (rc=0) · 그 claim 은 남김 · 거두기도 함" "[ $rc -eq 0 ] && [ -d $Q/claims/$LT ] && [ ! -e $T/scratch/jobs/${CT[3]} ] && ! grep -q '아직 worker 잡이' $T/ms.log"
chk "살아 있는 d1L 2개 = 한도 2 → long 잡을 더 내지 않음" "[ \$(grep -c -- '-N d1L' $T/qsub_calls.txt) -eq 2 ]"
ms long; rc=$?
chk "long 명령도 한도를 지킴 (추가 0)" "[ $rc -eq 0 ] && [ \$(grep -c -- '-N d1L' $T/qsub_calls.txt) -eq 2 ] && grep -q 'long 잡 0개\|long 잡 제출 0 개' $T/ms.log"
ms status; chk "status 에 long 풀 줄 · S0 · D0 대조 · 우선순위 상한" "grep -q 'long 풀: 켜짐' $T/ms.log && grep -q 'S0: ' $T/ms.log && grep -q '우선순위 상한 1' $T/ms.log"

echo "=== 9. d0check (FIX1 §4.2): C0020 · C0105 를 jobs_pilot_v1/ 로 옮기고 d1v 잡 하나 (빈 폴더에서, 8코어)"
: > "$T/jobs.txt"
for j in C0020 C0105; do mkdir -p "$T/scratch/jobs/$j"; echo '{"barrier_kcal": 1}' > "$T/scratch/jobs/$j/label.json"; echo x > "$T/scratch/jobs/$j/.done_label"; done
n7=$(nq); ms d0check; rc=$?
chk "rc=0 · 1코어 결과를 jobs_pilot_v1/ 로 · jobs/ 는 비움" "[ $rc -eq 0 ] && [ -f $T/scratch/jobs_pilot_v1/C0020/label.json ] && [ -f $T/scratch/jobs_pilot_v1/C0105/.done_label ] && [ ! -e $T/scratch/jobs/C0020 ]"
chk "d1v 잡 1개: d0check_tasks.csv · pilot_manifest.csv · SLOTS=2 · NC=8 · 12시간" "[ \$(nq) -eq \$(( n7 + 1 )) ] && tail -1 $T/qsub_calls.txt | grep -q -- '-N d1v -l walltime=12:00:00' && tail -1 $T/qsub_calls.txt | grep -q 'GEN=V,SLOTS=2,NC=8,WALL_H=12' && tail -1 $T/qsub_calls.txt | grep -q 'TASKS=$RUN_DIR/d0check_tasks.csv,MANIFEST=$RUN_DIR/pilot_manifest.csv' && [ -s $Q/gen/V/jobs.tsv ]"
ms d0check; rc=$?
chk "d1v 가 있으면 다시 내지 않음 · 옮긴 1코어 결과는 그대로" "[ $rc -ne 0 ] && [ \$(nq) -eq \$(( n7 + 1 )) ] && [ -f $T/scratch/jobs_pilot_v1/C0020/label.json ]"
ms cycle; rc=$?
chk "d1v 가 도는 동안 cycle 은 거부" "[ $rc -ne 0 ] && grep -q '아직 worker 잡이' $T/ms.log"

echo
echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
[ "$FAIL" -eq 0 ] && rm -rf "$T" || echo "시험 폴더를 남겨 둔다: $T  (명령 출력: $T/ms_all.log)"
exit $(( FAIL > 0 ))
