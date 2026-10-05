#!/bin/bash
# =====================================================================
# 누리온에서 지금 쓸 수 있는 자원과 한도를 한 번에 모은다.
# **로그인 노드(ttyd)에서 그냥 실행한다** — qsub 하지 않는다.
#
#   bash /scratch/e1977a01/d1_run/nurion/limits.sh
#
# 결과: /scratch/e1977a01/d1_run/nurion/limits.txt        (요약, 화면에도 나온다)
#       /scratch/e1977a01/d1_run/nurion/limits_raw/        (원본: showq, pbsnodes, qstat -Qf …)
# 조회만 한다. 아무것도 제출하거나 바꾸지 않는다. 1~3분 걸린다.
# =====================================================================
OUT=/scratch/e1977a01/d1_run/nurion/limits.txt
RAW=/scratch/e1977a01/d1_run/nurion/limits_raw
echo "limits.sh 시작 — $(date '+%T') — 1~3분 걸린다. 결과는 $OUT"
mkdir -p "$RAW" || { echo "결과 폴더를 만들 수 없다: $RAW"; exit 1; }
main() {
T() { timeout 180 "$@"; }                       # 명령 하나가 멈춰도 전체가 서지 않게
say() { echo; echo "===== $* ====="; }
have() { command -v "$1" >/dev/null 2>&1; }

say "0. 누가, 언제, 어디서"
echo "  사용자 $(id -un)  그룹 $(id -gn)  ($(id -Gn | tr ' ' ','))"
echo "  호스트 $(hostname)   $(date '+%F %T %Z')"

say "1. 누리온 전용 조회 명령 (KISTI 지침서)"
for c in pbs_queue_check pbs_status; do
    if have "$c"; then
        echo "--- $c"; T "$c" 2>&1 | tee "$RAW/$c.txt" | head -80
    else
        echo "--- $c: 없음"
    fi
done
if have showq; then
    T showq > "$RAW/showq.txt" 2>&1
    echo "--- showq (요약; 전체는 limits_raw/showq.txt, $(wc -l < "$RAW/showq.txt") 줄)"
    head -15 "$RAW/showq.txt"; echo "  …"; tail -8 "$RAW/showq.txt"
else
    echo "--- showq: 없음"
fi
have show_topjob && { echo "--- show_topjob (앞 20줄)"; T show_topjob 2>&1 | tee "$RAW/show_topjob.txt" | head -20; }

say "2. 큐 목록과 큐별 한도 (qstat -Q / -Qf)"
T qstat -Q 2>&1 | tee "$RAW/qstat_Q.txt"
QUEUES=$(awk 'NR>2 && $1 !~ /^-/ {print $1}' "$RAW/qstat_Q.txt")
for q in $QUEUES; do
    T qstat -Qf "$q" > "$RAW/qstat_Qf_$q.txt" 2>&1
    echo
    echo "--- $q"
    grep -iE 'queue_type|enabled|started|state_count|total_jobs|max_run|max_queued|max_user|max_array|resources_max|resources_min|resources_default|resources_assigned|acl_|from_route|route_destinations|Priority' \
        "$RAW/qstat_Qf_$q.txt" | sed 's/^ */    /'
done

say "3. 서버 전체 한도 (qstat -Bf)"
T qstat -Bf > "$RAW/qstat_Bf.txt" 2>&1
grep -iE 'server_state|total_jobs|state_count|default_queue|max_run|max_queued|max_user|max_array_size|resources_max|resources_default|resources_assigned|scheduling|job_history' \
    "$RAW/qstat_Bf.txt" | sed 's/^ */    /'

say "4. 노드 현황 (pbsnodes -aSj, 노드 종류·상태별 집계)"
if T pbsnodes -aSj > "$RAW/pbsnodes_aSj.txt" 2>&1 && [ -s "$RAW/pbsnodes_aSj.txt" ]; then
    # 열: vnode state njobs run susp mem(f/t) ncpus(f/t) nmics ngpus jobs
    awk 'NR>2 && $1 !~ /^-/ {
            split($7, c, "/"); t = c[2] + 0
            kind = (t == 68 ? "KNL(68코어)" : (t == 40 ? "SKL(40코어)" : "기타(" t "코어)"))
            st = $2; n[kind" | "st]++; tot[kind]++; fr[kind] += (st == "free")
         }
         END {
            for (k in tot) printf "  %-16s 전체 %5d   free %5d\n", k, tot[k], fr[k]
            print "  -- 상태별"
            for (k in n) printf "    %-40s %5d\n", k, n[k]
         }' "$RAW/pbsnodes_aSj.txt" | sort
else
    echo "  pbsnodes 를 쓸 수 없다 (권한 없음일 수 있다):"; head -3 "$RAW/pbsnodes_aSj.txt"
fi

say "5. 내 잡"
T qstat -u "$USER" 2>&1 | tee "$RAW/qstat_u.txt" | tail -n +1 | head -40
echo "  -- 큐·상태별 개수"
awk 'NR>5 && $1 ~ /^[0-9]/ {print "    " $3 " " $10}' "$RAW/qstat_u.txt" | sort | uniq -c
echo "  -- 대기 중인 잡의 예상 시작 (qstat -i -w -T)"
T qstat -i -w -T -u "$USER" 2>&1 | tail -n +1 | head -20

say "6. 저장소 쿼터"
for fs in /scratch /home01; do
    echo "--- lfs quota -u $USER $fs"
    T lfs quota -u "$USER" "$fs" 2>&1 | sed 's/^/    /'
done
echo "--- lfs quota -g $(id -gn) /scratch"
T lfs quota -g "$(id -gn)" /scratch 2>&1 | sed 's/^/    /'
echo "--- df -h"
df -h /scratch /home01 2>&1 | sed 's/^/    /'

say "7. 공지 (motd — KISTI 가 큐 정책을 여기 적는다)"
cat /etc/motd 2>/dev/null | head -120 | tee "$RAW/motd.txt"

say "8. 배정 시간·크레딧"
found=0
for c in isam sbalance mybalance check_account account_info; do
    have "$c" && { echo "  명령 있음: $c   (직접 실행해 확인할 것)"; found=1; }
done
[ $found = 0 ] && echo "  조회 명령을 찾지 못했다. KISTI 포털(my.ksc.re.kr)의 '자원 사용 현황'에서 남은 시간을 확인할 것."

echo
echo "===== 끝. 요약: $OUT   원본: $RAW ====="
}
# 프로세스 치환(exec > >(tee …)) 대신 파이프로 화면과 파일에 함께 쓴다
main 2>&1 | tee "$OUT"
