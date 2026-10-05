# run_env.sh — SPEC_D1_FIX1 §3 · §4.1. run_task.sh 와 s0_host.sh 가 source 한다 (worker 와 S0 가 같은 환경).
#
#   저장소 pilot_env.sh 를 그대로 source 한 뒤 run_stage 와 run_sp 만 다시 정의한다 (pilot_env.sh 는 고치지 않는다).
#   - run_stage: 단계를 시작할 때 <job>/attempts.tsv 에 한 줄을 덧붙인다
#                (단계 · 시작 시각 epoch · 호스트 · SLURM_CPUS_PER_TASK · 잡 ID). 중간에 죽어도 시도가 남는다.
#                timing.tsv 의 6열 형식과 나머지 동작은 원본 그대로다.
#                잡 ID: 이 서버(PBS)에는 SLURM_JOB_ID 가 없으므로 PBS_JOBID 를 쓴다.
#   - run_sp:    조각 단독 4개(frag1_dist · frag2_dist · frag1_rel · frag2_rel)를 동시에 돌려 모두 끝나기를 기다린 뒤
#                eda.inp 를 돌린다 (%pal nprocs = config sp_stage.eda_nprocs, build_sp_inputs.py 가 적는다).
#                출력 7개의 정상 종료 확인과 .done_sp / .fail_sp 기록, 정상 종료한 출력은 건너뛰는 멱등 규칙은 원본 그대로다.
#                run_task.sh 는 sp 단계를 run_stage 로 부른다 → timing.tsv 에 sp 행이 생긴다.
#
#   필요한 변수: PILOT_DIR (저장소 D1_build/d1_autode_pilot), D1P_CONFIG.
# shellcheck disable=SC1090,SC1091
source "${PILOT_DIR:?PILOT_DIR must point at the d1_autode_pilot bundle directory}/pilot_env.sh"

run_stage() {
    local job=$1 st=$2; shift 2
    local jd=$SCRATCH/jobs/$job; mkdir -p "$jd"
    if [ -f "$jd/.done_$st" ]; then echo "[$job] $st: done (skip)"; return 0; fi
    if [ -f "$jd/.fail_$st" ]; then echo "[$job] $st: FAILED earlier: $(cat "$jd/.fail_$st")"; return 1; fi
    echo "[$job] $st: start $(date -Is) on $(hostname)"
    local t0; t0=$(date +%s)
    printf "%s\t%s\t%s\t%s\t%s\n" "$st" "$t0" "$(hostname)" "${SLURM_CPUS_PER_TASK:-unset}" "${SLURM_JOB_ID:-${PBS_JOBID:-none}}" >> "$jd/attempts.tsv"
    ( cd "$PILOT_DIR" && "$@" ); local rc=$?
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$st" "$t0" "$(date +%s)" "$rc" "${SLURM_CPUS_PER_TASK:-1}" "$(hostname)" >> "$jd/timing.tsv"
    if [ -f "$jd/.done_$st" ]; then echo "[$job] $st: done"; return 0; fi
    echo "[$job] $st: no done marker (rc=$rc) — see log; a crash without .fail_$st is retried on resubmit"
    return 1
}

run_sp() {
    local job=$1 spd=$SCRATCH/jobs/$1/sp s p pids=""
    [ -d "$spd" ] || { echo "no sp dir"; return 1; }
    cd "$spd" || return 1
    # 1) 조각 단독 4개 (직렬 ORCA, %pal 없음) — 동시에, 모두 끝날 때까지
    for s in frag1_dist frag2_dist frag1_rel frag2_rel; do
        if [ -f $s.out ] && grep -q "ORCA TERMINATED NORMALLY" $s.out; then continue; fi
        rm -f $s.out $s.err $s.gbw
        ( "$ORCA_BIN" $s.inp > $s.out 2> $s.err ) &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
    # 2) EDA (eda_nprocs 프로세스)
    if ! { [ -f eda.out ] && grep -q "ORCA TERMINATED NORMALLY" eda.out; }; then
        find . -maxdepth 1 -name 'eda*' ! -name 'eda.inp' -delete
        "$ORCA_BIN" eda.inp > eda.out 2> eda.err
    fi
    # 3) 원본 그대로: 출력 7개 확인과 표시
    local bad=""
    for s in eda eda_frag1 eda_frag2 frag1_dist frag2_dist frag1_rel frag2_rel; do
        grep -q "ORCA TERMINATED NORMALLY" $s.out 2>/dev/null || bad="$bad $s"
    done
    if [ -z "$bad" ]; then
        rm -f ./*.tmp ./*.densities* 2>/dev/null
        date -Is > ../.done_sp
    else
        echo "ORCA did not terminate normally:$bad" > ../.fail_sp
    fi
}
