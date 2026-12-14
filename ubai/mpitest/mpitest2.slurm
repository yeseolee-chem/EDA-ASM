#!/bin/bash
# ubai/mpitest/mpitest2.slurm — 2차: 실제 worker 와 같은 환경(배치 잡 환경 그대로 + env.sh + run_env.sh/pilot_env.sh)에서
#   같은 입력(S0 r1_CHNO opt, %pal 8)을 설정 하나씩 바꿔 3번씩. 1차(env -i: SLURM 변수 없음)는 모두 정상 종료였다.
#SBATCH --job-name=d1mpi2
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G
set -u
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai; M=$U/mpitest
OUT=$M/result2_${SLURM_JOB_PARTITION}_$SLURM_JOB_ID.tsv
W=/tmp/d1mpi2.$USER.$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
tar -xOf "$B/d1_scratch/jobs/S0/ts.tar" ts/S0/reactants_and_products/r1_CHNO_opt_orca.inp > "$W/in.inp"
source "$R/nurion/env.sh"
export PILOT_DIR=$D1_REPO/D1_build/d1_autode_pilot D1P_CONFIG=$R/config_run.yaml SLURM_CPUS_PER_TASK=8 PBS_JOBID=$SLURM_JOB_ID
export TMPDIR=$W/tmp; mkdir -p "$TMPDIR"
source "$R/run_env.sh" >/dev/null 2>&1          # pilot_env.sh: OMP_NUM_THREADS=8, OMP_STACKSIZE=4G, ulimit -s unlimited, MPI 줄
export OMPI_MCA_hwloc_base_binding_policy=none
echo "host $(hostname) part $SLURM_JOB_PARTITION · OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_STACKSIZE=${OMP_STACKSIZE:-} · stack $(ulimit -s)"
env | grep -E '^(SLURM_|OMPI_|PMIX_|UCX_)' | sort | sed 's/^/  /' | head -60
printf 'variant\trep\tnormal\tbus_error\tsec\n' > "$OUT"
run() {   # $1 = 이름, $2 = 이 셸에서 할 설정 (서브셸 안)
    local name=$1 setup=$2
    for rep in 1 2 3; do
        local d=$W/$name.$rep; mkdir -p "$d"; cp "$W/in.inp" "$d/in.inp"
        local t0=$(date +%s)
        ( cd "$d" && eval "$setup" && "$ORCA_BIN" in.inp > in.out 2> in.err )
        local ok=0 be=0
        grep -q 'ORCA TERMINATED NORMALLY' "$d/in.out" && ok=1
        grep -qi 'bus error' "$d/in.err" "$d/in.out" && be=1
        printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$rep" "$ok" "$be" "$(( $(date +%s) - t0 ))" >> "$OUT"
        [ $be = 1 ] && [ ! -e "$M/sample_bus_${name}.err" ] && cp "$d/in.err" "$M/sample_bus_${name}.err"
        rm -rf "$d"
    done
}
run x1_real_env        ":"
run x2_no_slurm_vars   'for v in $(env | grep -oE "^SLURM_[A-Za-z0-9_]+"); do unset "$v"; done'
run x3_omp1            "export OMP_NUM_THREADS=1; unset OMP_STACKSIZE"
run x4_stack8m         "ulimit -s 8192"
run x5_osc_no_sm       "export OMPI_MCA_osc=^sm"
run x6_singlecopy_none "export OMPI_MCA_btl_vader_single_copy_mechanism=none"
run x7_bind_default    "unset OMPI_MCA_hwloc_base_binding_policy"
column -t "$OUT"
