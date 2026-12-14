#!/bin/bash
# ubai/mpitest/mpitest3.slurm — 3차: 같은 노드 · 같은 시간에 시스템 OpenMPI 4.1.7a1 (UCX 포함) 과 누리온과 같은 4.1.8f 를 맞대어 본다.
#   실제 worker 환경 (env.sh + run_env.sh/pilot_env.sh, 배치 잡 환경 그대로). MPI 만 바꾼다 (PATH · LD_LIBRARY_PATH 앞에).
#   A. S0 r1_CHNO opt (%pal 8): 시스템 5번 · 4.1.8f 10번
#   B. 두 계산 동시 (같은 잡 안 mpirun 2개, 16코어): 4.1.8f 3번
#   C. C0020 EDA (eda.inp, %pal 8, EDA-NOCV + 조각 SCF): 4.1.8f 2번
#SBATCH --job-name=d1mpi3
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G
set -u
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai; M=$U/mpitest
NEW=$B/home01/d1_env/openmpi-4.1.8f
OUT=$M/result3_${SLURM_JOB_PARTITION}_$SLURM_JOB_ID.tsv
W=/tmp/d1mpi3.$USER.$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
tar -xOf "$B/d1_scratch/jobs/S0/ts.tar" ts/S0/reactants_and_products/r1_CHNO_opt_orca.inp > "$W/r1.inp"
cp "$B/d1_scratch/jobs/C0020/sp/eda.inp" "$W/eda.inp"
source "$R/nurion/env.sh"
export PILOT_DIR=$D1_REPO/D1_build/d1_autode_pilot D1P_CONFIG=$R/config_run.yaml SLURM_CPUS_PER_TASK=8 PBS_JOBID=$SLURM_JOB_ID
export TMPDIR=$W/tmp; mkdir -p "$TMPDIR"
source "$R/run_env.sh" >/dev/null 2>&1
export OMPI_MCA_hwloc_base_binding_policy=none
SYS_PATH=$PATH; SYS_LD=$LD_LIBRARY_PATH
usempi() { if [ "$1" = new ]; then export PATH=$NEW/bin:$SYS_PATH LD_LIBRARY_PATH=$NEW/lib:$SYS_LD; else export PATH=$SYS_PATH LD_LIBRARY_PATH=$SYS_LD; fi; }
echo "host $(hostname) part $SLURM_JOB_PARTITION"; usempi new; which mpirun; mpirun --version | head -1; usempi sys; which mpirun; mpirun --version | head -1
printf 'test\tmpi\trep\tnormal\tbus_error\tsec\n' > "$OUT"
one() {   # $1 test $2 mpi $3 rep $4 input
    local d=$W/$1.$2.$3; mkdir -p "$d"; cp "$W/$4" "$d/in.inp"
    local t0=$(date +%s) ok=0 be=0
    ( cd "$d" && usempi "$2" && "$ORCA_BIN" in.inp > in.out 2> in.err )
    grep -q 'ORCA TERMINATED NORMALLY' "$d/in.out" && ok=1
    grep -rqi 'bus error' "$d"/*.err "$d"/*.out 2>/dev/null && be=1
    grep -l 'error termination' "$d"/*.out >/dev/null 2>&1 && ok=0
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$ok" "$be" "$(( $(date +%s) - t0 ))" >> "$OUT"
    [ $be = 1 ] && [ ! -e "$M/sample3_bus_$1_$2.err" ] && cat "$d"/*.err > "$M/sample3_bus_$1_$2.err" 2>/dev/null
    rm -rf "$d"
}
for r in 1 2 3 4 5; do one r1opt sys $r r1.inp; done
for r in 1 2 3 4 5 6 7 8 9 10; do one r1opt new $r r1.inp; done
for r in 1 2 3; do one r1pairA new $r r1.inp & one r1pairB new $r r1.inp & wait; done
for r in 1 2; do one eda new $r eda.inp; done
column -t "$OUT"
