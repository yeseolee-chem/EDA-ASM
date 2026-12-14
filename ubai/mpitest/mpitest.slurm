#!/bin/bash
# ubai/mpitest/mpitest.slurm — ORCA %pal 8 가 MPI 종료(MPI_Finalize) 때 Bus error 로 죽는 원인 가리기.
#   입력: S0 에서 실패한 r1_CHNO_opt_orca.inp (B3LYP D3BJ def2-SVP RIJCOSX CPCM/SMD water Opt, %pal 8)
#   설정마다 3번. 판정: "ORCA TERMINATED NORMALLY" + stderr 의 "Bus error" 유무. 반응 폴더 · 큐는 건드리지 않는다.
#SBATCH --job-name=d1mpi
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G
set -u
B=/gpfs/tmp_cpu2/yeseo1ee/d1; U=$B/d1_run/ubai; M=$U/mpitest
ORCA=/home1/yeseo1ee/orca_6_1_1_avx2/orca
OUT=$M/result_${SLURM_JOB_PARTITION}_$SLURM_JOB_ID.tsv
W=/tmp/d1mpi.$USER.$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
tar -xOf "$B/d1_scratch/jobs/S0/ts.tar" ts/S0/reactants_and_products/r1_CHNO_opt_orca.inp > "$W/in.inp"
grep -q '%pal' "$W/in.inp" || { echo "입력에 %pal 이 없다"; cat "$W/in.inp"; exit 1; }
echo "host $(hostname) part $SLURM_JOB_PARTITION kernel $(uname -r)"; df -h /tmp /dev/shm | tail -2; ulimit -a | grep -E 'stack|locked|virtual|open'
grep -E 'Shmem:|MemAvailable' /proc/meminfo; cat /proc/self/cgroup | grep -E 'memory|cpuset'
ofed_info -s 2>/dev/null; rpm -q kernel 2>/dev/null | tail -2
base() {   # 이 서버에서 예전 D0 · 검증이 쓰던 환경 (pilot_env.sh 의 MPI 줄)
    export PATH=/usr/mpi/gcc/openmpi-4.1.7a1/bin:/home1/yeseo1ee/orca_6_1_1_avx2:/usr/bin:/bin
    export LD_LIBRARY_PATH=/usr/mpi/gcc/openmpi-4.1.7a1/lib64:/home1/yeseo1ee/orca_6_1_1_avx2
    export OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_btl=self,vader,tcp OMPI_MCA_pml=ob1 OMPI_MCA_coll_hcoll_enable=0 UCX_TLS=tcp,self,sm
}
printf 'variant\trep\tnormal\tbus_error\tsec\tnote\n' > "$OUT"
run() {   # $1 = 이름, 나머지 = env 설정 (env -i 위에서)
    local name=$1; shift
    for rep in 1 2 3; do
        local d=$W/$name.$rep; mkdir -p "$d"; cp "$W/in.inp" "$d/in.inp"
        local t0=$(date +%s)
        ( cd "$d" && env -i HOME="$HOME" USER="$USER" bash -c "$(declare -f base); base; $*; ulimit -s unlimited; \"$ORCA\" in.inp > in.out 2> in.err" )
        local ok=0 be=0
        grep -q 'ORCA TERMINATED NORMALLY' "$d/in.out" && ok=1
        grep -qi 'bus error' "$d/in.err" "$d/in.out" && be=1
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$rep" "$ok" "$be" "$(( $(date +%s) - t0 ))" "$(grep -m1 -iE 'error termination|aborting' "$d/in.out" | cut -c1-60)" >> "$OUT"
        rm -rf "$d"
    done
}
run v1_worker_like   "export TMPDIR=$W/t1; mkdir -p \$TMPDIR; export OMPI_MCA_hwloc_base_binding_policy=none"
run v2_tmp_unset_nobind "unset TMPDIR; export OMPI_MCA_hwloc_base_binding_policy=none"
run v3_validation_like  "unset TMPDIR"
run v4_tmp_set_bind     "export TMPDIR=$W/t4; mkdir -p \$TMPDIR"
run v5_singlecopy_none  "export TMPDIR=$W/t5; mkdir -p \$TMPDIR; export OMPI_MCA_hwloc_base_binding_policy=none OMPI_MCA_btl_vader_single_copy_mechanism=none"
run v6_osc_no_sm        "export TMPDIR=$W/t6; mkdir -p \$TMPDIR; export OMPI_MCA_hwloc_base_binding_policy=none OMPI_MCA_osc=^sm"
run v7_backing_tmp      "export TMPDIR=$W/t7; mkdir -p \$TMPDIR; export OMPI_MCA_hwloc_base_binding_policy=none OMPI_MCA_btl_vader_backing_directory=\$TMPDIR"
column -t "$OUT"
