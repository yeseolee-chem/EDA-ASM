#!/bin/bash
# ubai/build_ompi.slurm — 누리온이 계산에 쓴 OpenMPI 4.1.8f 를 같은 소스 · 같은 configure 줄로 UBAI 에 짓는다
#   (env_recipe/openmpi_configure.txt: Fortran 켬, op-avx · xpmem · knem · verbs · psm · ofi · ucx 뺌).
#   왜: UBAI 시스템 OpenMPI 4.1.7a1 (MLNX OFED, UCX 포함)에서 ORCA *_mpi 가 MPI_Finalize 의 osc_sm/vader 에서
#       Bus error 로 자주 죽는다 (ubai/mpitest: 실제 잡 환경에서 r1_CHNO opt 3번 중 1~2번). 누리온 빌드에는 UCX 가 없다.
#   소스: $D1_ENV_ROOT/src/openmpi-4.1.8.tar.bz2 (누리온 묶음 그대로) → 노드 /tmp 에서 빌드 → $D1_ENV_ROOT/openmpi-4.1.8f
#   멱등: 설치된 mpirun 이 4.1.8 이면 건너뛴다.
#SBATCH --job-name=d1ompi
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G
set -uo pipefail
E=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env
P=$E/openmpi-4.1.8f
U=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/ubai
hostname; date -Is
if [ -x "$P/bin/mpirun" ] && "$P/bin/mpirun" --version 2>&1 | grep -q '4.1.8'; then echo "이미 있음: $("$P/bin/mpirun" --version | head -1)"; exit 0; fi
sha256sum "$E/src/openmpi-4.1.8.tar.bz2"
W=/tmp/d1ompi.$USER.$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
tar -xjf "$E/src/openmpi-4.1.8.tar.bz2" -C "$W" || exit 1
cd "$W/openmpi-4.1.8" || exit 1
export PATH=/usr/bin:/bin LD_LIBRARY_PATH=
gcc --version | head -1; gfortran --version | head -1
./configure --prefix="$P" CC=gcc CXX=g++ FC=gfortran --enable-shared --disable-static --disable-oshmem \
    --without-xpmem --without-knem --enable-mca-no-build=op-avx --without-verbs --without-psm --without-psm2 --without-ofi --without-ucx \
    > "$W/cfg.log" 2>&1 || { echo "configure 실패"; tail -30 "$W/cfg.log"; exit 1; }
grep -E 'Open MPI configuration|^Fortran|Transports|Resource Managers|Miscellaneous|^ *[A-Za-z].*: (yes|no)' "$W/cfg.log" | tail -40
make -j 16 > "$W/make.log" 2>&1 || { echo "make 실패"; tail -30 "$W/make.log"; exit 1; }
make install > "$W/inst.log" 2>&1 || { echo "make install 실패"; tail -20 "$W/inst.log"; exit 1; }
cp "$W/cfg.log" "$U/premigration/openmpi-4.1.8f.config.log"
"$P/bin/mpirun" --version | head -1
ls "$P/lib" | grep -E '^libmpi(_mpifh)?\.so'
"$P/bin/ompi_info" | grep -E 'MCA (btl|pml|osc):'
echo "ORCA 가 찾는 라이브러리:"; LD_LIBRARY_PATH=$P/lib:/home1/yeseo1ee/orca_6_1_1_avx2 ldd /home1/yeseo1ee/orca_6_1_1_avx2/orca_leanscf_mpi | grep -E 'libmpi|libopen|not found'
date -Is
