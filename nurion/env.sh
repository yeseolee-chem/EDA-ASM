# install2.pbs 가 자동 생성 (2026-10-04T01:49:30+0900). 손으로 고치지 말 것.
# venv 의 python 은 module python/3.9.5 의 libpython3.9.so 를 쓴다. 모듈 없이는 못 뜬다.
module load gcc/10.2.0 2>/dev/null || module load gcc/8.3.0 2>/dev/null || true
module load python/3.9.5 2>/dev/null || true
export D1_ENV_ROOT=/home01/e1977a01/d1_env
export D1_REPO=/home01/e1977a01/d1_env/EDA-ASM
export D1_PY=/home01/e1977a01/d1_env/venv/bin/python
export PILOT_DIR=/home01/e1977a01/d1_env/EDA-ASM/D1_build/d1_autode_pilot
export XTB_BIN=/home01/e1977a01/d1_env/xtb-6.7.1/bin/xtb
export XTBHOME=/home01/e1977a01/d1_env/xtb-6.7.1
export XTBPATH=/home01/e1977a01/d1_env/xtb-6.7.1/share/xtb
export ORCA_BIN=/home01/e1977a01/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2/orca
export MPI_ROOT=/home01/e1977a01/d1_env/openmpi-4.1.8f
export PATH=/home01/e1977a01/d1_env/venv/bin:/home01/e1977a01/d1_env/openmpi-4.1.8f/bin:/home01/e1977a01/d1_env/xtb-6.7.1/bin:/home01/e1977a01/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2:$PATH
export LD_LIBRARY_PATH=/home01/e1977a01/d1_env/openmpi-4.1.8f/lib:/home01/e1977a01/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2:${LD_LIBRARY_PATH:-}
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pml=ob1
export OMPI_MCA_coll_hcoll_enable=0
export UCX_TLS=tcp,self,sm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_STACKSIZE=4G
export PYTHONUNBUFFERED=1
export AUTODE_LOG_LEVEL=WARNING
ulimit -s unlimited 2>/dev/null || true
export MPLBACKEND=Agg   # 계산 노드에 화면이 없다
