# UBAI (SLURM · GPFS) 판 env.sh — 2026-10-13 누리온에서 옮김. 누리온 원본은 nurion/orig_nurion/env.sh (install2.pbs 가 만든 것).
# 같은 변수를 이 서버 값으로 준다. 바뀐 것은 경로 · 모듈 대신 쓰는 파이썬 · MPI 설치 위치 · 잡 관리 명령(shim) 뿐이다.
#   python : conda-forge python 3.9.5 ($D1_ENV_ROOT/python-3.9.5, 누리온 module python/3.9.5 자리) 위의 venv —
#            패키지 26개 버전이 누리온 venv 와 같다 (ubai/install.slurm, ubai/premigration/venv_*.txt)
#   ORCA   : /home1/yeseo1ee/orca_6_1_1_avx2 = 누리온과 같은 shared_openmpi418_avx2 빌드 (파일 3,030개 sha256 일치)
#   MPI    : 누리온과 같은 OpenMPI 4.1.8f — 같은 소스 · 같은 configure 줄로 UBAI 에서 지음 (ubai/build_ompi.slurm; XPMEM · UCX 없음, CMA).
#            UBAI 시스템 4.1.7a1 (MLNX, XPMEM) 은 ORCA *_mpi 가 MPI_Finalize 에서 Bus error 로 자주 죽는다 (ubai/mpitest, ompi#9868 · #11463)
#   qstat · qsub · lfs : ubai/bin 의 shim (squeue · sbatch · 계산 노드에서 읽을 수 있는 쿼터 값)
# 누리온에서는 잡마다 새 로그인 셸에서 시작했다. 여기서는 제출하는 잡의 환경이 따라오지 않게, 코드가 읽는 덮어쓰기 변수를 지운다.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LOCAL_TREES CKPT_S RETRY_INFRA_ONCE RETRIES_LOG REPO_ROOT RUN_ENV \
      PACK_LOCK_STALE_S SAFETY_H ROW_GROWTH_FILES STALE_AGE_S ALIVE_AGE_S D1_PARK_MIN_H
# worker_pool.sh · pack_job.sh · main_submit.sh 는 RUN_DIR 이 없으면 누리온 경로(/scratch/e1977a01/d1_run)를 기본값으로 쓴다
export RUN_DIR=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run D1_RUN_DIR=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
export D1_ENV_ROOT=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env
export D1_REPO=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/EDA-ASM
export D1_PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export PILOT_DIR=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/EDA-ASM/D1_build/d1_autode_pilot
export XTB_BIN=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/xtb-6.7.1/bin/xtb
export XTBHOME=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/xtb-6.7.1
export XTBPATH=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/xtb-6.7.1/share/xtb
export ORCA_BIN=/home1/yeseo1ee/orca_6_1_1_avx2/orca
export MPI_ROOT=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/openmpi-4.1.8f
export PATH=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/ubai/bin:/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin:/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/openmpi-4.1.8f/bin:/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/xtb-6.7.1/bin:/home1/yeseo1ee/orca_6_1_1_avx2:$PATH
export LD_LIBRARY_PATH=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/openmpi-4.1.8f/lib:/home1/yeseo1ee/orca_6_1_1_avx2:${LD_LIBRARY_PATH:-}
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pml=ob1
export OMPI_MCA_coll_hcoll_enable=0
export UCX_TLS=tcp,self,sm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_STACKSIZE=4G
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export AUTODE_LOG_LEVEL=WARNING
ulimit -s unlimited 2>/dev/null || true
export MPLBACKEND=Agg   # 계산 노드에 화면이 없다
export QSTAT=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/ubai/bin/qstat
export QSUB=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/ubai/bin/qsub
export LFS=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/ubai/bin/lfs
