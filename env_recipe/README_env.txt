누리온에서 쓴 계산 환경 (새 서버에서 다시 짓기 위한 기록)

- Python 3.9.5 venv: venv_packages.txt (autodE 1.4.5 는 home01/d1_env/autodE 를 editable 설치)
- autodE: home01/d1_env/autodE (upstream e7e71b3 = v1.4.5, 코드 변경 없음, TS 템플릿 라이브러리 autode/transition_states/lib 포함)
- EDA-ASM: home01/d1_env/EDA-ASM (3d5284f + 커밋 안 된 변경 3파일: EDA-ASM_uncommitted.diff)
- xtb 6.7.1: home01/d1_env/xtb-6.7.1 (배포판 그대로)
- OpenMPI 4.1.8: openmpi_configure.txt (configure 줄), 소스 home01/d1_env/src/openmpi-4.1.8.tar.bz2
- ORCA 6.1.1: outbox 최상위 orca_6_1_1_linux_x86-64_shared_openmpi418_avx2.tar.xz (원래 설치 파일)
- 잡이 읽던 환경 변수 · 모듈: d1_run/nurion/env.sh, MPI 설정 d1_run/nurion/mpi_btl.txt · mpi_status.txt
- 저장소 상태: git_state.txt, 커밋 안 된 변경: *_uncommitted.diff
