# ENV_REPORT — 누리온(KISTI, PBS Pro, KNL) D1 실행 환경

작성 2026-10-05 (SPEC_D1_FIX1 §5 · §6). 시각은 UTC (KST = UTC+9). 근거 파일은 각 항목에 적었다.

## 1. 환경 요약

| 항목 | 값 |
|---|---|
| 스케줄러 | PBS Pro. 잡 하나 = KNL 노드 하나 (68코어, 메모리 약 94 GB, 가용 약 82 GB), 큐 normal (48시간) |
| 반응당 코어 | config `cpus_per_task: 8` = `run.nc: 8`. worker · run_task · pilot.pbs · S0 가 다르면 돌지 않는다 (FIX1 §2) |
| 노드당 반응 | 무거운 원자 0–19: 8, 20–24: 6, 25 이상: 4 (`run.bands`) |
| Python | 3.9.5 (module python/3.9.5) + venv `/home01/e1977a01/d1_env/venv` (`include-system-site-packages = false`) |
| autodE | 1.4.5 (`pip install -e`, setup.py 에 install_requires 없음) |
| ORCA | 6.1.1 (`orca_6_1_1_linux_x86-64_shared_openmpi418_avx2`) |
| xtb | 6.7.1 |
| MPI | 자작 OpenMPI 4.1.8 `openmpi-4.1.8f` (Fortran 켬, op-avx · xpmem 뺌), `OMPI_MCA_btl=self,vader,tcp` (nurion/mpi_btl.txt) |
| 환경 스크립트 | 잡: `nurion/env.sh` → 반응: `run_env.sh` (저장소 `pilot_env.sh` 를 source 하고 run_stage · run_sp 만 다시 정의). S0 와 worker 가 같은 두 파일을 쓴다 |
| 작업 폴더 | TS 트리와 SP 작업 폴더는 노드 로컬 `$TMPDIR` (tmpfs), /scratch 에는 단계별 tar (`run.local_trees`) |

## 2. node0934 (FIX1 §5) — 노드 문제가 아니다. 제외하지 않는다

- **무엇이 있었나**: 잡 24038032 `d1re5` (2026-10-04 07:13:28Z 제출, PAR=5, NC=8) 이 node0934 에 떨어져
  T00019 · T00879 · T01165 · T01206 · T10385 가 07:15:57 ~ 07:16:08Z, 시작 뒤 73–84초 만에 `Could not get energy` 로 끝났다
  (각 행 timing.tsv `ts … 8 node0934`, .envfix2_ts 의 mtime).
- **ORCA 오류** (세션 기록에 남은 T00019 의 출력과 autodE stderr): SMD Hessian (`! Freq B3LYP RIJCOSX D3BJ def2-SVP def2/J CPCM(Water)`,
  `%cpcm smd true`, `%pal nprocs 8`) 이 `ORCA finished by error termination in LEANSCF`,
  `[node0934:22401] *** An error occurred in MPI_Type_match_size … MPI_ERR_ARG`.
- **원인**: 그때의 OpenMPI(`/home01/e1977a01/d1_env/openmpi-4.1.8`) 를 `--disable-mpi-fortran` 으로 빌드했다
  (`src/openmpi-4.1.8/config.log` 7행, node0788 에서 빌드). `MPI_Type_match_size` 는 Fortran 데이터형만 찾으므로 그 빌드에서는
  늘 `MPI_ERR_ARG` 다 — 하드웨어와 무관하다. 그 전까지는 병렬 SMD 계산이 한 번도 없었다 (첫 파일럿은 MPI_OK=0 으로 직렬,
  mpi_solve 는 기체상 입력만). node0934 는 처음 병렬 SMD 를 돌린 잡이 우연히 떨어진 노드다.
- **같은 노드에서 고쳐졌다**: `nurion/mpi_fortran.pbs` 가 바로 node0934 에서 (07:54 ~ 08:47Z) Fortran 을 켠 `openmpi-4.1.8f` 를
  빌드하고 시험했다 — MPI_Type_match_size (REAL 4/8, INTEGER 4/8, COMPLEX 16), SMD Freq 4·8 프로세스, SMD Opt 4 프로세스,
  T00019 반응물 SMD 단일점 1·4·8 코어(같은 에너지) 모두 통과 (`d1_scratch/mpi_fortran/*.out`: "Host name: node0934",
  "8 parallel MPI-processes", "ORCA TERMINATED NORMALLY"). 그 뒤 d1A (node5778) · d1B (node2322) · 카나리아 (node5440 등) 에서
  병렬 SMD 계산이 모두 정상 종료했고, jobs/ · queue/ 어디에도 MPI_ERR · PMIX ERROR 가 없다.
- **조치**: 노드 제외 없음 (PBS 에는 SLURM 의 --exclude 가 없어 넣으려면 worker 가 노드 이름을 보고 끝나게 해야 하는데, 그럴 근거가 없다).
  OpenMPI 는 Fortran 포함 4.1.8f 를 쓴다 (config `mpi_root`, nurion/env.sh).

## 3. S0 와 matplotlib (FIX1 §6)

- **S0 는 이 서버에서 파일럿 전에 한 번도 돌지 않았다.** 디스크에 있는 "S0: PASS" 는 UBAI(n111.hpc) 의 2026-09-29 결과뿐이다
  (`EDA-ASM/D1_build/d1_autode_pilot/results/S0_REPORT.md`, conda env `reactot` 위의 venv). 누리온에서는 `s0_host.sh` 가
  SLURM 용이라 쓰지 않고 install2.pbs 의 검증 17항목 · 단위 테스트 3종 · 첫 완주 사슬로 갈음했다 (PILOT_CHECKLIST.md 234, 280–284행).
  파일럿 판정 출력의 "P1(S0)은 파일럿 전에 통과했다" 는 계산한 값이 아니라 고정 문자열이었다 — 사실과 달라 지웠다 (aggregate_run.py).
- **matplotlib 이 왜 없었고, 왜 잡히지 않았나**: 누리온 venv 는 손으로 적은 패키지 목록(numpy<2.1 scipy networkx pyyaml cython rdkit pandas)으로
  만들었고, autodE 는 `pip install -e .` 라 requirements.txt 의 matplotlib · loky 가 깔리지 않았다 (UBAI 에서는 conda env 가 대신 줬다).
  대신한 검사들은 `import autode` 만 했는데, autodE 1.4.5 는 matplotlib 을 함수 안에서만 import 한다 (plotting.py, path.py 등) →
  TS 경로 단계에서 처음 죽었다 (잡 24036745, 01:27 ~ 05:33Z). pillow 는 rdkit 의존으로 이미 있었다.
- **고친 것**: 사용자가 2026-10-04 06:53:54Z 에 matplotlib 3.9.4 · loky 3.5.6 를 venv 에 설치, nurion/env.sh 에 `MPLBACKEND=Agg`.
  s0_host.sh 의 versions 단계가 `import matplotlib, PIL, loky` 와 코어 수 검사를 한다. S0 와 worker 는 같은 환경
  (nurion/env.sh → run_env.sh) 을 쓴다. S0 는 `qsub nurion/s0.pbs` 로 계산 노드에서 빈 폴더부터 다시 돈다 (FIX1 §6).

## 4. S0 에서 생략한 단계 (원 spec §5)

- "config tags on all D0 TS geometries", "input parity with D0 files": D0 원자료 전체와 UBAI 의 D0 입력 파일이 이 서버에 없다.
  UBAI 에서 통과했고 (위 S0_REPORT.md), 이 서버에서의 동일성은 D0 대조 (원 spec §8 P2, FIX1 §4.2 의 재계산) 로 본다.
