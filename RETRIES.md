2026-10-04T07:02:46+00:00 T00019 ts
  사유: autodE exception: ModuleNotFoundError: No module named 'matplotlib'
  처리: 환경 결함(autodE 의존 패키지 matplotlib·pillow·loky 누락)으로 판정, venv 에 설치 후 재실행. 실패 기록은 .envfix_ts 로 보존
2026-10-04T07:02:47+00:00 T00879 ts
  사유: autodE exception: ModuleNotFoundError: No module named 'matplotlib'
  처리: 환경 결함(autodE 의존 패키지 matplotlib·pillow·loky 누락)으로 판정, venv 에 설치 후 재실행. 실패 기록은 .envfix_ts 로 보존
2026-10-04T07:02:47+00:00 T01165 ts
  사유: autodE exception: ModuleNotFoundError: No module named 'matplotlib'
  처리: 환경 결함(autodE 의존 패키지 matplotlib·pillow·loky 누락)으로 판정, venv 에 설치 후 재실행. 실패 기록은 .envfix_ts 로 보존
2026-10-04T07:02:47+00:00 T01206 ts
  사유: autodE exception: ModuleNotFoundError: No module named 'matplotlib'
  처리: 환경 결함(autodE 의존 패키지 matplotlib·pillow·loky 누락)으로 판정, venv 에 설치 후 재실행. 실패 기록은 .envfix_ts 로 보존
2026-10-04T07:02:47+00:00 T10385 ts
  사유: autodE exception: ModuleNotFoundError: No module named 'matplotlib'
  처리: 환경 결함(autodE 의존 패키지 matplotlib·pillow·loky 누락)으로 판정, venv 에 설치 후 재실행. 실패 기록은 .envfix_ts 로 보존
2026-10-04T07:46:04+00:00 T00019 ts
  사유: autodE exception: CouldNotGetProperty: Could not get energy
  처리: 환경 결함 — OpenMPI 를 --disable-mpi-fortran 으로 빌드해 MPI_Type_match_size 가 MPI_ERR_ARG. Fortran 포함 재빌드 후 재실행. 기록은 .envfix2_ts 로 보존
2026-10-04T07:46:04+00:00 T00879 ts
  사유: autodE exception: CouldNotGetProperty: Could not get energy
  처리: 환경 결함 — OpenMPI 를 --disable-mpi-fortran 으로 빌드해 MPI_Type_match_size 가 MPI_ERR_ARG. Fortran 포함 재빌드 후 재실행. 기록은 .envfix2_ts 로 보존
2026-10-04T07:46:04+00:00 T01165 ts
  사유: autodE exception: CouldNotGetProperty: Could not get energy
  처리: 환경 결함 — OpenMPI 를 --disable-mpi-fortran 으로 빌드해 MPI_Type_match_size 가 MPI_ERR_ARG. Fortran 포함 재빌드 후 재실행. 기록은 .envfix2_ts 로 보존
2026-10-04T07:46:04+00:00 T01206 ts
  사유: autodE exception: CouldNotGetProperty: Could not get energy
  처리: 환경 결함 — OpenMPI 를 --disable-mpi-fortran 으로 빌드해 MPI_Type_match_size 가 MPI_ERR_ARG. Fortran 포함 재빌드 후 재실행. 기록은 .envfix2_ts 로 보존
2026-10-04T07:46:04+00:00 T10385 ts
  사유: autodE exception: CouldNotGetProperty: Could not get energy
  처리: 환경 결함 — OpenMPI 를 --disable-mpi-fortran 으로 빌드해 MPI_Type_match_size 가 MPI_ERR_ARG. Fortran 포함 재빌드 후 재실행. 기록은 .envfix2_ts 로 보존

## 지난 일 기록 (SPEC_D1_FIX1 §3 — 2026-10-05 에 PBS 로그 · ORCA 출력 머리부 · 표시 파일 시각 · 작업 기록에서 읽어 적음)

시각은 UTC (KST = UTC+9). 근거: nurion/pilot*.pbslog, 각 *_orca.out 의 "Host name" · "Working dir.: /var/tmp/pbs.<잡>.pbs",
timing.tsv, 표시 파일 mtime, /home01/e1977a01/.bash_history, 세션 기록. "추정"은 직접 읽지 못한 것.

### 1. 10/4 08:57 KST 의 1코어 실행 — 잡 24036745 `d1pilot`, node5778, PAR=12 · NC=1, 12행 전부
- 시작 2026-10-03T23:57:23Z (pilot.pbslog: "주의: ORCA 병렬이 안 된다(MPI_OK=0). 반응당 1코어, 동시 12 건", "par=12 cores/rxn=1").
- 원인: pilot.pbs 의 "MPI_OK=0 이면 반응당 1코어" 분기. SLURM_CPUS_PER_TASK 는 빠진 것이 아니라 그 분기가 1 로 넘겼다
  (pilot.pbs: SLURM_CPUS_PER_TASK="$NC"). 그때 nurion/mpi_status.txt 는 MPI_OK=0 이었다 (install2 · mpi_fix 가 병렬을 못 찾음).
  사용자에게 안내한 체인 `qsub nurion/mpi_solve.pbs → qsub -W depend=afterany:… nurion/pilot.pbs` 에서 mpi_solve 1차판이
  set -e 버그로 1분 만에 끝났고, afterany 라 파일럿이 그대로 시작했다.
- 고친 것 (FIX1 §2): pilot.pbs 의 1코어 분기를 없앴다 (MPI_OK=0 이면 멈춤). worker_pool.sh · run_task.sh · pilot.pbs · s0_host.sh 는
  반응당 코어가 config cpus_per_task(8)와 다르면 표시 없이 종료 코드 1 로 끝낸다.
- 행마다 끝난 시각과 이유:
  - T00879 01:27:22 · T01165 03:26:12 · T10385 05:02:20 · T01206 05:04:03 · T00019 05:33:45 — ts 단계가
    `ModuleNotFoundError: No module named 'matplotlib'` 로 .fail_ts (→ 아래 2 의 .envfix_ts)
  - T01914 · T01916 · T00836 · T02894 · T02935 — ts 단계 도중 qdel (09:30:11 ~ 09:34:26 사이, 추정)
  - C0020 · C0105 — 23:57:52 stereo 단계 rc=1 (stereo_check 가 pilot_common 을 import 하지 못함 → 00:49:04 /scratch 의
    d1_autode_pilot 링크로 고침). 그 뒤 C0105 는 잡 24036852 `d1d0` (node5780, 1코어, 00:57:27 ~ 11:34:22),
    C0020 은 잡 24036883 `d1d0b` (node0681, 1코어, 01:03:26 ~ 07:02:12) 에서 라벨까지 끝났다 (EDA 1코어).
- 1코어 결과를 8코어 재실행이 이어 쓴 것: r0 · r1 반응물 최적화는 D1 10행 모두, p0 생성물 최적화는 T00019 · T00879 · T01165 ·
  T01206 · T10385 · T01914 · T02935. T01916 · T00836 · T02894 는 p0 가 도는 중에 끊겨 d1B 가 8코어로 다시 했다.
  autodE 는 입력을 다시 쓰고(%pal nprocs 8) 정상 종료한 출력이 있으면 계산을 건너뛰므로, %pal 이 있는 .inp 옆의 .out 이
  1코어 실행분인 경우가 있다 (T01916 · T00836 · T02894 의 r0/r1).

### 2. .envfix_ts · .envfix2_ts 가 붙은 재실행 (T00019 T00879 T01165 T01206 T10385)
- .envfix_ts: 위 1 의 .fail_ts (node5778, matplotlib 없음). 사용자가 06:53:54Z 에 login05 에서
  `venv/bin/python -m pip install --only-binary=:all: matplotlib "pillow>=9.5.0" loky` 로 설치. 07:02:43Z 에 assistant 가
  컨테이너에서 .fail_ts → .envfix_ts 로 이름을 바꿨다 (원 spec 에 없는 표식). **바로잡음: pillow 는 빠져 있지 않았다**
  (rdkit 의 의존으로 이미 11.3.0 이 있었다 — 위 07:02 기록의 "matplotlib·pillow·loky 누락"은 matplotlib·loky 누락이 맞다).
- 07:00:00Z 잡 24037992 `dire5` (node1023): 남은 .fail_ts 때문에 아무것도 돌지 않고 18초 만에 끝남 (공백으로 나눈 -v 목록 때문에 T01165 빠짐).
- .envfix2_ts: 잡 24038032 `d1re5` (node0934, NC=8) 에서 07:15:57 ~ 07:16:08Z, 시작 뒤 73–84초 만에
  `CouldNotGetProperty: Could not get energy`. ORCA: SMD Hessian `%pal nprocs 8` 이 `MPI_Type_match_size … MPI_ERR_ARG` 로
  끝남 — OpenMPI 를 --disable-mpi-fortran 으로 빌드한 탓 (노드 문제 아님, ENV_REPORT.md §5). 07:46:03Z 에 assistant 가
  .envfix2_ts 로 이름을 바꾸고 MPI_OK=0 으로 돌렸다.
- 그 뒤: 잡 24038078 `d1re5` 2차 (node4487, NC=1, 07:53:37Z 시작) → mpi_fortran.pbs 가 Fortran 포함 OpenMPI 4.1.8f 를
  08:47:36Z 에 확인(MPI_OK=1) → 잡 24038698 `d1A` (node5778, NC=8, 09:34:26 ~ 17:49:47Z) 가 5행을 라벨까지.

### 3. T00019 의 Hessian "수동 실행" — 수동이 아니었다. 같은 폴더를 두 잡이 동시에 돌렸다
- transition_states/NiXL8Q_ll_ad_4-8_6-7_hess_orca.out: "Host name: node4487", "Working dir.: /var/tmp/pbs.24038078.pbs/…",
  직렬, 16:54:50 KST 시작, 1시간 16분, 09:11:27Z 끝. pilot.pbs → run_task.sh → run_ts.py → autodE 가 1코어(NC=1)로 돌린 것이다.
- 문제는 잡 24038078(1코어)이 09:34Z 부터 13:24 ~ 13:33Z(qdel)까지 d1A(8코어)와 **같은 5행을 같은 폴더에서 동시에** 돌렸다는 것이다
  (13:23:47Z 에 assistant 가 알리고 사용자가 qdel). 결과: T10385 의 1코어 Hessian 이 10:45:04Z 에 d1A 의 8코어 Hessian 파일을
  덮어썼다. d1A 의 OptTS 는 10:00:36Z 에 이미 Calc_Hess true 로 시작했으므로 TS 에는 영향이 없다 (그러나 디스크의 hess .inp 에는
  %pal 이 없고 autode.log 에 24038078 의 줄이 섞여 있다). T01165 · T01206 은 d1A 의 Hessian 이 09:51Z 에 덮어썼다 (추정).
- 고친 것: 작업 풀 밖에서 계산을 돌리지 않는다 (FIX1 §3). 본실험 · D0 대조 재계산은 claim 이 있는 작업 풀(worker_pool.sh)로만 돈다.

### 4. timing.tsv 에 없는 시도 · sp 행
- 저장소 run_stage 는 단계가 끝난 뒤에만 timing.tsv 에 한 줄을 쓴다 → 도중에 죽은 시도는 남지 않았다
  (T01914 · T01916 · T02894 · T00836 의 d1pilot 1코어 시도, d1A 5행의 node4487 1코어 시도, T02935 는 timing.tsv 자체가 없음).
  → FIX1 §3: run_env.sh 의 run_stage 가 단계 시작 때 attempts.tsv 에 한 줄을 쓴다.
- sp 행: 파일럿 때의 run_task.sh 가 run_sp 를 run_stage 밖에서 불렀다 (`if [ "$cmd" = "RUN_SP" ]; then run_sp "$JOB"`).
  → 이제 sp 도 run_stage 로 부른다 (끝난 행마다 ts · stereo · ref · inputs · sp · label 여섯 행).
2026-10-06T07:20:42+0900 T05174 ts
  사유: autodE exception: CouldNotGetProperty: 
  노드: cpu0088
  조치: §9.3 1회 재실행 (autodE checkpoint 에서 이어 감)
