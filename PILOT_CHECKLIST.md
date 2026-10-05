# D1 파일럿까지 — 실행 순서

작성 2026-10-03. 대상: 새 서버의 실행자. 근거 문서는 `SPEC_D1_RUN.md`.
이 폴더의 파일만으로 S0와 파일럿까지 갈 수 있게 썼다. 과학 코드(TS 탐색, 조각 나누기,
라벨 조립)는 전부 저장소 것을 호출한다.

---

## 0. 지금 상태 (2026-10-03 갱신)

| 항목 | 상태 |
|---|---|
| 번들 6파일 sha256 | **대조 완료, 전부 일치** (`sha256sum -c sha256sums.txt`) |
| 매니페스트 11,596행 | **검산 완료, 스펙 §3.3의 26개 주장 전부 일치** (`audit_manifest.py`) |
| Si 포함 행 | 576 (스펙 수치와 일치) |
| `tests/test_method_lines_gates.py` | **28개 항목 전부 통과** — 이 컨테이너에서 실행 확인 |
| `tests/test_stereo_check.py` (번들) | **300그룹 통과** (own 708 / mirror 708 / sibling 비교 1,140, 실패 0). 이 컨테이너에 rdkit·pandas 를 깔고 D0 번들의 `fragmenter.py` 로 돌렸다 |
| 누리온 환경 | `probe.pbs` + `install.pbs` 둘 다 실행 완료 (아래 "1차 설치에서 드러난 것") |
| 1차 설치 결과 | 실패 7건. 단위 테스트는 **누리온에서도 28/28 통과**, 매니페스트 검산 OK |
| 컨테이너에서 해결한 것 | autodE(tag v1.4.5, commit `e7e71b33…` 확인) · EDA-ASM(`3d5284f6`) clone, xtb 경로 교정, D0 좌표 추출, OpenMPI 4.1.8 소스 확보 |
| D0 대조 좌표 | `full_dataset_profiles/{20,105}/p0_*.xyz` **추출 완료** |
| P2(D0 대조) 판정 | `d0_compare.py` 새로 씀. **실측 숫자로 양방향 검증** (아래 참조) |
| 2차 설치 결과 | **실패 0건.** 패키지·autodE 1.4.5(확장 3개 포함)·Si 표·env.sh·검증 17항목·테스트 3종 모두 통과. 남은 하나는 **MPI_OK=0** |
| 다음 할 일 | **`qsub nurion/mpi_fix.pbs`** → (필요하면 `mpi_rebuild.pbs`) → `qsub nurion/pilot.pbs` |

### 1차 설치(`install.pbs`)에서 드러난 것과 처리

| 사실 | 영향 | 처리 |
|---|---|---|
| **계산 노드에 `git` 바이너리가 없다** (포트만 열려 있었다) | autodE·EDA-ASM clone 전부 실패 | 이 컨테이너가 `/home01` 을 공유하므로 **여기서 clone 했다**. autodE `e7e71b33d8659fe921c16f877f9c1adddc4f9cff`(tag v1.4.5), EDA-ASM `3d5284f6`(d1-build) — 둘 다 요구 커밋과 일치. **저장소는 공개였다** |
| pip 가 pandas 2.3.3(cp39 휠 없음)을 골라 소스 빌드 → gcc 4.8.5 로 실패 | **한 번의 pip 호출이었으므로 rdkit 까지 함께 날아갔다** | `--only-binary=:all:` (→ pandas 2.3.2, 휠 있음) + **패키지마다 따로 호출**. 컨테이너에서 6개 패키지 모두 cp39 manylinux 휠이 있음을 확인했다 |
| `openmpi/3.1.0` 모듈 로드 실패 | ORCA 병렬 불가 | 1차는 `module purge` 를 했다(컴파일러 prereq 가 사라진다). 다만 ORCA 의 MPI 바이너리는 `libmpi.so.40` 을 찾고 빌드도 4.1.8 기준이라, 3.1.0 에 맞추는 대신 **OpenMPI 4.1.8 을 직접 빌드**한다. 반응 하나는 한 노드 안에서만 돌므로 패브릭 없이 빌드한다 |
| xtb 는 받아졌는데 `xtb-dist/` 로 풀렸다 | 경로 어긋남 | 컨테이너에서 `xtb-6.7.1/` 로 옮겼다. `xtb --version` 확인 |
| D0 좌표 추출 실패 | P2 불가 | tar 패턴이 틀렸다(`*/full_dataset_profiles/...` — 압축 안의 경로에는 선행 요소가 없다). 컨테이너에서 `p0_C9H11N5.xyz`, `p0_C11H10N2O4.xyz` 추출 완료 |

### ORCA 병렬 — 최종 (2026-10-04, mpi_fortran.pbs, node0934)

mpi_solve 의 해결(op=^avx + tcp)로 8코어 재실행을 했더니 **SMD 용매 Hessian 이 80초 만에 죽었다**:
`MPI_Type_match_size … MPI_ERR_ARG`. 이 함수는 Fortran 자료형만 찾는데
(`ompi/mpi/c/type_match_size.c` 51–68행) 내가 `--disable-mpi-fortran` 으로 빌드했다.
mpi_solve 시험은 용매 없는 단일점이라 이 경로를 지나지 않았다 — **실제 계산 종류로 시험하지 않은 탓**.

재빌드 `openmpi-4.1.8f`: Fortran 켬 · op-avx 빌드에서 제외 · `--without-xpmem` (CMA 로 vader 가 돈다).
시험 전부 통과: `MPI_Type_match_size` 5종 · 큰 배열 리듀스 · **SMD+Freq 4·8코어, SMD+Opt 4코어 (vader)**.

실제 반응물(T00019 의 C4H9NOSi, 16원자) SMD 단일점:

| 코어 | 시간 | 가속 | 효율 |
|---:|---:|---:|---:|
| 1 | 273 s | 1.00× | 100% |
| 4 | 95 s | 2.87× | 72% |
| 8 | 84 s | 3.25× | 41% |

설정: `mpi_root`·`env.sh` → `openmpi-4.1.8f`, `mpi_btl.txt` = `OMPI_MCA_btl=self,vader,tcp`, `MPI_OK=1`.
TS 단계 ORCA 메모리 실측: 프로세스당 0.1–0.2 GB (Hessian 151–195 bf) → 8코어×5건이어도 노드에 넉넉하다.

### ORCA 병렬 — 1차 해결 (뒤에 대체됨) (2026-10-04, mpi_solve 2차, node5777)

**원인 확정: OpenMPI 의 `op/avx` 컴포넌트.** 커널 기록:
`traps: red[31647] trap invalid opcode … in mca_op_avx.so`. 큰 배열 리듀스에서 int64 SUM 부터
죽고, `OMPI_MCA_op=^avx` 로 끄면 double·float·int64·int32·int16·int8 모든 연산이 통과한다.
KNL(Xeon Phi 7250)에는 AVX-512 BW/VL/DQ 가 없다.

**해결: `OMPI_MCA_btl=self,tcp` + `OMPI_MCA_op=^avx`** (`nurion/mpi_btl.txt`, `MPI_OK=1`).
재빌드 불필요. ORCA `%pal` 2·4·8 모두 정상 종료, 에너지 1e−12 까지 일치.

벤젠 B3LYP D3BJ def2-TZVP SP 실측:

| 코어 | 시간 | 가속 | 효율 |
|---:|---:|---:|---:|
| 1 | 415 s | 1.00× | 100% |
| 4 | 148 s | 2.80× | 70% |
| 8 | 110 s | 3.77× | 47% |

→ **처리량으로는 반응당 코어를 적게 주는 편이 낫다.** 8코어는 코어의 절반을 버린다.
병렬은 한 건의 벽시계를 줄일 때(48 h 한도) 쓴다. (SP 1점 기준. TS 최적화·Hessian 은 다를 수 있다.)

### 노드당 메모리 — 제약이 아니다 (D0 실측)

D0 의 SP 는 D1 의 SP 단계와 같은 수준이다(def2-TZVP EDA + 단독 4개, 각각 직렬, 동시 5개).
ORCA 가 출력에 남긴 "Maximum memory used" (프로그램 자체 몇백 MB 는 별도):

| | 건수 | 중앙 | 95% | 최대 |
|---|---:|---:|---:|---:|
| eda 1개 | 4,525 | 337 MB | 729 MB | 1,354 MB |
| frag 1개 (4개 중 최대) | 266 표본 | 88 MB | 233 MB | 336 MB |
| **반응 1건 = 5개 동시** | 266 표본 | **635 MB** | 1,831 MB | **2,270 MB** |

config 의 `maxcore 3500` 은 상한일 뿐 사용량이 아니다. 노드 94 GB 면 최악의 반응으로도
SP 30건 이상이 동시에 들어간다 → **노드당 동시 건수를 묶는 것은 코어(68)다.**

### 파일럿 1차 실행에서 나온 결함 (2026-10-04) — 고침

체인(`mpi_solve` → `afterany` → `pilot`)으로 08:57 KST 에 시작, `MPI_OK=0` 이라 12건×1코어.

- **C0020·C0105 가 stereo 단계에서 `ModuleNotFoundError: pilot_common`.** 번들의
  `stereo_check.py` 는 `HERE.parent / "d1_autode_pilot"` 에서 찾는다 — 번들이 저장소
  `D1_build/d1_run/` 에 놓인다는 전제다. 우리는 `/scratch/e1977a01/d1_run` 에서 돌리므로
  `/scratch/e1977a01/d1_autode_pilot` 을 찾다가 실패했다.
  → **링크 `/scratch/e1977a01/d1_autode_pilot → <repo>/D1_build/d1_autode_pilot`** 로 고쳤다.
  `pilot_common` 은 `Path(__file__).resolve()` 를 쓰므로 링크를 따라 실제 위치를 잡는다.
  체크섬이 걸린 `stereo_check.py` 도, 돌고 있는 스크립트도 건드리지 않는다. 각 단계는 새
  python 프로세스로 뜨므로 **돌고 있는 T* 10건도 stereo 에 도달할 때 이 링크를 본다.**
  `install2.pbs` 에도 넣었다.
- T* 10건은 정상 진행 중이었다. autodE 가 ORCA 를 임시 폴더에서 돌리고 끝나면 결과를
  옮기므로 겉으로는 멈춘 듯 보인다 — `reactants_and_products/` 의 mtime 으로 진행을 본다.
- `orca_direct.py` 가 우리 config 에 없는 `cfg["val"]` 을 읽지만, 그 경로(`run_reopt`)는
  검증 실험 행(`D0_reopt_*`)에서만 불린다. 파일럿 12행과는 무관함을 확인했다.

### 2차 설치에서 남은 하나 — ORCA 병렬 (MPI_OK=0)

OpenMPI 4.1.8 은 빌드됐고 `mpirun` 도 뜬다. 막힌 것은 BTL 선택이다.

```
mca_btl_vader: libxpmem.so.0: cannot open shared object file   ... (ignored)
A requested component was not found, or was unable to be opened.
```

configure 가 시스템 xpmem 헤더를 집어 `vader`(공유메모리 BTL)를 xpmem 의존으로 빌드했고,
계산 노드에 그 런타임 `.so` 가 없다. 그런데 저장소 `pilot_env.sh` 가
`OMPI_MCA_btl=self,vader,tcp` 로 **vader 를 요구**하므로, 못 열리면 거기서 끝난다.
(내가 `--without-cma` 까지 준 것도 실수였다 — CMA 는 리눅스 3.2+ 의 정상 고속 경로다.)

`mpi_fix.pbs` 를 돌린 결과 (2026-10-03, node0166): **BTL 은 원인의 일부일 뿐이었다.**

| 조합 | 결과 |
|---|---|
| `self,tcp` · `^vader` | BTL 통과 → 실행됨 → **rank 2 가 signal 4 (Illegal instruction)** |
| `self,sm,tcp` · `self,vader,tcp` | vader 를 요구해 컴포넌트 열기에서 실패 |

넷 다 `orca_startup_mpi` 에서 끝난다. `libxpmem` 은 노드에 아예 없다(경로 추가로는 안 된다).
직렬 ORCA 는 같은 노드에서 정상 종료한다 — 즉 AVX2 명령 자체는 돈다.

가장 유력한 원인은 **OpenMPI 4.1 의 `op/avx` 컴포넌트**다. KNL 에는 AVX-512BW/VL 이
없는데 이 컴포넌트의 CPUID 판정이 어긋나 BW 명령을 실행하는 부류의 버그가 있고,
리듀스가 처음 불릴 때 특정 rank 만 죽는 양상이 관측된 것과 맞는다.
`OMPI_MCA_op=^avx` 하나로 끝날 수 있다.

`mpi_rebuild.pbs` 1차는 **configure 단계에서 거부**됐다
(`source directory already configured`) — install2 가 소스 트리 안에서 configure 했기 때문에
out-of-tree 빌드가 막혔다. 새로 풀어서 빌드해야 한다.

**`mpi_solve.pbs` 1차 (2026-10-04, node5778 Xeon Phi 7250)** 에서 확정된 것:
ISA 에 `avx512bw/vl/dq` 없음, `orca_startup_mpi` 는 SIGILL 없이 뜸, `btl=self,tcp` 로
4-rank `MPI_Init`+`MPI_Allreduce` 성공. 그 뒤 ORCA `%pal 4` 에서 rank 1 이 SIGILL.
**잡은 거기서 끊겼다 — 내 버그다.** `trial()` 안의 `set -e` 가 스크립트 전체에 errexit 를
켜서 첫 실패에서 잡이 끝났고, `op=^avx` 시험은 돌지 않았다. 또 1차의 Allreduce 는 원소
1개짜리라 op/avx 의 벡터 경로를 타지 않았다 — "OpenMPI 는 멀쩡하다" 는 그만큼만 맞다.

2차 판에서 고친 것: `-e` 를 어디서도 안 쓴다 · MPI 리듀스를 원소 100,000개로 타입별
(double/float/int64/int32/int16/int8, SUM·MAX·BAND·BOR) 따로 돌린다 · 터진 `.so` 를
dmesg 와 libSegFault 역추적으로 지목한다 · 경로가 아니라 파일 이름으로 분류한다
(ORCA 폴더 이름에 `openmpi418` 이 들어 있어 경로로 보면 오분류된다).

그래서 **`nurion/mpi_solve.pbs` 하나로 합쳤다.** 원인에 따라 하는 일이 달라지므로
사람이 중간 판단을 하지 않아도 되게 만들었다.

| 단계 | 하는 일 | 걸리면 |
|---|---|---|
| B | `orca_startup_mpi` 단독 실행, `rc=132(SIGILL)` 인지 | **ORCA 의 AVX2 MPI 바이너리가 KNL 에서 못 도는 것.** 어떤 MPI 를 빌드해도 소용없다 → 비AVX2 ORCA 빌드가 필요하다. 1분 만에 가려지고 바로 끝낸다 |
| A | `MPI_Init` + `MPI_Allreduce` 만 하는 프로그램. 실패하면 `op=^avx` 로 재시도 | **`op/avx` 가 원인.** 재빌드 없이 환경변수 하나로 끝난다 |
| C | ORCA 조합 8개 (`op=^avx` 2/4/8코어, `coll=^tuned`, `btl=self`, btl 미지정 …) | 되는 조합을 찾으면 거기서 멈춘다 |
| D | **A·C 가 전부 실패할 때만** 재빌드. 새로 풀고 `--without-xpmem --without-knem --enable-mca-no-build=op-avx`, CMA 켬, 새 접두사 `openmpi-4.1.8nx`. 끝나면 `env.sh`·`config_run.yaml` 의 `mpi_root` 를 자동으로 돌린다 | 두 용의자를 한 빌드로 함께 없앤다 |
| E | 이긴 조합으로 벤젠 def2-TZVP SP 를 직렬/4/8코어로 재서 **가속비·효율·에너지 일치** | P7(비용) 판단에 쓴다 |

결과는 `nurion/mpi_btl.txt` + `mpi_status.txt` 에 스스로 기록한다.
`op/avx` 로 끝나면 재빌드(35분)를 아예 건너뛴다.

`run_task.sh` 는 `pilot_env.sh` 를 source 한 **뒤에** `mpi_btl.txt` 의 값으로 덮어쓴다.
저장소 코드는 건드리지 않는다.

### 저장소를 읽고 고친 우리 코드의 결함 둘

1. **`pilot_env.sh` 는 `PILOT_DIR` 이 없으면 source 즉시 죽는다**(`${PILOT_DIR:?}`).
   `run_task.sh` 가 세우지 않았다 → 12건 전부 시작도 못 했을 것. 고쳤다.
2. **`pilot_common.n_cores()` 는 `SLURM_CPUS_PER_TASK` 를 읽는다**(없으면 1).
   PBS 에는 없는 변수다 → MPI 가 되더라도 TS 단계가 직렬로 돌았을 것.
   `pilot.pbs` 가 `SLURM_CPUS_PER_TASK=$NC` 로 넘긴다.

그리고 확인한 좋은 소식 둘.

- **`run_sp` 는 ORCA 5개를 각각 직렬로 동시에 돌린다**(`%pal nprocs 1`). 즉 **SP 단계는 MPI 와
  무관하다**. MPI 가 안 되면 TS 단계만 느려진다.
- **저장소 `build_sp_inputs.py` 가 이미 SMD 규칙을 강제한다** (62–63행:
  `eda.count("SMD(water)") != 3 or "%cpcm" in eda or "CPCM(water)" in eda` → 오류).
  우리 `method_lines.py` 는 독립적인 두 번째 검사이고, 두 규칙이 일치한다.

### 매니페스트의 `d0_*` 기준값은 우리 D0 결과가 아니다 (2026-10-03 확인)

`pilot_manifest.csv` 의 C0020 / C0105 행에 실린 `d0_*` 아홉 값을
우리 D0 산출물(`b3lyp_eda_bundle/work/labels_all.json`, rxn_id 20·105)과 대조했다.

| 항목 | 매니페스트 기준 | 우리 D0 실측 | 차이 |
|---|---:|---:|---:|
| `d1`, `d2`, `disp`, `cds` | — | — | **0** (완전 일치) |
| `barrier` | −8.4755 / 11.3883 | −8.4752 / 11.3883 | ~1e−4 |
| `elst` | −48.311 / −60.939 | −36.172 / −48.629 | **−12.1 / −12.3** |
| `cpcm` | −6.230 / **+4.175** | −12.079 / **−8.517** | +5.9 / **+12.7, 부호 반전** |
| `oi` | −49.921 / −68.547 | −49.014 / −64.624 | −0.9 / −3.9 |
| `pauli_dft` | 87.731 / 120.864 | 87.242 / 120.887 | +0.5 / −0.02 |

사용자가 지시한 규칙("FRAG 에서 SMD 가 빠지면 elst 가 약 −11 kcal/mol 틀어지고 cpcm 의
부호가 뒤집힌다")과 **그대로 들어맞는다**. 즉 기준값은 FRAG 문자열에 `SMD(water)` 를
넣고 다시 계산한 값이고, 우리 D0 캠페인은 FRAG 에 `CPCM(water)` 를 썼다.

따라서

- **P2 는 형식 대조가 아니라 용매 처리가 맞는지 보는 유일한 수치 검사다.** G1~G3 항등식은
  양쪽 다 통과한다(실제로 그렇게 확인했다). 입력 문자열 검사(`method_lines.py`)와
  유전율 검사(78.3550 대 80.1510)와 함께 세 겹이 된다.
- 기하와 조각 나누기는 양쪽이 같다(`d1`·`d2`·`disp`·`cds`·`barrier` 가 일치). 어긋나는 것은
  용매 항뿐이다. P2 가 탈락하면서 이 네 값이 맞는다면 원인은 계산이 아니라 입력 문구다.
- 부수적으로, **D0 의 5,093개 라벨 중 `elst`·`cpcm`·`oi`·`pauli_dft` 채널은 같은 사유로
  어긋나 있다.** `d1`·`d2`·`barrier`·`disp`·`cds` 는 영향이 없다. D0 를 쓸 일이 있으면
  이 구분을 지킬 것. (D1 은 처음부터 올바른 방식으로 간다.)

`d0_compare.py` 는 이 두 경우를 실제 숫자로 양방향 검증했다. 기준값을 그대로 넣으면
통과(최대 차이 0.004), 우리 D0 실측값을 넣으면 탈락하며 "FRAG 에 SMD 가 빠진 모양"과
"기하는 같고 용매만 틀어졌다"를 지목한다.

## 1. 이 폴더의 파일

| 파일 | 역할 | 출처 |
|---|---|---|
| `SPEC_D1_RUN.md` `config_run.yaml` `d1_manifest.csv` `tasks.csv` `pilot_*.csv` `stereo_check.py` `tests/test_stereo_check.py` | 받은 번들 | 사용자 |
| `audit_manifest.py` | 매니페스트를 스펙 주장과 대조 | 새로 씀, **실행 확인함** |
| `method_lines.py` | **§6.4 check_method_lines.** `eda.inp`에 `SMD(water)` 3회·`%cpcm` 없음, 단독 4개에 `smd true` | 새로 씀, **테스트 통과** |
| `orca_parse.py` | ORCA 출력 읽기 + 균일성 게이트. 유전율 78.3550 대 80.1510로 SMD 누락 진단 | 새로 씀, **테스트 통과** |
| `gates.py` | §7.2 G1–G3 + 보조 게이트 + 플래그 | 새로 씀, **테스트 통과** |
| `aggregate_run.py` | §10 산출물, §9.4 중간 점검, §8.3 파일럿 판정 | 새로 씀, 미실행 |
| `run_task.sh` | 사슬 실행 + §9.3 인프라 1회 재실행 | 새로 씀, 미실행 |
| `worker.sh` | SLURM 작업 풀 — 누리온에서는 쓰지 않는다 (`nurion/pilot.pbs` 가 대신한다) | 새로 씀, 미실행 |
| `install_env_host.sh` | 환경 설치·검증 (SLURM 판) — 누리온에서는 `nurion/install.pbs` 를 쓴다 | 새로 씀, 미실행 |
| `s0_host.sh` `manifest_s0.csv` | Phase S0 (SLURM 판) — install.pbs 8–9단계가 대신한다 | 새로 씀, 미실행 |
| `tests/test_method_lines_gates.py` | 위 세 모듈의 단위 테스트 (QM 없음, 합성 출력) | 새로 씀, **28/28 통과** |
| `sha256sums.txt` | 번들 체크섬 | 새로 씀, 대조 완료 |
| `nurion/probe.pbs` | 환경 판정 (계산 없음) | 새로 씀, **실행 완료** |
| `nurion/install.pbs` | 환경 설치 + 검증 + 단위테스트 (PBS) | 새로 씀, 제출 대기 |
| `nurion/pilot.pbs` | 파일럿 12건, 한 노드 동시 실행 (PBS) | 새로 씀, 제출 대기 |
| `nurion/env.sh` | 모듈·PATH·venv — install.pbs 가 생성 | 아직 없음 |
| `d0_compare.py` | **P2 판정** — D0 대조 9타깃 0.1 kcal/mol, 어긋난 모양으로 원인 지목 | 새로 씀, **양방향 검증 완료** |

---

## 2. 순서 — 누리온(PBS Pro)

스펙은 SLURM 기준이다. 누리온은 PBS 이므로 `sbatch`/`srun`/`squeue` 를
`qsub`/`qstat` 으로 바꾸고, 작업 풀 대신 **한 노드 안에서 N건 동시**(b3lyp 캠페인에서
검증된 방식)로 돈다. 파일럿은 12건이라 풀이 필요 없다.

### E. 환경 — 2차 설치

```bash
cd /scratch/e1977a01/d1_run
qsub nurion/install2.pbs         # OpenMPI 빌드 때문에 30~60분, normal 큐
qstat -u $USER
cat nurion/install2.log          # 끝나면
```

`install2.pbs` 가 하는 일 (멱등).

| 단계 | 내용 |
|---|---|
| 0 | 컨테이너가 해 둔 것 7개 확인 (없으면 바로 멈춘다) |
| 1 | **OpenMPI 4.1.8 빌드** → `/home01/e1977a01/d1_env/openmpi-4.1.8` (패브릭 없음, 단일 노드용) |
| 2 | ORCA `%pal nprocs 4` 재판정 → `nurion/mpi_status.txt` |
| 3 | 파이썬 패키지 — `--only-binary=:all:`, 패키지마다 따로 (pandas 실패는 치명적이지 않다) |
| 4 | autodE 1.4.5 를 받아 둔 소스에서 빌드 (`--no-build-isolation`, gcc 10.2) |
| 5 | Si 추가 (§4.4) 3파일 — `"Br": 1.20` / `"Br": 35` 문자열이 실제 파일과 일치함을 확인했다 |
| 6 | `config_run.yaml` 의 `mpi_root` + **`nurion/env.sh`** 생성 |
| 7 | 검증 17항목 (마지막 셋은 **모듈이 안 올라간 새 로그인 셸**에서 재현) |
| 8 | 단위 테스트 3종 |

마지막 줄의 `실패 0 건` 이 아니면 파일럿을 시작하지 않는다.

**`nurion/env.sh` 가 왜 필요한가.** venv 의 python 은 `module python/3.9.5` 가 깔아 주는
`libpython3.9.so` 에 의존한다. 모듈 없이 부르면 `error while loading shared libraries` 로
죽는다. 그래서 모듈·PATH·MPI·`PILOT_DIR` 를 파일 하나에 적어 두고 `pilot.pbs` 가 source 한다.

### S0. 사전 점검

install.pbs 의 8–9단계가 스펙 S0 의 1–5단계(환경·체크섬·매니페스트·단위테스트·Si 표)를
대신한다. 남은 것은 smoke 사슬(HCNO + 에틸렌)인데, 이것은 파일럿 첫 건이 같은 경로를
지나므로 파일럿으로 합친다. `s0_host.sh` 는 SLURM 용이라 쓰지 않는다.

### P. 파일럿 (§8)

```bash
cd /scratch/e1977a01/d1_run
qsub nurion/pilot.pbs                        # 12행(10 D1 + D0 대조 2), 48h

# 조절
qsub -v PAR=6,NC=10 nurion/pilot.pbs         # 동시 건수 / 반응당 코어
qsub -v JOBS="T00019 T00879" nurion/pilot.pbs  # 일부만

# 진행 확인 (한 번짜리 명령)
qstat -u $USER
tail -40 nurion/pilot.pbslog
ls /scratch/e1977a01/d1_scratch/jobs/*/.done_label 2>/dev/null | wc -l
ls /scratch/e1977a01/d1_scratch/jobs/*/.fail_* 2>/dev/null | sed 's/.*\.fail_//' | sort | uniq -c
tail -5 nurion/logs/T00019.log

# 끝나면 판정
source nurion/env.sh
$D1_PY aggregate_run.py --pilot --manifest pilot_manifest.csv
$D1_PY gates.py /scratch/e1977a01/d1_scratch/jobs/T00019
$D1_PY method_lines.py /scratch/e1977a01/d1_scratch/jobs/T*      # SMD 3회 강제
```

pilot.pbs 는 시작하자마자 전제 13개를 확인하고 하나라도 없으면 **즉시** 끝난다
(48시간을 헛되이 잡지 않는다). 사슬은 `ts → stereo → ref → inputs → sp → label`,
각 단계는 `.done_<단계>` / `.fail_<단계>` 로 멱등이라 다시 `qsub` 하면 이어 간다.

판정 P1–P7은 스펙 §8.3. P2 는 `aggregate_run.py --pilot` 이 `d0_compare.py` 를 불러
자동으로 본다(`results/P2.json`). P7(비용)만 `qstat -x` 집계로 따로 본다.

### M. 본실험 (§9)

11,596행은 한 노드로는 안 된다. 파일럿 벽시계를 보고 노드 수를 정한 뒤
`tasks.csv` 를 쪼개 `qsub` 한다(b3lyp 캠페인의 샤드 방식). 끝난 작업 300건,
그 뒤 2,000건마다 `aggregate_run.py --interim`.

## 3. 반드시 지킬 규칙 (사용자 지시)

`%eda`의 FRAG 문자열은 바깥 용매 설정을 물려받지 않는다.

- `eda.inp`: 머리줄 + FRAG1 + FRAG2 **세 곳 모두** `SMD(water)`. `%cpcm` 블록 없음.
- 단독 4개: `CPCM(water)` + `%cpcm smd true smdsolvent "water" end`.
- 빠지면 `elst`가 약 −11 kcal/mol 틀어지고 `cpcm` 부호가 뒤집힌다. **G1–G3 항등식으로는
  잡히지 않는다.**

이 때문에 검사를 두 겹으로 두었다.
1. 입력 문자열: `method_lines.py` — `SMD(water)` 3회, `%cpcm` 부재, 전하 합.
2. 출력 증거: `orca_parse.py` — 조각 출력의 유전율이 78.3550(SMD)인지, 80.1510(CPCM)인지.
   후자가 보이면 FRAG 문자열에 SMD가 빠진 것이다.

`gates.py`는 둘 다 통과해야 라벨을 인정한다.

---

## 4. 지금 바로 치는 명령

```bash
cd /scratch/e1977a01/d1_run
JID=$(qsub nurion/mpi_solve.pbs)         # 원인에 따라 5분~1.5시간
qsub -W depend=afterany:$JID nurion/pilot.pbs
```

MPI 작업이 끝나면 파일럿이 **자동으로 이어 돈다**. 되는 조합을 찾으면
`mpi_btl.txt`·`mpi_status.txt` 에 스스로 기록하고, 파일럿은 그 값을 읽어
8건×8코어 또는 12건×1코어로 갈린다. 큐 대기를 두 번 기다릴 필요가 없다.

`MPI_OK=0` 으로 남아도 파일럿은 돌아간다 — `pilot.pbs` 가 12건×1코어로 자동 전환한다.
SP 단계는 MPI 와 무관하므로 영향은 TS 단계 속도뿐이다. 다만 TS 가 지배적이므로
그 경우 파일럿 벽시계를 보고 본실험 규모를 다시 판단한다 (P7).
