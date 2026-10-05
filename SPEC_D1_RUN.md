# SPEC_D1_RUN — D1 데이터셋 생성 (TS 11,596건: TS 탐색 → 8채널 EDA/ASM 라벨 → 게이트)

작성 2026-10-03 · 소유자: Yeseo (yeseolee-chem/EDA-ASM) · 실행: 새 서버의 Claude Code
위치: 저장소 `D1_build/d1_run/` (이 문서와 함께 받은 번들을 여기에 푼다)

이 문서는 이 계산을 처음 보는 실행자를 위해 쓴 것이다. 1절(배경)을 먼저 읽고, 2절(규칙)을 읽은 뒤, 0절의 순서대로 진행한다.

---

## 0. 할 일, 순서대로

| 단계 | 내용 | 끝나면 |
|---|---|---|
| **E** 환경 (§4) | 서버 파악, 소프트웨어 확인·설치, config 작성, Si 패치, 실행 스크립트 준비 | `ENV_REPORT.md` 보고. STOP 조건이면 멈춤 |
| **S0** 사전 점검 (§5) | 가장 작은 반응 하나로 전체 사슬을 처음부터 끝까지 돌림 | PASS여야 다음 단계 |
| **P** 파일럿 (§8) | D1 10행 + D0 대조 2행 | `PILOT_REPORT.md` 커밋. 판정 P1–P7이 모두 통과하면 **사용자 승인을 기다리지 않고** M으로 진행 |
| **M** 본실험 (§9) | 11,596행 전부 (파일럿에서 끝난 행은 건너뜀) | 중간 점검마다 `INTERIM_k.md` |
| **F** 정리 (§10) | 라벨 집계, 게이트 통과 데이터셋 확정, 보고서 | `RUN_REPORT.md` 커밋, 사용자에게 보고 |

STOP 조건(§12)에 걸리면 다음 단계로 가지 않고 사용자에게 보고한다. 우회하거나 기준을 바꾸지 않는다.

---

## 1. 배경: 무엇을, 왜, 어떻게 계산하나

### 1.1 반응

- **[3+2] 고리화 첨가.** 원자 3개짜리 조각(**1,3-dipole**)과 원자 2개짜리 조각(**dipolarophile**, C=C 또는 C≡C)이 만나 5원 고리를 만든다. 새 결합 두 개가 한 단계에서 함께 생긴다.
- **전이상태(TS).** 반응 경로에서 에너지가 가장 높은 구조다. 새 결합 두 개가 반쯤 생긴 상태이고, 보통 형성 결합 길이는 2.0–2.6 Å이다.
- 이 계산은 반응 하나마다 TS 구조 하나를 찾고, 그 구조에서 에너지를 8개 항으로 나눠 기록한다.

### 1.2 8채널이란

TS에서의 활성화 에너지를 두 단계로 나눈다.

**(1) 변형과 상호작용 (ASM, Bickelhaupt & Houk 2017)**

```
ΔE‡ = d1 + d2 + E_int
```

| 항 | 뜻 |
|---|---|
| `d1` | dipole을 편한 구조(기준 구조)에서 TS 안의 모양으로 구부리는 데 드는 에너지 |
| `d2` | dipolarophile에 대해 같은 것 |
| `E_int` | 구부러진 두 조각이 TS 위치에서 서로 주고받는 에너지 |

**(2) 상호작용을 6개로 (EDA, ORCA 6.1.1의 EDA 표)**

| 채널 | ORCA 출력 항목 | 뜻 |
|---|---|---|
| `elst` | Electrostatic Energy | 정전기 인력 |
| `pauli_dft` | Pauli Energy **+** Delta E^0(XC) | 채워진 궤도끼리의 반발 |
| `oi` | Orbital Energy | 궤도 섞임(전하 이동, 편극) |
| `disp` | Delta Dispersion | 분산력 (D3BJ) |
| `cpcm` | Delta CPCM Dielectric | 용매 유전체 항 |
| `cds` | Delta SMD CDS correction | 용매 비정전 항 |

**8채널 = d1, d2 + 위 6개.** 이것이 이 데이터셋의 라벨이다.

### 1.3 왜 계산이 TS 하나당 5번인가

라벨 하나에 ORCA 단일점 계산 5개가 필요하다. 모두 B3LYP-D3(BJ)/def2-TZVP, 물 용매(SMD)다.

| # | 입력 | 구조 | 주는 값 | basis |
|---|---|---|---|---|
| 1 | `eda.inp` | TS 전체 (두 조각을 표시) | 전체 에너지 `E(AB)`, EDA 표(6채널, Bond Energy) | 전체 |
| 2 | `frag1_dist.inp` | TS에서 잘라낸 dipole | `E(frag1_dist)` | dipole 자기 basis |
| 3 | `frag1_rel.inp` | dipole 기준 구조 | `E(frag1_rel)` | dipole 자기 basis |
| 4 | `frag2_dist.inp` | TS에서 잘라낸 dipolarophile | `E(frag2_dist)` | dipolarophile 자기 basis |
| 5 | `frag2_rel.inp` | dipolarophile 기준 구조 | `E(frag2_rel)` | dipolarophile 자기 basis |

`eda.inp`를 돌리면 ORCA가 조각별 SCF를 스스로 두 번 더 돌려 `eda_frag1.out`, `eda_frag2.out`을 만든다. 그래서 출력은 7개다.

**basis를 맞추는 규칙 (가장 중요한 규칙):**

```
d1       = E(frag1_dist) − E(frag1_rel)          # 둘 다 dipole 자기 basis
d2       = E(frag2_dist) − E(frag2_rel)          # 둘 다 dipolarophile 자기 basis
eint_spe = E(AB) − E(frag1_dist) − E(frag2_dist)
barrier  = E(AB) − E(frag1_rel)  − E(frag2_rel)
```

- `d1`, `d2`는 **반드시 2–5번의 단독 계산에서** 얻는다. `eda_frag*.out`에서 읽으면 안 된다.
- 이유: `eda_frag*.out`은 상대 조각의 basis(ghost)를 포함한 계산이다. 여기서 뒤틀린 구조 에너지를 읽고 단독 계산에서 기준 구조 에너지를 읽으면, 한 뺄셈 안에서 서로 다른 basis를 비교하게 된다.
- 6채널은 ORCA의 EDA 표에서 읽는다. 표의 **Hartree 열**을 읽는다(kcal/mol 열은 소수 둘째 자리까지라 반올림 오차가 쌓인다).

**SMD를 5개 입력 모두에 따로 적는 규칙:**

- `eda.inp`는 머리줄과 `%eda`의 `FRAG1`, `FRAG2` 문자열 **세 곳 모두**에 `SMD(water)`를 적는다. `%eda`의 FRAG 문자열은 바깥의 용매 설정을 물려받지 않는다.
- 단독 계산 4개는 `CPCM(water)` + `%cpcm smd true smdsolvent "water" end` 블록으로 적는다(복합체 수준에서 `SMD(water)`와 같은 결과).
- FRAG 문자열에서 SMD가 빠지면 `elst`가 약 −11 kcal/mol 틀어지고 `cpcm`의 부호가 뒤집힌다. 항등식 검사로는 잡히지 않으므로 입력 문자열을 직접 검사한다(`check_method_lines`).

**이음매(BSSE):** `d1`, `d2`는 자기 basis, 6채널은 합친 basis에서 나오므로 8채널의 합은 `barrier`와 정확히 같지 않다. 그 차이를 `bsse_shift_kcal = eint_spe − e_bond`라는 별도 열로 둔다. 8채널의 합이 `barrier`와 완전히 같게 나오면 오히려 조립이 잘못된 것이다.

### 1.4 D0와 D1

- **D0** = Coley 그룹의 공개 데이터셋(Stuyver, Jorner & Coley 2023)의 [3+2] 반응 5,260건. 그 TS 구조에 위 조리법으로 라벨을 붙인 것이 저장소 루트의 `labels_all.json`이다.
- **D1** = 이번에 새로 만드는 설계 데이터셋. dipole 5종 × dipolarophile 골격 12종 × 치환기 21종 × 부착 4종으로, 한 번에 한쪽만 바꾼다.
- **원칙: D1은 D0와 똑같은 방법으로 만든다.** 그래야 둘을 합쳐 쓸 수 있다. 그래서 TS 탐색은 Coley의 절차(autodE)를 그대로 따르고, 라벨은 `labels_all.json`을 만든 코드를 그대로 불러 쓴다.

### 1.5 전체 흐름 (TS 한 건)

```
반응 SMILES
  └─ ts      autodE: 반응물·생성물 conformer(xTB) → DFT 최적화 → TS 탐색 → TS 검증 → 진동수 → 단일점
  └─ stereo  TS가 요청한 입체 이성질체인지 확인 (QM 없음)                          [이번에 추가]
  └─ ref     dipole 기준 구조 결정 (Coley의 입체 호환 규칙)
  └─ inputs  조각 나누기 + ORCA 입력 5개 작성
  └─ sp      ORCA 단일점 5개 (출력 7개)
  └─ label   8채널 조립 + 게이트
```

앞 단계가 실패하면 뒤 단계는 돌지 않는다. 그래서 **TS를 찾은 행에만 EDA를 계산한다.**

---

## 2. 규칙 (위반 시 즉시 중단하고 보고)

**방법 고정**
- `config_run.yaml`의 `ts_stage`, `sp_stage`, `gates` 블록은 고치지 않는다. 이론 수준, 키워드, 임계값, 기준 구조 규칙을 바꾸는 것은 사용자 결정이다.
- TS 엔진은 ORCA다. Gaussian이 서버에 있어도 쓰지 않는다(검증은 모두 ORCA로 했다).
- autodE 코드를 고치지 않는다. IRC를 하지 않는다.
- **반응(행)당 autodE 1회 실행.** 여러 번 돌려 좋은 것을 고르지 않는다. seed를 고정하는 패치도 하지 않는다. 라벨의 정의가 "autodE 1회 실행이 찾은 TS 한 점"이고 D0가 그렇게 만들어졌기 때문이다.
- 라벨·입력·분할 코드는 저장소 것을 **import해서** 쓴다. 새로 작성하지 않는다. 예외는 §4.4의 Si 추가뿐이다.

**서버 사용**
- 계산은 전부 스케줄러(sbatch 등)로 계산 노드에서 돌린다. 로그인 노드에서는 제출·조회·git 같은 한 번짜리 명령만 쓴다. 로그인 노드에 상주 프로세스(nohup, 루프, 폴링)를 두지 않는다.
- 저장소 `CLAUDE.md`의 한도(벽시계 48시간, MaxJobs 10, MaxSubmit 20)는 UBAI 클러스터의 것이다. 이 서버의 한도는 §4.1에서 확인해 그 값으로 바꿔 적용한다. 원칙(계산 노드만, 멱등, 원자적 쓰기)은 그대로다.
- 모든 단계는 멱등이어야 한다. 결과를 원자적으로 쓰고, `.done_<stage>`가 있으면 건너뛴다.

**실패 처리**
- 과학적 실패(TS 없음, 게이트 탈락, 입체 불일치)는 `.fail_<stage>`로 기록하고 끝낸다. 다시 돌리지 않는다.
- 인프라 실패(ORCA/MPI 비정상 종료, 노드 장애)만 §9.3 규칙으로 **1회** 다시 돌린다.
- 재실행은 모두 `RETRIES.md`에 적는다.

**읽기 전용**
- `labels_all.json`, `label_true/**`, `D1_build/d1_autode_pilot/results/**`, `D1_build/validation/results/**`.

**보고**
- 숫자는 실제로 읽은 파일에서 가져온다. 추정은 추정이라고 적는다.

---

## 3. 준비물

### 3.1 저장소

```bash
git clone https://github.com/yeseolee-chem/EDA-ASM.git
cd EDA-ASM && git checkout d1-build        # 기준 commit 3d5284f
```

쓰는 코드(모두 이 branch에 있음):

| 경로 | 역할 |
|---|---|
| `D1_build/d1_autode_pilot/` | 단계별 실행 코드: `run_ts.py`, `make_reference.py`, `build_sp_inputs.py`, `assemble.py`, `pilot_common.py`, `pilot_env.sh`(`run_stage`, `run_sp`), `stereo_utils.py`, `install_env.sh`, `s0_preflight.sh` |
| `D1_build/validation/` | `worker.sh`, `run_task.sh`(작업 풀), `analysis/rmsd.py`, `analysis/validation_report.py`(`_orca_ok`), `config_val.yaml`(검증된 설정), `val_manifest.csv` |
| `analysis/espley_xtb_repro/fragmenter.py` | 조각 나누기(그래프 규칙) |
| `analysis/b3lyp_full/build_strategy/graph/build_inputs_graph.py` | ORCA 입력 문구 |
| `label_true/scripts/` | `stage3_parse.py`(라벨 조립), `smd_relabel_build_inputs.py`, `smd_relabel_audit.py`(감사) |
| `labels_all.json` | D0 라벨(대조용 기준값) |

먼저 읽을 문서: `D1_build/d1_autode_pilot/SPEC_D1_pilot.md`, `D1_build/validation/VALIDATION_SPEC.md`, `D1_build/validation/results/VALIDATION_REPORT.md`. 이 문서에 없는 세부 규칙은 그 문서들을 따른다.

### 3.2 번들 (이 문서와 함께 받음 → `D1_build/d1_run/`)

| 파일 | 내용 | 줄 수 | sha256 |
|---|---|---|---|
| `SPEC_D1_RUN.md` | 이 문서 | | |
| `d1_manifest.csv` | 본실험 목록. **TS 한 건 = 한 행** | 11,596 + 머리줄 | `d6abae6446d3fd294db706cebcbc290771f712803033e12695cb5a75bcee06f5` |
| `tasks.csv` | 작업 풀용 목록 (우선순위 = 부착 단계 1–4) | 11,596 + 머리줄 | `5d7b3e7b36238f9633a017f7117a5d72f89c3a44d44c23fb52612974a2dd6017` |
| `pilot_manifest.csv` | 파일럿 12행 (D1 10 + D0 대조 2) | 12 + 머리줄 | `ebba88503bb5af87cf16950f313fb548d612d7c289072bbacfbff37317f4145a` |
| `pilot_tasks.csv` | 파일럿 작업 목록 | 12 + 머리줄 | `ebd4fd006b019d67eddeffac98359fb077b5df9a5aa05604d666f20d4580cd2a` |
| `config_run.yaml` | 설정. `host`와 `run` 블록만 고친다 | | |
| `stereo_check.py` | 새 단계 `stereo` (§6.2) | | `5251fcb87421b68d0c4cc21280693c5db77ea4862f41862c5f0698e41af43685` |
| `tests/test_stereo_check.py` | 그 단위 테스트 (QM 없음) | | `c77ab4f2b2d541e3db9f4852cb6b0d8f1086dcbc875586ad78d6b28fe1f1f100` |

풀고 나서 `sha256sum`으로 대조한다. 다르면 STOP.

### 3.3 매니페스트 요약 (`d1_manifest.csv`)

| 항목 | 값 |
|---|---|
| TS 행 | **11,596** |
| 반응물 조합 | 6,460 |
| regio(방향)까지 구분한 반응 | 8,226 |
| 형제 TS가 있는 반응 | 2,410 (2개짜리 1,930, 4개짜리 480) |
| 원소 | H, C, N, O, F, Si, S, Cl, Br. 모두 중성, 단일항 |
| 무거운 원자 수 | 중앙값 17, 최대 30 |

- 설계: R1 계열(R1 81종, R2 = H), R2 계열(R2 80종, R1 = H), 고정 골격(R1만 81종).
- 3,8-dimethylcyclooctyne(슬라이드의 D'')은 cis와 trans 두 분자를 모두 넣었다(`DppC`, `DppT`).
- 부착 단계별 누적 행 수: 직결 2,956 → +para 5,836 → +meta 8,716 → +ortho 11,596. `job_id`는 이 순서로 매겼다(`T00001`–`T11596`).
- dipole별: nitrile oxide 2,096 · azide 2,096 · azomethine ylide 2,334 · nitrone 2,736 · carbonyl ylide 2,334.
- 골격 코드별: A 1,045 · Ap 808 · AppE 645 · AppZ 645 · B 2,570 · Bp 1,290 · C 1,045 · Cp 405 · D 1,045 · Dp 808 · DppC 645 · DppT 645.

**형제 TS와 입체 지정.** 한 반응(같은 반응물, 같은 방향)에서 입체 배치만 다른 TS가 여럿 있을 수 있다. 노보넨의 exo/endo 접근, dipole 쪽 탄소 C(R1)의 배치가 그 예다. 매니페스트는 이들을 각각 한 행으로 두고, **생성물 SMILES에 상대 배치를 적어** 구분한다. autodE는 첨가 반응의 TS를 생성물 쪽에서 출발해 찾으므로, 생성물 SMILES의 입체 표지가 TS를 고른다. 거울상은 같은 것으로 보았다. 열 설명은 부록 A.

로컬 검증(이미 마침): 전 행이 저장소의 `fragmenter.smiles_reactants_and_formed`, `dipole_smiles_index`, `stereo_utils.dipole_backbone`을 오류 없이 통과했고, 형성 결합 2개, 두 조각 전하 0을 확인했다.

---

## 4. Phase E — 환경

### 4.1 서버 파악 (가장 먼저)

아래를 확인해 `D1_build/d1_run/ENV_REPORT.md`에 적는다.

| 항목 | 확인할 것 |
|---|---|
| 스케줄러 | 종류(SLURM인지), 파티션, 노드당 코어·메모리 |
| 한도 | 최대 벽시계, 동시 실행 수, 대기열 제출 수, array 원소를 개별로 세는지 |
| 배정 자원 | 남은 코어시간, 사용 기한 |
| 저장 | scratch 경로와 용량, 자동 삭제 정책 |
| 네트워크 | 로그인 노드와 계산 노드의 외부 접속 여부(pip, git, figshare) |
| 컴파일러 | gcc, g++ (autodE 확장 빌드용) |
| 계산 노드에서 제출 | 계산 노드 안에서 `sbatch`가 되는지 (§9.2의 재제출 방식 결정) |

**STOP하고 사용자에게 물을 조건**
- 스케줄러가 SLURM이 아님(`worker.sh`의 claim 인수 로직이 `squeue`를 쓴다).
- 배정 자원이 예상 비용(§11, 약 12만 코어시간)에 못 미침. 이 경우 임의로 범위를 줄이지 말고, 우선순위 순서로 얼마까지 갈 수 있는지를 보고한다.

### 4.2 소프트웨어

| 항목 | 버전 | 비고 |
|---|---|---|
| ORCA | **6.1.1 정확히** | 다른 버전은 EDA 채널 정의가 다르다. 게이트가 출력의 `Program Version 6.1.1`을 검사한다 |
| OpenMPI | 그 ORCA 빌드가 요구하는 것 | UBAI에서는 4.1.7a1 |
| xtb | 6.7.1 | |
| autodE | **1.4.5** (git **tag** `v1.4.5` = commit `e7e71b33d8659fe921c16f877f9c1adddc4f9cff`) | 같은 이름의 **branch** `v1.4.5`(= `02df3463`)가 따로 있다. `git clone --branch v1.4.5`는 모호하므로 `git checkout refs/tags/v1.4.5`로 받는다 |
| Python | 3.10 | |
| RDKit | ≥ 2022.09 | `rdDetermineBonds` 필요 |
| networkx ≥ 3, numpy, pandas, PyYAML, scipy, Cython | | |

- 없는 것이 있으면 **설치 전에 사용자에게 보고한다.** ORCA는 사용자가 받아서 올려야 한다.
- autodE는 기존 환경을 건드리지 않도록 별도 venv에 넣는다. 절차는 `D1_build/d1_autode_pilot/install_env.sh`를 본뜨되, 그 스크립트의 경로(`/home1/yeseo1ee/...`, `reactot`)는 UBAI 것이므로 이 서버 값으로 바꾼 사본 `d1_run/install_env_host.sh`를 만든다. 원본은 고치지 않는다.
- 설치 검증: `autode.__version__ == "1.4.5"`, 컴파일 확장 `cconf_gen`, `ade_dihedrals`, `ade_rb_opt` import, `ade.methods.ORCA().is_available`, `ade.methods.XTB().is_available`가 모두 참.

### 4.3 `config_run.yaml`

- `host` 블록의 경로를 이 서버 값으로 채운다. `run` 블록의 `n_workers`를 §4.1 한도에 맞춘다.
- `ts_stage`, `sp_stage`, `gates`, `report`는 검증된 설정(`validation/config_val.yaml`, commit 85214ce)과 같다. 고치지 않는다. 채운 뒤 두 파일의 이 네 블록이 같은지 스크립트로 확인해 `ENV_REPORT.md`에 적는다.
- `pilot_env.sh`의 MPI 환경 변수(`OMPI_MCA_*`, `UCX_TLS`)는 UBAI에서 ORCA 6.1.1 병렬이 안정적으로 돌던 값이다. 그대로 써 보고, 이 서버에서 ORCA 병렬이 시작되지 않으면 사본 `d1_run/run_env.sh`에서만 고치고 무엇을 바꿨는지 보고한다.
- autodE가 부른 외부 프로그램의 stderr를 남기기 위해, 각 python 단계 직전에 `AUTODE_LOG_LEVEL=WARNING`, `AUTODE_LOG_FILE=<job>/<stage>/autode.log`를 export한다.

### 4.4 Si 추가 (필수 코드 수정, 이것 하나뿐)

저장소의 원소 표에 **Si가 없다.** D0에는 Si가 없었기 때문이다. D1에는 SiMe3가 든 TS가 576행 있고, 그대로 두면 이 행들이 모두 `KeyError: 'Si'`로 죽는다.

- 고칠 곳: 공유결합 반지름 표 `COV`와 원자 번호 표 `Z`. 최소한 아래 세 파일이다. `grep -rn '"Br": 1.20' .`와 `grep -rn '"Br": 35' .`로 빠진 곳이 없는지 찾는다.
  - `analysis/espley_xtb_repro/fragmenter.py`
  - `analysis/b3lyp_full/build_strategy/graph/fragmenter.py`
  - `label_true/scripts/_common.py`
- 넣을 값: `"Si": 1.11` (Å, Cordero 2008; 원표와 대조한 뒤 적용), `"Si": 14`.
- 기존 원소의 값은 건드리지 않는다. 추가만 하므로 D0 결과는 바뀌지 않는다.
- 테스트: (i) 고치기 전후로 `fragmenter.partition`이 D0 대조 구조(`D1_build/validation/results/geometries/V5_0020/`)에서 같은 결과를 내는지, (ii) Si가 든 분자 xyz에서 `bond_matrix`가 Si–C 결합 4개를 잡는지.
- 별도 commit으로 남긴다: `fragmenter: add Si (D1 SiMe3 rows)`.

### 4.5 D0 대조 자료

파일럿의 D0 대조 2행(`C0020`, `C0105`)은 Coley의 TS와 기준 구조를 그대로 가져와 라벨만 다시 계산한다. 이 서버의 ORCA가 `labels_all.json`과 같은 값을 내는지 보는 검사다.

- 필요한 것: Coley 프로필 폴더 `full_dataset_profiles/20/`과 `full_dataset_profiles/105/` (`TS_*.xyz`, `r*.xyz`, `r*_alt.xyz`, `p*.xyz`, `energies.csv`).
- 출처: Coley 데이터셋의 공개 자료(figshare 21707888; 링크는 `coleygroup/dipolar_cycloaddition_dataset` 저장소 README에 있다).
- `config_run.yaml`의 `d0_profiles`에 그 상위 폴더를 적는다.
- 받을 수 없으면 STOP하고 사용자에게 두 폴더를 요청한다(작은 파일들이다).

### 4.6 실행 스크립트 준비 (`D1_build/d1_run/`)

검증에서 쓴 작업 풀을 사본으로 가져와 최소한만 고친다. 원본(`validation/worker.sh`, `validation/run_task.sh`)은 고치지 않는다.

**`run_task.sh` (사본)**
- 환경 변수: `RUN_DIR`(= `D1_build/d1_run`), `D1P_CONFIG=$RUN_DIR/config_run.yaml`, `D1P_MANIFEST`와 작업 목록 파일은 인자로 받는다(파일럿과 본실험이 같은 스크립트를 쓴다).
- `chain` 유형만 남긴다. 단계 목록에 `stereo`를 추가한다: `stereo) cmd=(python "$RUN_DIR/stereo_check.py" --job "$JOB")`. `run_stage`는 `d1_autode_pilot` 폴더에서 명령을 실행하므로 경로는 절대 경로로 준다.
- §9.3의 인프라 1회 재실행 규칙을 넣는다.
- V6c 전용 분기와 v1a·v2a·v7·v8·v9 유형은 뺀다.
- 종료 코드 규칙은 원본 그대로: 마지막 단계가 끝났거나 과학적 실패가 기록됐으면 0, 그 밖은 1.

**`worker.sh` (사본)**
- `VAL_DIR` → `RUN_DIR`, 작업 목록과 매니페스트 경로를 변수로.
- claim, heartbeat, takeover 함수는 **글자 그대로** 둔다(UBAI에서 검증된 코드).
- `maybe_interim`은 빼고, §9.4의 중간 점검으로 바꾼다.
- `#SBATCH` 줄은 이 서버 한도에 맞춘다. 작업당 8코어, 메모리 32 GB를 기본으로 한다.

**`aggregate_run.py` (새 파일, QM 없음)** — §10의 산출물을 만든다.

**새로 만들거나 고치는 것은 이것이 전부다.**

| 파일 | 종류 |
|---|---|
| `d1_run/install_env_host.sh`, `d1_run/s0_host.sh`, `d1_run/run_task.sh`, `d1_run/worker.sh` | 기존 스크립트의 사본을 이 서버에 맞게 고친 것 |
| `d1_run/run_env.sh` | `pilot_env.sh`를 그대로 쓸 수 없을 때만 |
| `d1_run/aggregate_run.py` | 새 파일 |
| 원소 표 3곳의 Si 추가 (§4.4) | 저장소 코드 수정 |

그 밖의 저장소 코드는 고치지 않는다.

### 4.7 테스트 (모두 계산 노드에서)

1. `python d1_run/tests/test_stereo_check.py --manifest d1_run/d1_manifest.csv --repo <repo_root> --n 400` → `failures 0`. (작성 시 형제가 있는 2,410개 반응 전부로 돌려 자기 일치 5,780, 거울상 일치 5,780, 형제 구별 9,620, 실패 0을 확인했다. 합성 기하로 한 검사이고 실제 TS로는 파일럿에서 처음 확인한다.)
2. `python d1_autode_pilot/tests/xtb_scan_format.py` (xtb 6.7.1 출력 형식).
3. `D1_build/validation/tests/test_units.py` 중 D0 원자료 없이 돌 수 있는 것. 돌릴 수 없는 테스트는 이유와 함께 목록으로 보고한다.
4. §4.4의 Si 테스트.

---

## 5. Phase S0 — 사전 점검

`s0_preflight.sh`를 사본 `d1_run/s0_host.sh`로 가져와 아래만 남긴다.

| 단계 | 내용 |
|---|---|
| versions | 패키지·바이너리 버전 (원본 그대로) |
| xtb scan output format | 원본 그대로 |
| smoke chain | `manifest_s0.csv`의 HCNO + C2H4를 ts → stereo → ref → inputs → sp → label까지 |
| smoke checks | `s0_check_smoke.py` |

- 원본의 두 단계("config tags on all D0 TS geometries", "input parity with D0 files")는 D0 원자료 전체와 UBAI의 D0 입력 파일이 있어야 한다. UBAI에서 이미 통과했다(`d1_autode_pilot/results/S0_REPORT.md`). 이 서버에 자료가 없으면 생략하고 `ENV_REPORT.md`에 생략 사유를 적는다. 이 서버에서의 동일성은 파일럿의 D0 대조(§8 P2)로 확인한다.
- smoke에서 autodE가 실제로 쓴 OptTS 입력(`ts/S0/transition_states/*_optts_orca.inp`)이 아래 줄들로 시작하는지 확인한다(공백 차이는 무시). 다르면 STOP.

```
! OptTS Freq B3LYP RIJCOSX D3BJ def2-SVP def2/J  CPCM(Water)
%geom
Calc_Hess true
Recalc_Hess 30
Trust -0.1
MaxIter 100
end
%cpcm
smd true
SMDsolvent "water"
end
```

**S0가 FAIL이면 파일럿을 시작하지 않는다.**

---

## 6. 단계별 상세

각 단계는 `<scratch>/jobs/<job_id>/`에 쓰고, 마지막에 `.done_<stage>` 또는 사유가 적힌 `.fail_<stage>`를 남긴다.

### 6.1 `ts` — TS 탐색 (`run_ts.py`, Coley 절차 그대로)

Coley 논문(Stuyver 2023)의 절차를 autodE(Young 2021)로 그대로 따른다. 엔진만 Gaussian 16 대신 ORCA 6.1.1이다.

| 설정 | 값 |
|---|---|
| 호출 | `ade.Reaction(rxn_smiles, solvent_name="water", temp=298.15)` → `calculate_reaction_profile(free_energy=True)` |
| 구조 최적화·TS·진동수 | B3LYP-D3(BJ)/def2-SVP, RIJCOSX def2/J(autodE 기본), SMD(water) |
| 단일점 | 같은 수준에서 def2-TZVP |
| conformer | `hmethod_conformers = False` (xTB로 고르고 DFT로는 다시 고르지 않음) |
| OptTS | `Calc_Hess true`, `Recalc_Hess 30`, `Trust -0.1`, `MaxIter 100` (Coley의 G16 옵션에 대응) |
| 저수준 | GFN2-xTB (xtb 6.7.1) |

설정은 `pilot_common.configure_autode(cfg)`가 한다. 직접 autodE 설정을 쓰지 않는다.

autodE가 하는 일(바꾸지 않는다):
1. 반응물과 생성물의 conformer를 만들고 xTB로 가장 낮은 것을 고른 뒤 DFT로 최적화한다.
2. 첨가 반응이므로 **생성물 쪽에서 출발해** 결합을 늘려 가며 TS 후보를 만들고 OptTS로 최적화한다.
3. TS를 검증한다: 가장 큰 허수 진동수가 −40 cm⁻¹보다 음수이고, 그 모드를 따라 움직였을 때 형성 결합이 줄어드는지 본다. 이 변위 검사가 실패할 때만 QRC(모드 방향으로 조금 밀어 최적화해 반응물·생성물로 가는지 확인)를 한다.
4. TS conformer를 살펴 더 낮은 것이 있으면 바꾼다.
5. 진동수(열역학 보정)와 def2-TZVP 단일점을 계산한다.

그 뒤 `run_ts.analyse`가 TS 게이트(§7.1)를 적용한다.

산출: `ts.xyz`, `r_dipole_autode.xyz`, `r_dipolarophile_autode.xyz`, `product.xyz`, `energies.csv`, `ts_result.json`, autodE 작업 트리 `ts/<job_id>/`(checkpoint 포함. 벽시계에 걸려 다시 제출하면 여기서 이어 간다).

### 6.2 `stereo` — 입체 확인 (`d1_run/stereo_check.py`, 새 단계)

- 매니페스트 행은 생성물 SMILES의 상대 배치로 TS 이성질체 하나를 지정한다. 이 단계는 autodE가 돌려준 TS가 실제로 그 배치인지 확인한다. 단일점 계산을 쓰기 전에 걸러 낸다.
- 방법: TS 좌표에 생성물 결합 그래프(조각 내부 결합 + 형성 결합 2개)를 얹고, RDKit이 3D에서 입체 중심을 읽는다. 요청한 이성질체나 그 거울상과 같으면 통과다.
- 입체 중심이 없는 생성물은 그대로 통과한다. D0 대조 행은 건너뛴다.
- 불일치는 과학적 실패다(`.fail_stereo`, 사유 `stereo_mismatch`). 다시 돌리지 않고 그 행에는 라벨을 만들지 않는다.

### 6.3 `ref` — 기준 구조 (`make_reference.py`)

`d1`은 "dipole의 기준 구조 → TS 안의 모양"의 에너지 차이이므로, 기준 구조를 어떻게 고르느냐가 `d1`을 정한다. Coley의 규칙을 그대로 옮긴 코드다(검증에서 Coley의 결정과 24/24 일치).

요지:
1. TS에서 잘라낸 dipole과 autodE의 반응물 dipole을 xTB로 최적화한다.
2. dipole 뼈대의 두 결합에 대한 이면각을 xTB로 스캔해, 돌 수 없는 이면각(장벽이 큼)을 찾는다.
3. 돌 수 없는 이면각을 TS의 배치로 고정한 채 conformer 1,000개를 만들어 가장 낮은 것을 고른다.
4. 그 구조를 DFT로 최적화하고, 규칙(고정이 있었으면 RMSD > 0.05 Å, 없었으면 ΔG < −0.239 kcal/mol)에 따라 반응물 대신 쓴다(`alt_used = 1`).

dipolarophile의 기준 구조는 autodE의 반응물 그대로다. 반응하는 C=C의 배치가 TS와 다르면 실패다.

산출: `ref_dipole.xyz`, `ref_dipolarophile.xyz`, `ref_result.json`.

### 6.4 `inputs` — 조각 나누기와 입력 5개 (`build_sp_inputs.py`)

- **조각 나누기:** `fragmenter.partition(ts, ref_dipole, ref_dipolarophile)`. 두 기준 구조의 결합 그래프를 TS의 결합 그래프에 맞춰 넣어 TS 원자를 두 조각으로 나눈다. frag1 = dipole, frag2 = dipolarophile.
- **입력 문구:** D0를 만든 빌더(`build_inputs_graph`, `smd_relabel_build_inputs.rewrite`)를 그대로 부른다. 그래서 D0와 글자 단위로 같은 형식이 나온다.
- **검사 (`check_method_lines`):** `eda.inp`에 `SMD(water)`가 정확히 3번 있고 `%cpcm` 블록이 없는지, 단독 입력 4개에 `smd true`와 `smdsolvent "water"`가 있는지, `%maxcore 3500`인지 본다. 하나라도 어긋나면 `.fail_inputs`다.

`eda.inp`의 모양(좌표 줄의 `(1)`, `(2)`가 조각 번호):

```
! B3LYP D3BJ def2-TZVP SMD(water) NoSym EDA TightSCF
%maxcore 3500

%pal nprocs 1 end

%eda
  FRAG1 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG2 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG1_C 0
  FRAG1_M 1
  FRAG2_C 0
  FRAG2_M 1
end

* xyz 0 1
  C(1)       -1.35424000    1.88478000   -1.35849000
  ...
  C(2)        1.04103000   -0.31695000   -0.26587000
  ...
*
```

단독 입력 4개(`frag1_dist`, `frag1_rel`, `frag2_dist`, `frag2_rel`)의 모양:

```
! B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF
%maxcore 3500

%cpcm
  smd true
  smdsolvent "water"
end

* xyz 0 1
  C          -1.35424000    1.88478000   -1.35849000
  ...
*
```

- `frag*_dist`의 좌표는 TS에서 그 조각의 원자만 뽑은 것이다(좌표 변경 없음).
- `frag*_rel`의 좌표는 §6.3의 기준 구조다.

### 6.5 `sp` — 단일점 5개 (`run_sp`)

- 5개를 한 작업 안에서 동시에 돌린다. 각각은 직렬이다(`eda.inp`는 `%pal nprocs 1`, 나머지는 `%pal` 없음). 에너지는 코어 수와 무관함을 검증했다.
- 출력 7개(`eda`, `eda_frag1`, `eda_frag2`, `frag1_dist`, `frag2_dist`, `frag1_rel`, `frag2_rel`)가 모두 `ORCA TERMINATED NORMALLY`여야 한다.
- 출력과 `.gbw`는 지우지 않는다.

### 6.6 `label` — 조립과 게이트 (`assemble.py`)

- `stage3_parse.parse_one_rxn`이 §1.3의 식으로 라벨을 만든다.
- 게이트(§7.2)를 적용한다. 하나라도 거짓이면 `.fail_label`이고, 통과하면 `label.json`과 `.done_label`을 쓴다.

---

## 7. 게이트

### 7.1 TS 게이트 (`run_ts.analyse`, 탈락 = `.fail_ts`)

| 검사 | 기준 |
|---|---|
| 허수 진동수 | 가장 큰 것이 ≤ −40 cm⁻¹, 나머지 허수 모드는 모두 > −50 cm⁻¹ (autodE와 같은 규칙) |
| 조각 나누기 | `partition.status == "ok"` |
| 외부 결합 없음 | 형성 결합 2개 말고는 두 조각 사이에 결합 거리의 접촉이 없음 |
| 생성물 모양이 아님 | 긴 쪽 형성 결합 ≥ 1.6 Å |
| 결합이 형성 중임 | 짧은 쪽 형성 결합 < 3.3 Å |
| 허수 모드가 형성 결합 위에 있음 | 형성 결합의 몫 ≥ 0.5 |

표시만 하는 것(flag): 비동시 TS(형성 결합 > 3.0 Å), 짧은 형성 결합(< 1.6 Å), regio 모호, 작은 추가 허수 모드.

이 게이트는 D0 5,260건 전부에 적용해 탈락 0건을 확인한 것이다. D0보다 엄격하지 않다.

### 7.2 라벨 게이트 3개 (탈락 = `.fail_label`, 데이터셋에서 제외)

| 게이트 | 코드 이름 | 식 | 기준 (kcal/mol) | 뜻 |
|---|---|---|---|---|
| **G1** | `g1_identity` | \|d1 + d2 + eint_spe − barrier\| | ≤ 1e-6 | 변형과 상호작용이 장벽을 정확히 복원하는가 (파일을 잘못 읽으면 깨진다) |
| **G2** | `g2_sum6_minus_bond` | \|Σ6채널 − Bond Energy\| | ≤ 0.11 | 6채널이 ORCA의 결합 에너지를 빠짐없이 나누는가 |
| **G3** | `g3_channel_closure` | \|d1 + d2 + Σ6채널 + bsse_shift − barrier\| | ≤ 0.11 | 8채널과 이음매 항으로 장부가 닫히는가 |

0.11은 D0에서 ORCA 표의 인쇄 규칙 때문에 생긴 최대 잔차(0.108)에서 정한 값이다.

함께 적용되는 보조 검사(코드가 같이 돌린다. 하나라도 거짓이면 탈락):

| 검사 | 기준 |
|---|---|
| `g_bond_reference` | \|E(AB) − E(eda_frag1) − E(eda_frag2) − Bond Energy\| ≤ 0.02 |
| `g_audit_no_problems` | D0 감사와 같음: 조각의 핵 반발 에너지가 `eda_frag`와 `frag_dist`에서 일치(같은 기하), `eda.inp`의 SMD 3회, 전하·다중도 일치 |
| `g_uniform_orca611_smd_water` | 출력 7개 모두 ORCA 6.1.1, SMD 모듈, 물, ε = 78.3550, CDS 줄 있음, 정상 종료 |

표시만 하는 것: `d1` 또는 `d2` < −0.5, Pauli ≤ 0, OI ≥ 0, 비동시 TS.

### 7.3 입체 게이트 (§6.2)

요청한 이성질체(또는 거울상)와 일치해야 한다.

### 7.4 데이터셋에 들어가는 조건

`ts`, `stereo`, `ref`, `inputs`, `sp`, `label` 여섯 단계가 모두 `.done`이고 게이트가 모두 참인 행.

---

## 8. Phase P — 파일럿

### 8.1 구성 (`pilot_manifest.csv`)

| job | 종류 | 무엇을 보나 |
|---|---|---|
| T00019 | D1 | Me3Si–CNO + 에틸렌. **Si 경로** |
| T00879 | D1 | HN3 + methyl propiolate. 알카인, regio 2개 중 하나 |
| T01914, T01916 | D1 | C-phenyl nitrone + 노보넨의 **exo와 endo** (같은 반응의 형제) |
| T01165, T01206 | D1 | NC–azomethine ylide + **(E)-와 (Z)-2-butene** |
| T02894, T02935 | D1 | Me–carbonyl ylide + **cis-와 trans-**3,8-dimethylcyclooctyne |
| T00836 | D1 | phenyl azide + 2,3-dimethylnorbornene (exo) |
| T10385 | D1 | nitrone + o-methoxystyrene. **ortho 부착**, R2 계열 |
| C0020, C0105 | D0_replay | Coley 반응 20(`alt_used` 1), 105(`alt_used` 0). 이 서버의 EDA 조건 확인 |

의도적으로 고른 10행이다. 새 서버와 입체 지정 경로를 점검하는 것이 목적이고, 성공률 추정용 무작위 표본이 아니다.

### 8.2 실행

본실험과 **같은 스크립트**(`worker.sh`, `run_task.sh`)로 `pilot_tasks.csv`를 돌린다. scratch도 본실험과 같은 곳을 쓴다. 그러면 파일럿에서 끝난 D1 10행은 본실험에서 다시 계산하지 않는다.

### 8.3 판정 (결과를 보기 전에 이 문서를 commit)

| id | 기준 | 불합격이면 |
|---|---|---|
| P1 | S0 PASS | STOP |
| P2 | D0 대조 2/2: 9개 타깃(barrier, d1, d2, elst, pauli, oi, disp, cpcm, cds) 모두 \|라벨 − `labels_all`\| ≤ 0.1 kcal/mol | **STOP** (이 서버의 EDA 조건이 D0와 다름) |
| P3 | D1 10행을 ok / `no_ts` / `gate` / `stereo_mismatch` / `engine_abnormal` / `infra_fail` / `pipeline`으로 분류. `pipeline` 0건, 1회 재실행 뒤 `infra_fail` 0건 | **STOP** |
| P4 | ok ≥ 7/10 | STOP하고 실패 유형을 보고 |
| P5 | 만들어진 라벨 전부가 §7.2 게이트 통과 | **STOP** |
| P6 | 입체: `stereo_mismatch` ≤ 1건. 형제 쌍(T01914/T01916)이 둘 다 ok면 두 TS가 서로 다름(§10.3의 "같은 TS" 기준에 해당하지 않음) | **STOP** (생성물 입체 지정으로 TS를 고르는 경로가 작동하지 않음) |
| P7 | 비용: 행당 코어시간과 scratch 용량 → 11,596행 외삽이 배정 자원·용량 안에 들어옴 | STOP하고 얼마까지 갈 수 있는지 보고 |

`no_ts`(autodE가 TS를 못 찾음)는 허용 실패다. Coley도 12.3%가 실패했다. 단, 그 행의 ORCA 출력 중 autodE의 정상 종료 규칙을 통과하지 못한 것이 있으면 `engine_abnormal`로 분류한다(`validation_report._orca_ok`).

P1–P7이 모두 통과하면 `PILOT_REPORT.md`를 commit하고 **바로 본실험으로 간다.**

---

## 9. Phase M — 본실험

### 9.1 작업 목록

`tasks.csv`. 우선순위는 부착 단계다(1 직결 → 2 para → 3 meta → 4 ortho). 작업 풀이 우선순위 순으로 가져간다. 중간에 멈춰도 앞 단계까지는 완결된 설계가 남는다.

### 9.2 작업 풀

- worker `n_workers`개를 띄운다. 각 worker는 `tasks.csv`를 훑으며 작업 하나를 claim하고(`mkdir`의 원자성), `run_task.sh`로 사슬을 돌리고, 다음 작업으로 간다.
- 벽시계가 `worker_safety_h` 미만으로 남으면 새 작업을 잡지 않고 끝난다.
- **이어 가기:** worker가 끝날 때 남은 작업이 있고 `$Q/STOP`이 없으면 다음 worker가 떠야 한다. §4.1에서 확인한 방식 중 하나로 한다.
  - 계산 노드에서 제출이 되면: worker가 끝나면서 자기 자신을 다시 제출한다.
  - 안 되면: `--dependency=afterany`로 다음 세대를 미리 걸어 둔다(제출 한도 안에서).
  - 어느 쪽도 안 되면 STOP하고 사용자에게 묻는다. 로그인 노드에 감시 프로세스를 두지 않는다.
- `$Q/STOP` 파일이 생기면 모든 worker가 새 작업을 잡지 않는다.

### 9.3 인프라 실패 1회 재실행 (미리 정한 규칙)

- **ts, ref 단계:** `.fail_<stage>`가 `autodE exception`으로 시작하고, 그 단계 폴더의 `*_orca.out` 중 autodE의 정상 종료 규칙(`_orca_ok`)을 통과하지 못한 파일이 있으며, 그 파일이나 `autode.log`에 `error termination` 문자열이 있을 때만 해당한다. `.fail_<stage>`를 `.retry1_<stage>`로 이름을 바꾸고 그 단계를 1회 다시 실행한다. autodE checkpoint에서 이어 가므로 새로 뽑는 것이 아니다.
- **sp 단계:** 비정상 종료한 출력만 1회 다시 실행한다(`run_sp`는 이미 멱등).
- 두 번째 실패는 `infra_fail`로 기록하고 끝낸다.
- 재실행은 모두 `RETRIES.md`에 적는다(작업, 오류 문자열, 노드, 조치).

### 9.4 중간 점검

끝난 작업(done 또는 failed)이 **300건**이 되었을 때, 그 뒤로는 **2,000건마다** `aggregate_run.py --interim`을 돌려 `INTERIM_k.md`를 쓴다. 아래에 해당하면 `$Q/STOP`을 만들고 보고한다.

| 조건 | 기준 |
|---|---|
| 같은 사유의 `pipeline` 실패 | ≥ 3건 |
| 만들어진 라벨 중 게이트 탈락 | > 2% |
| ok 비율 (그 구간) | < 70% |
| 1회 재실행 뒤 `infra_fail` | > 5% |
| 입체 행 중 `stereo_mismatch` | > 15% |

이 기준은 실행 전에 정한 기본값이다. 결과를 본 뒤 바꾸지 않는다. 바꾸려면 사용자에게 묻는다.

### 9.5 조회

한 번짜리 명령만 쓴다.

```bash
squeue -u $USER
ls $SCRATCH/queue/done | wc -l ; ls $SCRATCH/queue/failed | wc -l
ls $SCRATCH/jobs/*/.fail_* 2>/dev/null | sed 's/.*\.fail_//' | sort | uniq -c
```

---

## 10. Phase F — 산출물 (`D1_build/d1_run/results/`)

### 10.1 파일

| 파일 | 내용 |
|---|---|
| `labels_d1.json` | **게이트를 통과한 데이터셋.** 행마다 `labels_all.json`과 같은 필드 + 매니페스트의 설계 열(`job_id`, `ts_id`, `cell_id`, `dipole`, `skeleton`, `R1`, `R2`, `series`, `attach`, `stage`, `regio`, `face`, `stereo_index`) + `gates`, `flags`, `alt_used`, `ts_imag_cm`, `formed_d1`, `formed_d2` |
| `d1_status.csv` | 11,596행 전부: 마지막으로 끝난 단계, 실패 단계와 사유, 분류, 재실행 여부, 코어시간 |
| `geometries/<job_id>/` | `ts.xyz`, `ref_dipole.xyz`, `ref_dipolarophile.xyz`, `product.xyz` (ok 행) |
| `RUN_REPORT.md` | §13 형식 |
| `RETRIES.md` | 재실행 기록 |
| `PILOT_REPORT.md`, `ENV_REPORT.md`, `INTERIM_k.md` | |

scratch의 것은 commit하지 않는다. `sp/`의 출력과 `.gbw`, autodE의 `energies.csv`는 지우지 않고 scratch에 둔다. 용량 때문에 지워야 하면 먼저 사용자에게 묻는다.

### 10.2 분류

| 분류 | 뜻 |
|---|---|
| `ok` | 여섯 단계 모두 끝나고 게이트 통과 |
| `no_ts` | autodE가 TS를 찾지 못함 (허용 실패) |
| `gate_ts` | TS 게이트 탈락 |
| `stereo_mismatch` | 입체 불일치 |
| `ref_fail` | 기준 구조 단계 실패(고리 수 변화, dipolarophile 배치 불일치 등) |
| `gate_label` | 라벨 게이트 탈락 |
| `engine_abnormal` | ORCA가 비정상 종료했는데 TS 없음으로 끝난 것 |
| `infra_fail` | 1회 재실행 뒤에도 인프라 실패 |
| `pipeline` | 위 어디에도 속하지 않는 오류(코드 결함 의심) |

### 10.3 형제 TS 중복 검사

같은 `cell_id`와 `regio`를 가진 ok 행들의 TS를 서로 비교한다(`validation/analysis/rmsd.py`의 `mapped_heavy_rmsd`).

- "같은 TS" = 매핑 RMSD ≤ 0.10 Å이고 형성 결합 두 길이의 차이가 모두 ≤ 0.02 Å.
- 입체 게이트를 통과한 형제끼리는 같은 TS일 수 없다. 나오면 `flag_duplicate_sibling`으로 표시하고 보고한다. 지우지 않는다.

---

## 11. 비용 예상 (추정)

- UBAI 검증에서 D1 행당 평균 10.74 코어시간(95% CI 6.07–15.41, n = 28)이었다.
- 11,596행이면 약 **124,500 코어시간**(CI로는 7만–18만)이다.
- 동시 10작업 × 8코어로 약 65일이다.
- 이 서버의 실제 값은 파일럿에서 잰다(P7).

---

## 12. STOP 조건 모음

| 시점 | 조건 |
|---|---|
| E | SLURM이 아님 · ORCA 6.1.1, xtb 6.7.1, autodE 1.4.5를 갖출 수 없음 · 번들 sha256 불일치 · D0 대조 자료를 구할 수 없음 · 배정 자원 부족 |
| S0 | 어느 단계든 FAIL · OptTS 입력 머리부 불일치 |
| P | P1–P7 중 하나라도 불합격 |
| M | §9.4의 중간 점검 조건 · 이어 가기 방식을 정할 수 없음 · 용량 부족 |
| 언제든 | 방법·게이트·기준 구조 규칙을 바꾸고 싶어짐 · autodE를 고치고 싶어짐 |

STOP하면: 무엇이 어긋났는지, 해당 파일의 해당 줄, 가능한 선택지를 적어 사용자에게 보고하고 기다린다.

---

## 13. 보고 형식 (`RUN_REPORT.md`와 사용자 답변, 이 순서로)

1. 실행 요약: commit, 기간, 작업 수, 사용 코어시간.
2. 분류표(§10.2): 전체, dipole별, 골격별, 부착 단계별.
3. 데이터셋 크기: ok 행 수, 완결된 반응(형제가 모두 ok) 수.
4. 게이트: G1–G3 잔차의 분포(중앙값, 최대), 탈락 건과 사유.
5. D0 대조: 파일럿 P2의 9개 타깃 Δ.
6. 입체: `stereo_mismatch` 건수와 유형, 형제 중복 flag.
7. 기준 구조: `alt_used` 비율, 음의 변형(d < −0.5) 건.
8. 재실행 기록 요약.
9. 한계와 미해결 사항.

---

## 14. 참고 문헌

- Stuyver, Jorner & Coley, *Sci. Data* **10**, 66 (2023). doi:10.1038/s41597-023-01977-8 — D0 절차, 실패율 12.3%, 입체 호환 기준 구조.
- Young, Silcock, Sterling & Duarte, *Angew. Chem. Int. Ed.* **60**, 4266 (2021). doi:10.1002/anie.202011941 — autodE.
- Bickelhaupt & Houk, *Angew. Chem. Int. Ed.* **56**, 10070 (2017). doi:10.1002/anie.201701486 — 변형/상호작용 모형.
- Marenich, Cramer & Truhlar, *J. Phys. Chem. B* **113**, 6378 (2009). doi:10.1021/jp810292n — SMD.
- Huisgen, *Angew. Chem. Int. Ed. Engl.* **2**, 565 (1963). doi:10.1002/anie.196305651 — 협동 [3+2]는 dipolarophile에 대해 suprafacial.
- Cordero et al., *Dalton Trans.* 2832 (2008). doi:10.1039/B801115J — 공유결합 반지름.

---

## 부록 A. `d1_manifest.csv`의 열

| 열 | 뜻 |
|---|---|
| `job_id` | `T00001`–`T11596`. 폴더 이름과 autodE 반응 이름으로 쓴다 |
| `kind` | `D1` |
| `ts_id` | 사람이 읽는 이름: `<dipole><번호>-<골격>_<R1>_<R2>_r<regio>[_exo\|_endo]_s<입체 번호>` |
| `cell_id` | 반응물 조합 |
| `core` | `<dipole 번호><골격 코드>` |
| `panel`, `series` | `R1`(R1을 바꾼 계열) 또는 `R2` |
| `regio` | `r1/2`처럼 "몇 번째 / 전체 방향 수" |
| `R1`, `R2` | 치환기 표지. 부착은 접두사 `p-`, `m-`, `o-`. 고정 골격의 R2는 `-` |
| `charge`, `mult` | 0, 1 |
| `product_smiles` | **입체가 지정된** 생성물 |
| `mapped_smiles` | 원자 번호가 붙은 반응 SMILES. 조각 나누기와 형성 결합 판정에 쓴다 |
| `dipole_smiles`, `dipolarophile_smiles` | 반응물. (E)/(Z)-2-butene과 cis/trans-3,8-dimethylcyclooctyne만 입체가 지정돼 있다 |
| `n_unspec_dipole_db` | dipole에서 입체가 지정되지 않은 이중 결합 수(C=N, C=O⁺). 이 배치는 TS에서 정해지고 기준 구조 규칙(§6.3)이 맞춘다 |
| `rxn_smiles` | autodE 입력(번호 없음) |
| `meta_rxn_id` | 정수 식별자(1,000,001부터). `input_meta.json`의 `rxn_id`로 들어간다 |
| `dipole_no`, `dipole`, `skeleton`, `skeleton_slide`, `skeleton_name` | 설계 정보. 골격 코드: A, Ap(A'), AppE·AppZ(A''), B, Bp(B'), C, Cp(C'), D, Dp(D'), DppC·DppT(D'') |
| `varied_group`, `attach`, `stage` | 바꾼 치환기, 부착(direct/p/m/o), 부착 단계(1–4) |
| `face` | 노보넨 골격의 `exo`/`endo`. 그 밖은 빈칸 |
| `stereo_index`, `n_siblings` | 그 반응 안에서의 입체 번호, 형제 수 |
| `n_heavy` | 무거운 원자 수 |

## 부록 B. 입체 열거 규칙 (매니페스트를 만든 방법)

- 생성물에서 새 고리와 그에 붙은 고리계의 탄소 입체 중심을 센다. 질소는 세지 않는다(빠른 반전).
- 독립적으로 뒤집는 요소: dipole 쪽 고리 탄소 각각 · 노보넨 고리 접합 쌍(함께 뒤집으면 exo ↔ endo) · 2-butene의 C4/C5 쌍(상대 배치는 알켄의 E/Z가 정한다) · 그 밖의 고리계 탄소 각각.
- 뒤집지 않는 것: 노보넨 다리목, 입체가 지정된 반응물에서 물려받은 중심(3,8-dimethylcyclooctyne).
- 거울상은 하나로 합친다. meso 반응물에서 두 방향이 거울상 생성물을 주면 하나로 센다.
- 열거하지 않는 것: 질소 반전체, dipole의 E/Z.
- 검산: 이렇게 만든 행 수가 규칙 `2^(e−1)`(e = 독립 입체 요소 수)로 센 값과 6,055개 조합 전부에서 일치했다(합계 11,596).
