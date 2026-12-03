# D1X — 내부 공간(양쪽 동시 치환) 무작위 300반응을 D1과 같은 방법으로 라벨링 — Claude Code 실행 지시서

**저장소:** `origin/abl3` HEAD(`796a920` 또는 그 뒤)에서 새 브랜치 **`d1x`**를 만든다. worktree는 `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`(이하 `$WT`)다.
**이 파일:** `docs/specs/D1X.md`로 commit한다.
**새 코드와 결과:** `analysis/d1x/`, `analysis/d1x/results/`
**실행 트리:** `$XRUN=/gpfs/tmp_cpu2/yeseo1ee/d1x/run`(D1 실행 트리의 사본, 2-2절)
**scratch:** `$XS=/gpfs/tmp_cpu2/yeseo1ee/d1x/scratch`

**읽기만 하는 것 (수정·삭제 금지):**
- D1 실행 트리 `/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run`(원격 없는 별도 git, 이하 `$D1RUN`)과 그 scratch `/gpfs/tmp_cpu2/yeseo1ee/d1/d1_scratch`
- D1 데이터셋: 브랜치 `d1-dataset`의 `D1_build/dataset/`
- D1LADDER: 브랜치 `d1-ladder`의 `analysis/d1_ladder/`, scratch `/gpfs/tmp_cpu2/yeseo1ee/d1_ladder`
- `gnn3/` 패키지, `analysis/espb/results/P_reactions.csv`

**범위:** 라벨링, 평가용·학습용 분할, 검산까지만 한다. B0·B0+ 학습, 배포 평가, g2 입력 생성은 하지 않는다(다음 지시서).

**순서:** 1 시작 조건 → 2 브랜치·실행 트리 → N(내부 목록) → G(사전 등록 commit) → K(재현 점검) → S(표본) → M(계산) → T(보충) → R(기준 구조 통일) → C(정리·분할) → W(보고·commit·push) → **멈춤**
- 11절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 모든 계산은 `sbatch`로 계산 노드에서 한다. 로그인 노드에서는 제출, 조회, git 같은 한 번짜리 명령만 쓴다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다.
- 한도는 저장소 `CLAUDE.md`를 따른다(벽시계 48시간, MaxJobs 10, MaxSubmit 20).
- **D1과 다른 방법으로 계산하지 않는다.** 이론 수준, 키워드, autodE 절차, 게이트, 기준 구조 규칙은 D1 그대로다. 바뀌는 것은 반응 목록 하나뿐이다.

---

## 0. 무엇을, 왜

### 0-1. 비유와 목적

- D1은 **축**만 있는 지도다. 쌍극자 쪽(R1)만 바꾼 반응과 쌍극자친화체 쪽(R2)만 바꾼 반응이 있고, 다른 쪽은 항상 H다.
- 배포할 반응은 **내부**다. 양쪽을 동시에 바꾼 반응(R1 = X, R2 = Y)이고, 모델이 한 번도 본 적 없는 종류다.
- 내부에서 무작위로 약 300개를 D1과 똑같이 라벨링해 둔다. 반은 배포 성능 **평가용**, 반은 B0에 넣어 다시 학습할 **학습용**이다.
- 화학적으로는 이중 돌연변이 순환(HH, XH, HY, XY) 네 꼭짓점 중 XY를 채우는 일이다. 나머지 셋은 D1에 이미 있다.

### 0-2. 목표 수 (사전 등록)

| 항목 | 값 |
|---|---|
| ok 라벨 목표 | **300** (쌍극자별로는 내부 반응 수에 비례, 5-2절) |
| 첫 제출 | **350** (D1의 이 20개 core ok 비율 0.873 기준) |
| 제출 상한 | 쌍극자별 목표의 2.5배 (5-3절) |
| 분할 | 평가용 약 150 / 학습용 약 150 (9-3절) |

### 0-3. D1과 같게 유지하는 것

| 항목 | D1 근거 |
|---|---|
| TS 탐색 | autodE 1.4.5, 반응당 1회 실행, IRC 없음, B3LYP-D3(BJ)/def2-SVP, RIJCOSX, SMD(water), xTB conformer (SPEC_D1_RUN §6.1) |
| 입체 확인 | `stereo_check.py` (§6.2) |
| 기준 구조 | `make_reference.py` (§6.3). 그 뒤 D1LADDER cr2 규칙으로 통일 (8절) |
| 입력과 단일점 | `build_sp_inputs.py`, ORCA 6.1.1 B3LYP-D3(BJ)/def2-TZVP SMD(water), 입력 5개·출력 7개 (§6.4–6.5) |
| 라벨과 게이트 | `assemble.py` → `stage3_parse.parse_one_rxn`, G1–G3 + 보조 게이트 (§7) |
| 인프라 재실행 | 1회 규칙 (§9.3) |
| 원소 표 | Si 추가판 (§4.4) |

---

## 1. 시작 조건 (하나라도 아니면 STOP) → `results/S0_start.json`

| # | 조건 |
|---|---|
| 1-1 | `origin/abl3` = `796a92004932d96ab60cd5f0bb134c3f5bd51f8c` 또는 그 뒤 |
| 1-2 | `origin/d1-dataset`의 `D1_build/dataset/SHA256SUMS`가 통과(`sha256sum -c`). `geometries.tar.gz`의 `ref_*.xyz`는 원본 run의 기준 구조(cr2 이전)다. 특히 `labels_d1_cr2.json` `7e5882bce4d47dcd8164b61320a390530463bfa14731029c122d7f09920b6755`, `labels_d1.json` `1eaa417102e20813beea9ba190ef8140233a4a9b0b1d9a69afac16aeaeb210a7`, `d1_manifest.csv` `d6abae6446d3fd294db706cebcbc290771f712803033e12695cb5a75bcee06f5`, `d1_status.csv` `a9df873b5021fb11e0d2bd2b2ba1b012abad9e7981f32b676172ec269cabfcf7`, `geometries.tar.gz` `a1d07f1f2367c929ddb70593b529a5e1ab0d0af5644e8922c93a1a60650c964f` |
| 1-3 | `$D1RUN`이 있고, 그 안의 `SPEC_D1_RUN.md`, `SPEC_D1_FIX1.md`, `config_run.yaml`, `run_task.sh`, `worker.sh`, `stereo_check.py`, `aggregate_run.py`, `ENV_REPORT.md`를 찾을 수 있다. `$D1RUN`의 git HEAD와 작업 트리 변경 여부를 기록 |
| 1-4 | 환경이 D1 때와 같다: ORCA `6.1.1`, xtb `6.7.1`, autodE `1.4.5`(tag commit `e7e71b33d8659fe921c16f877f9c1adddc4f9cff`), RDKit·Python 판이 `$D1RUN/ENV_REPORT.md`와 같다. 컴파일 확장 `cconf_gen`, `ade_dihedrals`, `ade_rb_opt` import 가능 |
| 1-5 | 원소 표 3곳(`analysis/espley_xtb_repro/fragmenter.py`, `analysis/b3lyp_full/build_strategy/graph/fragmenter.py`, `label_true/scripts/_common.py`)에 `"Si": 1.11`, `"Si": 14`가 있다(D1 Si 추가판). D1이 실제로 import한 경로의 파일과 sha256이 같다 |
| 1-6 | `origin/d1-ladder`의 `analysis/d1_ladder/refs_q.py`(분자 key, E_min)와 `/gpfs/tmp_cpu2/yeseo1ee/d1_ladder/Q_keys.parquet`가 있다 |
| 1-7 | UBAI 배정 자원이 12절 추정의 상한(약 9만 코어시간) 이상 남아 있다. 아니면 STOP하고 남은 양을 보고 |
| 1-8 | `$XRUN`, `$XS`가 없거나 비어 있다. scratch 여유 300 GB 이상 |

---

## 2. 브랜치 · 실행 트리 · 경로

### 2-1. 브랜치

```bash
cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction          # 주 저장소(실제 경로 확인)
git fetch origin abl3 d1-dataset d1-ladder
git worktree add -b d1x /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x origin/abl3
cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
git checkout origin/d1-ladder -- analysis/d1_ladder          # 읽기 전용 사본 (refs_q.py 등)
```
- 이 지시서를 `docs/specs/D1X.md`로 commit한다.
- D1 데이터셋 파일은 `git show origin/d1-dataset:D1_build/dataset/<파일>`로 `$XS/d1/`에 꺼내고 1-2의 sha256으로 확인한다.

### 2-2. 실행 트리 `$XRUN` (D1 실행 트리의 사본)

```bash
sbatch -p cpu1,cpu2 --time=1:00:00 --wrap "mkdir -p $XRUN $XS/jobs $XS/queue $XS/logs && rsync -a --exclude results/ --exclude '.git/' $D1RUN/ $XRUN/"
```

D1 실행 트리에서 **바꾸는 것은 아래뿐이다.** 그 밖의 줄은 바이트 그대로 둔다. diff를 `analysis/d1x/results/RUN_TREE_DIFF.patch`에 저장한다.

| 파일 | 바꾸는 것 | 그대로 둘 것 |
|---|---|---|
| `config_run.yaml` | `host` 블록의 scratch 경로(`$XS`), `run` 블록의 매니페스트·작업 목록 경로 | `ts_stage`, `sp_stage`, `gates`, `report` 블록(바이트 비교로 확인) |
| `d1x_manifest.csv`, `d1x_tasks.csv` | 새 파일(5절) | — |
| `worker.sh`, `run_task.sh` | 경로 변수(`RUN_DIR`, 매니페스트, 작업 목록, scratch)만 | 단계 목록(`ts`, `stereo`, `ref`, `inputs`, `sp`, `label`), claim/heartbeat/takeover 함수, 인프라 1회 재실행 규칙, 종료 코드, `#SBATCH` 자원(작업당 8코어, 32 GB) |
| `aggregate_run.py` | 입력·출력 경로, D1 고정 숫자(11,596 등)를 매니페스트에서 읽게 | 분류 규칙(§10.2), 게이트 잔차 표, 형제 중복 검사(§10.3) |

- 저장소 코드(`D1_build/d1_autode_pilot/*.py`, `fragmenter.py`, `label_true/scripts/*`, `build_inputs_graph.py`)는 D1이 쓴 판을 **그대로 import**한다. 1-5와 함께 import 경로의 sha256을 `S0_start.json`에 적는다.

### 2-3. 새 코드 `analysis/d1x/`

| 파일 | 내용 |
|---|---|
| `x_common.py` | 경로, seed, 상수, 원자적 쓰기 |
| `s0_start.py` | 1절 |
| `enumerate_interior.py` | Phase N |
| `prereg.py` | Phase G |
| `replay_check.py` | Phase K |
| `sample.py` | Phase S, T(보충 목록) |
| `refs_cr.py` | Phase R (D1LADDER `refs_q.py`의 key·조립 함수를 import) |
| `collect.py` | Phase C |
| `report.py` | Phase W |
| `jobs/*.slurm`, `jobs/submit.sh` | 제출 스크립트 |

---

## 3. Phase N — 내부 반응 목록 (`enumerate_interior.py`, CPU, QM 없음)

### 3-1. 대상

- **core 20개:** 쌍극자 5종(nitrile oxide 3, azide 5, azomethine ylide 6, nitrone 8, carbonyl ylide 11) × 골격 A, B, C, D. D1에서 R1 계열과 R2 계열이 둘 다 있는 core다: `3A 3B 3C 3D 5A 5B 5C 5D 6A 6B 6C 6D 8A 8B 8C 8D 11A 11B 11C 11D`.
- **반응물 조합(cell):** core마다 R1 = X(D1 R1 계열의 치환기 표지 80개, H 제외) × R2 = Y(D1 R2 계열의 표지 80개, H 제외). 쌍극자 SMILES는 같은 core·같은 X의 D1 R1 행에서, 쌍극자친화체 SMILES는 같은 core·같은 Y의 D1 R2 행에서 가져온다.
- **기대 cell 수 = 20 × 80 × 80 = 128,000.** 다르면 STOP.
- 반응(TS 한 건 = 한 행)은 cell마다 regio(방향), face(노보넨 exo/endo), 입체 형제를 D1과 같은 규칙으로 열거한다(SPEC_D1_RUN 부록 B).

### 3-2. 열거 코드

- D1 매니페스트를 만든 코드가 `$D1RUN`이나 저장소에 있으면 그것을 쓰고, 두 쪽 동시 치환을 허용하는 데 필요한 최소한만 고친다.
- 없으면 SPEC_D1_RUN 부록 B의 규칙으로 새로 작성한다. 이때 regio 템플릿, 입체 요소 세기, 거울상 합치기, 열거하지 않는 것(질소 반전, 쌍극자 E/Z)을 부록 B 그대로 따른다.
- 어느 경우든 **게이트 N-1을 통과해야만 내부 목록에 쓴다.**

### 3-3. 게이트

| # | 검사 | 실패 시 |
|---|---|---|
| N-1 | **D1 재현:** 같은 코드로 20개 core의 D1 행 전부(**5,705행, cell 3,220개**: R1 계열 2,505행, R2 계열 3,200행)를 `dipole_smiles`, `dipolarophile_smiles`, core 정보에서 다시 열거한다. cell마다 (regio, face, stereo_index, n_siblings, 정규화한 `product_smiles`, `mapped_smiles`의 원자 대응 그래프)가 D1 행과 1:1로 같아야 한다. 일치율 100 % | STOP(불일치 cell 목록 보고) |
| N-2 | cell 128,000개, 열 구성 = D1 매니페스트 열 + 아래 3-4의 추가 열 | STOP |
| N-3 | 내부 행 전부가 `fragmenter.smiles_reactants_and_formed`, `dipole_smiles_index`, `stereo_utils.dipole_backbone`을 오류 없이 통과, 형성 결합 2개, 두 조각 전하 0, 원소 ⊆ {H, C, N, O, F, Si, S, Cl, Br} | STOP |
| N-4 | 입체 열거 검산: 행 수가 cell마다 규칙 `2^(e−1)`로 센 값과 같다(D1 부록 B와 같은 검산) | STOP |
| N-5 | `stereo_check.py`의 단위 테스트(`tests/test_stereo_check.py`)를 내부 형제 반응 무작위 400개로 돌려 실패 0 | STOP |

### 3-4. 출력 `analysis/d1x/results/interior_manifest.csv`

- **이 파일이 그대로 배포 목록이 된다.** 행 순서는 (core, R1, R2, regio, face, stereo_index) 정렬이다.
- 열: D1 매니페스트 열 전부, 그리고 다음 값.
  - `kind = D1X`, `job_id = X000001…`, `meta_rxn_id = 3000001…`(D1의 1,000,001–1,011,596과 겹치지 않음을 assert)
  - `series = R1R2`, `panel = R1R2`
  - `attach_R1`, `attach_R2`(direct/p/m/o), `X_R1`, `X_R2`(부착 접두사를 뗀 치환기)
  - `ts_id` 형식은 D1과 같고 R1, R2 자리에 X, Y를 씀
  - `d1_job_XH`, `d1_cell_XH`(같은 core·X·R2 = H인 D1 cell), `d1_cell_HY`, `d1_cell_HH`
- 요약 `results/N_report.json`: cell 수, 행 수(쌍극자·골격별), 형제 수 분포, 무거운 원자 수 분포, sha256

---

## 4. Phase G — 사전 등록 (`prereg.py`) → `results/PREREG_D1X.md`, `results/prereg_d1x.json`

**제출 전에** commit한다. `sample.py`와 `jobs/submit.sh`는 두 파일이 HEAD에 있고 등록된 sha256(`x_common.py`, `enumerate_interior.py`, `sample.py`, `refs_cr.py`, `collect.py`, `interior_manifest.csv`, `$XRUN` 파일들)과 같은지 확인하고, 아니면 exit 3으로 멈춘다.

등록할 내용:
1. seed `20261203`, 5절의 추출·보충 규칙, 쌍극자별 목표 수와 상한
2. 9-3절의 평가용·학습용 분할 규칙
3. 8절의 기준 구조 규칙
4. 7-3절의 중간 점검 기준
5. 0-3절의 "D1과 같게 유지하는 것" 목록

---

## 5. Phase S·T — 표본 (`sample.py`)

### 5-1. 무작위 순서

- 쌍극자 d마다 내부 행을 `job_id` 순으로 놓고, `numpy.random.default_rng([20261203, d_index]).permutation`으로 순서 π_d를 정한다. d_index = nitrile oxide 0, azide 1, azomethine ylide 2, nitrone 3, carbonyl ylide 4.
- 이 순서는 결과를 보기 전에 고정되고, 라벨과 무관하다. 첫 제출과 보충이 모두 이 순서의 앞에서부터 차례로 나간다.

### 5-2. 쌍극자별 배분 (내부 행 수에 비례)

- N_d = 쌍극자 d의 내부 행 수, N = 합.
- 첫 제출 n_d = 350 × N_d / N, 목표 ok 수 t_d = 300 × N_d / N. 둘 다 최대 잉여법(largest remainder)으로 정수화해 합이 350, 300이 되게 한다.
- 첫 제출 = 각 쌍극자 순서 π_d의 앞 n_d행 → `$XRUN/d1x_tasks.csv`(우선순위 = 순서 번호).

### 5-3. 보충 (Phase T)

- 첫 제출 행이 모두 끝나면(ok 또는 분류된 실패) 쌍극자마다 ok_d를 센다.
- ok_d < t_d인 쌍극자는 π_d에서 이어지는 다음 k_d = ⌈(t_d − ok_d) / max(현재 ok 비율, 0.3)⌉행을 더 제출한다. 끝나면 다시 센다.
- 쌍극자별 누적 제출이 **⌈2.5 · t_d⌉**에 닿으면 그 쌍극자는 멈추고 부족분을 보고한다. 상한을 늘리거나 순서를 건너뛰지 않는다.
- 목표를 넘긴 ok 행도 모두 남긴다(버리지 않음).
- 출력: `results/S_sample.csv`(job_id, dipole, order_rank, batch, submitted, class).

---

## 6. Phase K — 재현 점검 (`replay_check.py`, 첫 제출 전)

| # | 내용 | 기준 | 실패 시 |
|---|---|---|---|
| K-1 | D1 ok 행 2개(R1 계열 1개, R2 계열 1개, `RUN_REPORT`의 job 중 아무거나, job_id를 기록)를 `$XRUN`의 사슬로 `inputs → sp → label`만 다시 계산. TS와 기준 구조는 D1의 `geometries/<job>/` 그대로 | 10개 라벨(d1, d2, elst, pauli, oi, disp, cpcm, cds, bsse_shift, barrier)이 `labels_d1.json`과 \|차\| ≤ 0.1 kcal/mol(D1 파일럿 P2 기준), 게이트 전부 참 | STOP |
| K-2 | 내부 첫 행 1개를 `ts → … → label` 전체 사슬로(smoke). autodE OptTS 입력 머리부가 SPEC_D1_RUN §5의 줄과 같다 | 사슬이 끝까지 돌아감(ok이든 과학적 실패이든), `pipeline` 분류 아님 | STOP |

---

## 7. Phase M — 계산 (`$XRUN`, D1 작업 풀 그대로)

### 7-1. 실행

- D1과 같은 작업 풀(`worker.sh`, `run_task.sh`)로 `d1x_tasks.csv`를 돌린다. worker 수는 MaxJobs 안에서 정한다.
- 각 행의 사슬: `ts → stereo → ref → inputs → sp → label`(SPEC_D1_RUN §6). 앞 단계가 실패하면 뒤 단계는 돌지 않는다.
- 이어 가기는 D1과 같은 방식(계산 노드 재제출 또는 `--dependency=afterany`). 로그인 노드 감시 프로세스는 두지 않는다.
- `sp/`의 출력과 `.gbw`, autodE 작업 트리는 지우지 않는다.

### 7-2. 분류

D1 §10.2와 같다: `ok`, `no_ts`, `gate_ts`, `stereo_mismatch`, `ref_fail`, `gate_label`, `engine_abnormal`, `infra_fail`, `pipeline`.

### 7-3. 중간 점검 (`aggregate_run.py --interim`)

끝난 행이 50, 150, 250, …(100행마다)일 때 돌린다. 아래에 해당하면 `$XS/queue/STOP`을 만들고 보고한다.

| 조건 | 기준 |
|---|---|
| 같은 사유의 `pipeline` 실패 | ≥ 3건 |
| 만들어진 라벨 중 게이트 탈락 | > 2 % |
| 1회 재실행 뒤 `infra_fail` | > 5 % |
| 입체 행 중 `stereo_mismatch` | > 15 % |

- ok 비율 자체는 **STOP 사유가 아니다.** 내부는 D1과 다른 영역이라 실패율도 결과다. 쌍극자별 ok 비율을 D1(같은 20개 core: azide 0.97, azomethine ylide 0.79, carbonyl ylide 0.51, nitrile oxide 0.99, nitrone 0.99)과 나란히 보고한다.

---

## 8. Phase R — 기준 구조 통일 (`refs_cr.py`, QM 없음)

**왜:** D1 정답 라벨(cr2)은 같은 분자의 반응물 기준 구조를 최저 에너지 하나로 통일했다(D1LADDER Phase Q·V). 내부 반응 XY의 쌍극자는 D1의 XH와 **같은 분자**이고, 쌍극자친화체는 HY와 같은 분자다. 같은 기준을 써야 순환(HH, XH, HY, XY)의 차이에 기준 구조 잡음이 섞이지 않는다.

| 단계 | 규칙 |
|---|---|
| R-1 | ok 행마다 조각 1(쌍극자), 조각 2(쌍극자친화체)의 분자 key를 `refs_q.py`의 key 함수(D4: 정규 isomeric SMILES + 고정 결합 상태, 거울상 합침)로 만든다. 그래프 검사(D5)도 같은 함수로 한다 |
| R-2 | key가 D1 cr2에 있으면: `e_frag{k}_rel_eh` = 그 key의 D1 cr2 값(E_min), 기준 xyz = cr2가 쓴 구조(`Q:label_min` → D1 `geometries.tar.gz`의 `geometries/<src_job>/ref_*.xyz`, `V:label_min` → `cr2_V_refs/`; D1 데이터셋 README 참조). `d1_kcal`, `d2_kcal`, `barrier_kcal`과 잔차 열을 **D1LADDER의 조립 함수로** 다시 계산한다 |
| R-3 | key가 D1에 없으면: 이 run의 기준 구조를 그대로 둔다(`src = own`) |
| R-4 | 모든 행에 D1 cr2와 같은 형식의 `cr` 필드를 단다(`changed`, key, `src1`/`src2` = `D1cr2:<job_id>` 또는 `own`, 바뀌기 전 값 `orig`) |
| R-5 | 진단: 이 run 자체의 기준 에너지 − D1 E_min(kcal/mol) 분포. 이 run의 기준 구조가 D1 E_min보다 0.5 kcal/mol 넘게 **낮은** 행은 목록으로 보고만 한다. 그 행도 D1 E_min을 쓴다(순환 HH·XH·HY·XY가 같은 기준을 공유하도록). D1 라벨은 고치지 않는다 |

게이트:
| # | 검사 | 실패 시 |
|---|---|---|
| R-G1 | 바꾼 뒤에도 G1 \|d1 + d2 + eint_spe − barrier\| ≤ 1e-6, G3 잔차가 바꾸기 전과 같음(기준 에너지는 d와 barrier에 같은 양으로 들어감) | STOP |
| R-G2 | D1X 행이 쓰는 key마다, 같은 key를 가진 D1 cr2 행들의 `e_frag{k}_rel_eh`가 모두 같음(\|차\| ≤ 1e-9 Eh; cr2가 통일돼 있다는 전제 확인) | STOP(어긋난 key 목록 보고) |

---

## 9. Phase C — 정리 · 3채널 · 분할 (`collect.py`)

### 9-1. 라벨 파일

- `results/labels_d1x.json`: ok 행. 레코드 형식은 `labels_d1_cr2.json`과 같다(필드 79개 + `kind`, `X_R1`, `X_R2`, `attach_R1`, `attach_R2`, `d1_cell_*`).
- `results/d1x_status.csv`: 제출한 모든 행. D1 `d1_status.csv`와 같은 열 + `order_rank`, `batch`
- `$XS/geometries/<job_id>/`: `ts.xyz`, `ref_dipole.xyz`, `ref_dipolarophile.xyz`(통일된 기준 구조), `product.xyz` → `results/geometries_d1x.tar.gz`(이름순, 고정 mtime, D1과 같은 방식)

### 9-2. 3채널

- `gnn3.channels.labels_to_channels`로 strain, inter, solv, barrier를 만든다. 10개 라벨 → 열 대응은 F_pairs_cr2를 만든 D1LADDER 코드와 같게 한다(`bsse_shift_kcal` → `c_ghost`).
- **검산 C-1:** 같은 함수로 D1 cr2 행 50개(무작위, seed 기록)의 3채널을 만들어 `analysis/espb/results/P_reactions.csv`의 값과 비교, 최대 \|차\| ≤ 1e-9. 다르면 STOP.
- 출력 `results/labels_d1x_3ch.parquet`: job_id, meta_rxn_id, dipole, core(ESPB `P_reactions.csv`와 같은 `"<dipole>/<골격>"` 형식), core_code(`3A` 등 매니페스트 형식), X_R1, X_R2, attach_R1, attach_R2, regio, face, stereo_index, strain, inter, solv, barrier, split

### 9-3. 평가용 · 학습용 분할 (사전 등록)

- 쌍극자마다 ok 행을 순서 π_d의 번호 순으로 놓고 **번갈아** 배정한다: 1번째 eval, 2번째 train, 3번째 eval, …
- 라벨 값을 보지 않고 순서 번호만으로 정한다.
- 출력 `results/split_d1x.csv`(job_id, dipole, order_rank, split). 쌍극자·골격별 개수 표를 보고서에 싣는다.
- **평가용 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다.** 이 문장을 `split_d1x.csv` 머리 주석과 보고서에 적는다.

### 9-4. 순환 꼭짓점 확인 (설명용)

ok 행마다 같은 core의 D1 cr2 ok 행이 있는지 센다.
- HH: R1 = H, R2 = H
- XH: R1 = X, R2 = H
- HY: R1 = H, R2 = Y

cell 단위로 셈다(regio·입체 대응은 다음 지시서에서 정함). 출력 `results/cycle_availability.csv`와 요약(네 꼭짓점이 다 있는 비율, 평가용·학습용 각각).

### 9-5. 게이트

| # | 검사 | 실패 시 |
|---|---|---|
| C-2 | ok 행 전부 G1–G3과 보조 게이트 통과(D1 `aggregate_run` 규칙) | STOP |
| C-3 | 형제 중복 검사(D1 §10.3)에서 같은 TS인 형제 쌍 수를 보고(지우지 않음) | 보고만 |
| C-4 | `labels_d1x.json`의 job_id ⊆ `interior_manifest.csv`, D1 job_id와 겹치지 않음 | STOP |

---

## 10. Phase W — 보고 · commit · push

### `results/RUN_REPORT_D1X.md` (한국어, 표 위주, D1 `RUN_REPORT.md`와 같은 순서)

1. 실행 요약: commit, `$XRUN` diff 요약, 기간, 제출 수, 사용 코어시간
2. 내부 목록(N_report): cell·행 수, N-1 재현 결과
3. 표본: 쌍극자별 N_d, n_d, t_d, 보충 회차, 누적 제출, ok, 부족분
4. 분류표: 전체, 쌍극자별, 골격별, 부착(R1·R2) 조합별. D1 같은 core의 ok 비율과 나란히
5. 게이트 잔차 분포(G1–G3), 탈락 건
6. 기준 구조(8절): key 일치 비율, `own` 비율, R-5 진단
7. 분할 표(쌍극자 × 골격 × eval/train)
8. 순환 꼭짓점 확인 요약
9. 재실행 기록, 중간 점검 기록
10. 한계: 결측이 무작위가 아닐 가능성(실패가 특정 쌍극자·조합에 몰림), 평가용 수가 목표에 못 미친 쌍극자

**구조 표기:** 반응을 예로 들 때는 이름이 아니라 구조식 그림(RDKit, `results/figures/struct_*.png`)으로 보인다.

### manifest와 commit
- `results/d1x.json`: 모든 결과 파일과 입력의 sha256, 코드 sha256, 판, SLURM job id
- commit: `analysis/d1x/`(코드와 `results/`, tar 포함), `docs/specs/D1X.md`. `$XS`와 `$XRUN`의 계산 파일은 commit하지 않는다(경로와 sha256만 기록).
- `git push -u origin d1x`. push한 HEAD를 보고서에 적고 다시 commit·push한다.

**여기서 멈춘다.**

---

## 11. STOP 조건

| 시점 | 조건 |
|---|---|
| 1 | 시작 조건 실패, 환경 판이 D1과 다름, 배정 자원 부족 |
| N | N-1(D1 재현) … N-5 실패, cell 수가 128,000이 아님 |
| G | 사전 등록 전에 제출하려 함 (스크립트가 exit 3) |
| K | K-1, K-2 실패 |
| M | 7-3 중간 점검 조건, 이어 가기 방식을 정할 수 없음, 용량 부족 |
| R | R-G1, R-G2 실패 |
| C | C-1, C-2, C-4 실패 |
| 언제든 | 방법·게이트·기준 구조 규칙·autodE를 바꾸고 싶어짐, 표본 순서를 건너뛰거나 상한을 늘리고 싶어짐, 2-2절 표 밖의 실행 트리 수정이 필요함 |

STOP하면 무엇이 어긋났는지, 해당 파일과 줄, 선택지를 적어 보고하고 기다린다.

---

## 12. 비용 추정 (추정치, 실제는 보고서에 기록)

- D1 본계산: 끝난 10,928행에 1,394,444 코어시간 → 행당 약 128 코어시간(실패 행 포함).
- 내부 반응은 양쪽에 치환기가 있어 원자가 더 많으므로 행당 비용이 더 클 수 있다.
- 첫 제출 350행: 약 4.5만 코어시간(행당 1.5배로 잡으면 약 6.7만).
- 보충까지 최대 약 500–600행이면 약 6.4만–9만 코어시간.
- 동시 10작업 × 8코어 기준으로 첫 제출은 약 3–5주가 걸린다.

## 참고 문헌

- Stuyver, Jorner & Coley, *Sci. Data* 10, 66 (2023). doi:10.1038/s41597-023-01977-8 — D0·D1 TS 절차
- Young, Silcock, Sterling & Duarte, *Angew. Chem. Int. Ed.* 60, 4266 (2021). doi:10.1002/anie.202011941 — autodE
- Kramer, Fuchs & Liedl, *J. Chem. Inf. Model.* 55, 483 (2015). doi:10.1021/acs.jcim.5b00018 — 화학적 이중 돌연변이 순환과 비가산성
