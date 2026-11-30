# IMP3 — GNN3 성능을 올릴 수 있는 세 가지 방법을 각각 시험 — Claude Code 실행 지시서

**저장소:** `origin/espb` HEAD(`f83fb49` 또는 그 뒤)에서 새 브랜치 **`imp3`**를 만든다. 새 worktree는 `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-imp3`(이하 `$WT`)다.
**이 파일:** `docs/specs/IMP3.md`로 commit한다.
**새 코드:** `analysis/imp3/` · **결과:** `analysis/imp3/results/` · **scratch:** `$IM=/gpfs/tmp_cpu2/yeseo1ee/imp3`

**읽기만 하는 것**
- GNN3R2 결과: `analysis/gnn3r2/results/` (짝, 분할, CV 예측, 평가)
- ESPB 결과: `analysis/espb/results/P_reactions.csv` (반응별 라벨, AP-1 검사에만 사용)
- g2r 입력: `$G2R=/gpfs/tmp_cpu2/yeseo1ee/g2r` (원자 토큰, `X182_lf.parquet`)
- 코드: `gnn3/` 패키지, `analysis/gnn3r2/`, `analysis/espb/`

**기존 코드는 고치지 않는다.** 필요한 코드는 `analysis/imp3/`로 복사한 뒤 3-3절 표에 적은 곳만 바꾼다.

**순서:** 1 시작 조건 → 2 브랜치·폴더 → P(짝·분할 표, CPU) → G(사전 등록 commit) → R0(복사 코드 재현 검사, GPU) → AP · EQ · LC(학습, GPU) → C(모으기) → E(평가) → F(그림) → R(보고·commit·push) → **멈춤**

---

## 0. 무엇을, 왜

### 0-1. 목표

GNN3R2(P_main MAE: strain 0.813, inter 0.638, solv 0.509, barrier 0.747 kcal/mol)를 기준으로, 아래 세 방법을 **한 번에 하나씩만 바꿔** 같은 test 짝 8,175개에서 비교한다.

- **비유:** 수율이 멈춘 반응에서 조건을 하나씩만 바꿔 보는 실험이다. 시약 당량(AP), 촉매(EQ), 원료 양(LC)을 따로 바꿔야 어느 것이 효과인지 알 수 있다.

| arm | 바꾸는 것 하나 | 그대로 두는 것 | 새 DFT 계산 |
|---|---|---|---|
| **AP** | 학습 짝: 기준 짝(H·Ph·anchor 기준)에 더해, 같은 계열 안에서 만들 수 있는 모든 짝을 학습에 넣는다 | 모델, 입력, 분할, 검증 짝, test 짝, 표준화 | 없음 |
| **EQ** | 모델의 원자 층: 거리만 쓰는 층을 방향(벡터)까지 쓰는 층으로 바꾼다 | 학습 짝, 입력, 분할, 읽어내기, 머리, 학습 규칙 | 없음 |
| **LC** | 학습 core 수: 25 / 50 / 75 %로 줄여 학습 곡선을 그린다 (100 % = GNN3R2) | 모델, 입력, test 짝 | 없음 |

### 0-2. 근거

- **AP:** 가능한 분자 쌍을 모두 만들어 차이를 학습하는 방식. Fralish et al., *J. Cheminform.* 2023, 15, 101 (doi:10.1186/s13321-023-00769-x).
- **EQ:** 원자마다 스칼라와 벡터를 함께 전달하는 층(PaiNN). Schütt, Unke, Gastegger, *Proc. ICML* 2021, PMLR 139, 9377–9388 (PMLR은 DOI를 발급하지 않음; arXiv doi:10.48550/arXiv.2102.03150). 방향 정보를 쓰는 모델이 적은 데이터로 높은 정확도를 낸 사례: Batzner et al., *Nat. Commun.* 2022, 13, 2453 (doi:10.1038/s41467-022-29939-5).
- **LC:** 학습 자료 수에 따른 오차 곡선(log–log)으로 자료를 늘릴 가치를 판단한다. Faber et al., *J. Chem. Theory Comput.* 2017, 13, 5255 (doi:10.1021/acs.jctc.7b00577).

### 0-3. LC가 "core 수 늘리기"를 대신하는 이유

core를 실제로 늘리려면 새 반응 수천 개의 DFT 라벨 계산이 필요하다. 이 지시서는 그 계산을 하지 않는다. 대신 가진 core를 줄여 가며 오차가 아직 내려가는 중인지 본다. 곡선이 100 %에서도 내려가면 core 추가가 유망하다는 근거가 되고, 평평하면 근거가 없다.

### 0-4. 하지 않는 것

| 항목 | 이유 |
|---|---|
| 새 DFT·xTB 계산 | 0-3절 |
| AP와 EQ를 합친 모델 | 한 번에 하나만 바꾼다 |
| grid·학습 규칙 변경 | GNN3R2와 같게 둔다 (`gnn3/gnn3/constants.py`) |
| GNN3R2 재학습 | CV 예측(`analysis/gnn3r2/results/cv/gnn3_fold*.parquet`)을 기준으로 그대로 쓴다. R0에서 fold 4 하나만 재현 검사로 다시 돌린다 |
| 이전 결과 삭제 | 이 실험이 대체하는 이전 판이 없다 |

### 0-5. 분기 규칙 (사용자 지시 2026-11-30)

**이 지시서에 정해지지 않은 선택이 나오면 묻지 않는다. Claude Code가 추천하는 쪽으로 정하고 진행한다.**

1. 정한 내용은 그때마다 `results/DECISIONS.md`에 한 줄씩 적는다: 상황 / 선택지 / 고른 것 / 이유.
2. 고르는 기준의 우선순위: (a) GNN3R2와의 비교가 공정하게 유지되는 쪽, (b) test 점수를 보지 않고 정할 수 있는 쪽, (c) 계산이 적은 쪽.
3. 버그를 찾으면 고치고, 무엇을 왜 고쳤는지 `DECISIONS.md`에 적은 뒤 계속한다.
4. 11절의 "중단" 상황에서도 묻지 않는다. **그 arm만 중단**하고, 나머지 arm을 끝낸 뒤 보고서에 중단 사유를 적어 push한다.
5. 단, 다음 두 가지는 어떤 경우에도 하지 않는다: **test 점수를 보고 grid·규칙·모델을 바꾸는 것**, **기존 코드와 기존 결과 파일을 고치거나 지우는 것**.

### 0-6. HPC 규칙 (저장소 `CLAUDE.md`)

- 모든 계산은 `sbatch`, `--time=48:00:00`. 로그인 노드에서는 one-shot 제출, git, `squeue`, `scancel`, `sinfo`만 한다.
- MaxSubmit 20, MaxJobs 10. array 원소 하나가 한 칸이다. 제출 전에 `squeue -u $USER -h | wc -l`을 확인한다.
- 로그인 노드에 남는 프로세스(poller, 반복 제출 루프)는 쓰지 않는다. 의존성 사슬과 array만 쓴다.
- 모든 작업은 멱등이고 출력은 원자적으로 쓴다(임시 파일 → `os.replace`). 48 h 벽에 걸리면 같은 명령으로 다시 제출한다.
- `/gpfs` 아래 scratch 파일은 commit하지 않는다.
- GPU는 **RTX 3090만** 쓴다(`-p gpu1 --gres=gpu:rtx3090:1`). GNN3R2가 RTX 3090에서 나왔다.

---

## 1. 시작 조건 → `results/S0_start.json`

하나라도 다르면 11절 "전체 중단"이다.

| # | 조건 |
|---|---|
| 1-1 | `origin/espb` = `f83fb49` 또는 그 뒤 |
| 1-2 | `analysis/gnn3r2/results/` sha256: `F_pairs_r.csv` `9d75fae8b7ba39ab7d83112342a7ddd299017ad7eb3b05f97a4409deec4f3455`, `S_folds_r.csv` `0f0895611d42c276bcf28e0346027aac33c7c0c8454b4e64a4366e7cd7ce278a`, `S_splits_r.json` `8b660f9fb8f3e3d794b166d18c0e93bce50a1c3ae93f0f4de3fe57fbfc260ef5`, `B_label_report.json` `a3e30bf438d21aa817f317903135e06cc7ef9ff81ae464d4c8c361e2405d5007`, `eval/metrics.csv` `9d176e94eac49bc12912ffa2c3f1d27f2d61352bce7a159e3727dacabbe30cc1` |
| 1-3 | split 파일 sha256: `splits/T1__f0.json` `b4353087b159dd1e8ef92d570c6907288729c42f4701c4e0df85979b8aada835`, `f1` `3de69f5ad84174beb3ee444f2d119fec41ccea4c3cec50f8f1dbc2e08dbd0d0e`, `f2` `92d9ddac1c40883a9ee8ceacf70c25378e3ebe3d416f1690040b506d61d6a84d`, `f3` `887fb7a50e127f7a14d336a818b05b54f3cdf327067f9b32113bdc424f4ad17d`, `f4` `deeb6cb4fcce2afb4005a98eac2cd2690d5e4df04fcf31fc101c1cbf0c6f6452` |
| 1-4 | GNN3 CV 예측 sha256: `cv/gnn3_fold0.parquet` `5fcbdad85b7b96ce202e2412ecb2ba45069e82c85504c434671ad4a73333db29`, `fold1` `7c40ec36a26a9887887f86ca0e547ea2aedc53a81953858199cc7d6620d830a3`, `fold2` `843a44eace18ead6d4556d1866b62899af2f56226389a67d08e1606c4b765543`, `fold3` `c852ccdd4b288938a94db59d7529f99ce7fcddf0486a72edee7137b4669c482d`, `fold4` `3f9949c9b391e1c09a01799455c100d9cabc33556d254aba076b97441cb1aabe`. `cv/gnn3_fold4.json` `43c1d58d46f147d214b7117c2e1b274f00c93825c16d754229afc71ca0475ce3` |
| 1-5 | `$G2R/lf/X182_lf.parquet` sha256 = `66c40316319870214e4773b5a838af380d90220f1318536d5b6ac7524955754d` |
| 1-6 | 복사 원본 코드 sha256: `gnn3/gnn3/training.py` `bbd6e6c050eb6039ac00350af258051db204368a6c428dcca1e2c6029bb61a76`, `gnn3/gnn3/model.py` `5a3fe1ffdeeec9e72e9b11a745e27fcf3d82a9fc7b025adc926c5140d11bc8c6`, `gnn3/gnn3/data.py` `d21d4e3a7b17a051e955262266adcfab5bb01227d8a080b85eb325f8bf5477b6`, `gnn3/gnn3/constants.py` `e0695828054e8566c860701687d4697ef7f4619b74329a90927ef30cb0a4c175`, `gnn3/gnn3/metrics.py` `86bb77c685255f1da07bc99dee33cfd79902c499f647ade31d041d04644a6d88`, `gnn3/jobs/run.slurm` `6daa72bebfc0b739f15a88f8cf693400f1a5beb2b2016b604af9329b711b11b1`, `analysis/gnn3r2/gr_common.py` `d11d5e2a1b8072b12cfa4fc25da5c2cea3e6588e8a205da29d547072b943c1ce`, `analysis/espb/compare.py` `71ba9a0048d92e170a94268ef6935b0bc2083f84cacb4c865a2981da792285e5`, `analysis/espb/figures.py` `5bbc68124a3e4b6ed15badfc8f21cb09b7fd49b98c4518afb8b4d09e733be6f1` |
| 1-7 | `analysis/espb/results/P_reactions.csv` sha256 = `085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e` |
| 1-8 | `analysis/espb/results/E_primary.csv`의 `mae_gnn3` = strain 0.813491, inter 0.637997, solv 0.508762, barrier 0.746699 (소수 6자리) |
| 1-9 | 환경: `env_d1fu2`(`/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2`, torch 2.2.1+cu118)에서 `gnn3` 패키지가 import된다. `env_espley`에 sklearn 1.3.1이 있다. 판을 기록한다 |
| 1-10 | `$IM`이 없거나 비어 있다. 디스크 여유 30 GB 이상 |

---

## 2. 브랜치 · 폴더

```
cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction        # 주 저장소 (실제 경로 확인)
git fetch origin espb:refs/remotes/origin/espb
git worktree add -b imp3 /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-imp3 origin/espb
sbatch -p cpu1,cpu2 --time=48:00:00 --wrap "mkdir -p $IM/logs $IM/P $IM/units"
```
- 이 지시서를 `docs/specs/IMP3.md`로 commit한다.
- 제출할 때마다 `--output=$IM/logs/%x_%j.out`(array는 `%x_%A_%a.out`)을 준다.

### 2-1. 새 폴더 `analysis/imp3/`

| 파일 | 내용 | 환경 |
|---|---|---|
| `im_common.py` | 경로, 상수, seed, 원자적 쓰기. `analysis/gnn3r2/gr_common.py`의 helper(`sha256`, `write_atomic`, `write_json`, `read_json`, `import_gnn3`)를 복사. `dataset()`은 `gr_common.dataset()`과 같은 인자로 `gnn3.data.PairDataset`을 만든다 | 표준 라이브러리 |
| `s0_start.py` | 1절 | reactot |
| `prep.py` | Phase P (4절) | env_espley |
| `prereg.py` | Phase G (5절) | reactot |
| `im_training.py` | `gnn3/gnn3/training.py`의 사본 + 3-3절 변경 | env_d1fu2 |
| `eq_model.py` | EQ 모델 (7절) | env_d1fu2 |
| `train_unit.py` | 학습 실행기: `--arm {CTRL,AP,EQ,LC} --fold k` (LC는 fold 하나에서 unit 9개를 차례로 돈다) | env_d1fu2, GPU |
| `collect.py` | Phase C | env_d1fu2 |
| `compare.py` | Phase E. `analysis/espb/compare.py`의 `gnn3_evaluate`, `holm`, `check_e0`, `errors`, `paired`를 복사 | env_d1fu2 |
| `figures.py` | Phase F | reactot |
| `report.py` | Phase R | reactot |
| `jobs/run.slurm` | `gnn3/jobs/run.slurm`의 사본. 바꾸는 것은 로그 기본 경로와 `GNN3_SCRATCH=$IM`뿐 | — |
| `jobs/py.slurm`, `jobs/env.sh` | `analysis/espb/jobs/`의 사본. 바꾸는 것은 scratch 변수(`IMP3_SCRATCH`, 기본 `$IM`)와 로그 경로뿐 | — |
| `jobs/submit_train.sh` | R0 → AP·EQ·LC → C → E → F·R 사슬 (12절) | 로그인 노드 one-shot |

- 원본과 사본의 diff를 `results/COPY_DIFF.patch`에, 원본 sha256을 `results/COPY.json`에 기록한다.

---

## 3. 공통 학습 규칙

### 3-1. GNN3R2와 같게 두는 것 (`gnn3/gnn3/constants.py` 값 그대로)

| 항목 | 값 |
|---|---|
| 타깃 | strain, inter, solv, barrier (짝 ΔΔ, kcal/mol) |
| loss | 표준화 L1 + 0.1 × \|barrier − (strain + inter + solv)\| / s_barrier |
| 최적화 | AdamW lr 1e-3, weight decay 1e-4, cosine T_max 300, dropout 0.1, batch 64짝 |
| 순서 뒤집기 | 매 epoch 짝마다 확률 0.5로 (b, a)로 넣고 타깃 부호를 뒤집는다 |
| 튜닝 | grid L ∈ {4, 6} × W ∈ {64, 128}. inner_train으로 학습, inner_val(기준 짝)로 early stopping(patience 30). 검증 지표 = 4개 표준화 MAE의 평균. 동률이면 grid 앞 칸 |
| 최종 | 고른 칸을 train 전체로 best_epoch만큼 학습. seed 5개(`20261019` … `20261023`). test 예측 = 5개 평균, 표준편차 = `yhat_seed_sd` |
| 표준화 | 특징은 학습 반응, 타깃 scale은 **학습 기준 짝**에서 계산 (`Standardizer.from_training_pairs`) |
| 검사 | 반대칭(M-1: \|f(a,b) + f(b,a)\|, \|f(a,a)\| ≤ 1e-4 kcal/mol, test 짝 200개), 누출(`check_no_leak`) |
| 출력 열 | `PREDICTION_COLUMNS` (pair_id, ref_kind, pos, fold, rung, arm, model, target, y, yhat, base, beta, yhat_seed_sd) |

### 3-2. unit과 이름

| arm | unit | 이름 | 수 |
|---|---|---|---:|
| CTRL (R0 전용) | fold 4 | `CTRL__f4` | 1 |
| AP | fold 0–4 | `AP__f<k>` | 5 |
| EQ | fold 0–4 | `EQ__f<k>` | 5 |
| LC | fold 0–4 × 비율 {25, 50, 75} × 반복 {0, 1, 2} | `LC<pp>_r<r>__f<k>` | 45 |

- 출력: `$IM/units/<이름>.json`, `<이름>.parquet`, `<이름>__seed<j>.pt`
- parquet의 `arm` 열 = arm 이름, `model` 열 = `AP` / `EQ` / `LC25_r0` 식 이름, `rung` = `"lf3"`.

### 3-3. `im_training.py`에서 바꿀 곳 (이 밖은 원본 그대로)

| # | 원본 (`training.py`) | 바꾸는 내용 |
|---|---|---|
| T-1 | `train_one_fit(dataset, cell, train_pairs, validation_pairs, …)` | 인자 두 개 추가: `model_builder`(기본 `gnn3.model.build_model`), `extra_pairs`(기본 None; AP용 `(rows_a, rows_b, targets_kcal)` 배열). 둘 다 기본값이면 **연산 순서와 난수 호출이 원본과 정확히 같아야 한다** (R0가 확인) |
| T-2 | `iterate_training_batches` | `extra_pairs`가 있을 때만 6-2절의 epoch 규칙을 쓴다. 없으면 원본 함수를 그대로 호출 |
| T-3 | `run_cross_validation_unit(dataset, fold, out_dir, …)` | `run_unit(dataset, split, name, out_dir, arm, model_builder, extra_builder)`로 일반화. `split`은 `FoldSplit`(train, test, inner_train, inner_val). `extra_builder(pair_rows)`는 그 fit의 학습 기준 짝으로 AP 추가 짝을 만든다 |
| T-4 | 캐시: unit json 하나 | **fit 단위 캐시 추가.** 튜닝 칸마다 `$IM/units/<이름>/tune_<i>.json`, 최종 seed마다 `final_<j>.json` + `.pt` + 예측 `.npy`를 원자적으로 쓴다. 다시 제출하면 끝난 fit은 건너뛴다. 지문이 다르면 `TrainingError` |
| T-5 | 지문 `UnitSettings.as_dict` | `code = "imp3-1"`, `arm`, `name`, 추가 짝 표의 sha256(AP), LC split 파일 sha256(LC), 모델 종류(`GNN` / `EQ`)를 더한다 |
| T-6 | `save_model_file` | `model` 키에 `"GNN"` 또는 `"EQ"` 기록 |
| T-7 | unit json | `n_parameters`(학습 가능한 가중치 수), epoch당 평균 초, `n_extra_pairs`를 더한다 |

- `PairDataset`, `Standardizer`, `check_antisymmetry`, `check_no_leak`, `predictions_kcal`, `identity_penalty_loss`, `swap_pair_order`는 `gnn3` 패키지에서 **import해 그대로 쓴다** (복사하지 않는다).

---

## 4. Phase P — 짝·분할 표 (`prep.py`, `env_espley`, CPU) → `results/P_report.json`

### 4-1. AP 추가 짝 표

- **묶음:** 기준 짝을 `(fam, b_rxn)`으로 묶는다(`F_pairs_r.csv` 열). 한 묶음은 같은 계열, 같은 기준 반응 b를 쓰는 짝들이다.
- **추가 짝:** 한 묶음 안의 서로 다른 두 기준 짝 p, q (pair_id 오름차순으로 p < q)마다 하나를 만든다.
  - a = p의 a_rxn, b = q의 a_rxn
  - 타깃(4개) = 타깃(p) − 타깃(q). `[label(a_p) − label(b)] − [label(a_q) − label(b)] = label(a_p) − label(a_q)`이므로 정확하다.
- **fold k의 추가 짝:** fold k의 train 기준 짝만으로 만든다. test 짝과 test 반응은 들어가지 않는다.
- **출력:** `$IM/P/ap_pairs_f<k>.parquet` (열: p_pair_id, q_pair_id, a_rxn, b_rxn, fam, core, strain, inter, solv, barrier). 행은 (p_pair_id, q_pair_id) 오름차순.
- inner fit용 추가 짝은 학습 때 inner_train 기준 짝만으로 걸러 쓴다(p와 q가 둘 다 inner_train에 있는 행).

### 4-2. LC 분할

- fold k의 train core 집합 C_k(fold −1 core 포함)를 이름 오름차순으로 정렬한다.
- 반복 r ∈ {0, 1, 2}: `np.random.default_rng(20261130 + 100 * k + r).permutation(C_k)`.
- 비율 f ∈ {0.25, 0.50, 0.75}: 그 순서의 앞에서 `n_f = int(np.floor(f * len(C_k) + 0.5))`개 core를 쓴다. 같은 r 안에서 25 ⊂ 50 ⊂ 75 ⊂ 100이다.
- train = 그 core들의 기준 짝(pair_id 오름차순). test = `T1__f<k>.json`의 test 그대로.
- inner = train에 `GroupKFold(4)`(group = core)를 걸어 **첫 split** (= `analysis/gnn3r2/splits_r.py`의 규칙).
- **출력:** `results/lc_splits/LC<pp>_r<r>__f<k>.json` (키: split, fold, frac, rep, cores, train, test, inner_train, inner_val). `results/P_lc_splits.json`에 파일별 sha256과 개수를 적는다.

### 4-3. gate

| # | 검사 | 실패 시 |
|---|---|---|
| P-1 | 짝 8,344개, fold별 test 짝 수 = {−1: 169, 0: 1,682, 1: 1,705, 2: 1,414, 3: 1,344, 4: 2,030} | 전체 중단 |
| P-2 | 묶음 수(전체) 332. fold별 train 추가 짝 수 = {0: 144,271, 1: 139,262, 2: 146,548, 3: 147,643, 4: 133,955} | 규칙이 4-1절과 같은지 다시 확인한다. 같으면 실제 값을 `DECISIONS.md`에 적고 진행 |
| P-3 (AP-1) | fold마다 추가 짝 1,000개를 무작위(seed 20261130)로 뽑아, `P_reactions.csv`의 반응별 채널(strain, inter, solv, barrier)로 다시 만든 `값(a) − 값(b)`와 비교. max \|차\| ≤ 1e-9 | AP 중단 |
| P-4 (AP-2) | fold k 추가 짝의 반응 ∩ fold k test 반응 = ∅. 모든 추가 짝의 a ≠ b | AP 중단 |
| P-5 | LC: fold별 train core 수 = {0: 42, 1: 42, 2: 40, 3: 43, 4: 39}. `n_f` = fold 0·1: 11 / 21 / 32, fold 2: 10 / 20 / 30, fold 3: 11 / 22 / 32, fold 4: 10 / 20 / 29 | LC 중단 |
| P-6 | LC: 모든 split에서 train ∩ test = ∅(짝, 반응, core), inner_train ∪ inner_val = train, 둘은 서로소, inner_val core ∩ inner_train core = ∅, inner_val이 비어 있지 않다 | LC 중단 |
| P-7 | LC: 같은 (k, r)에서 25 % core ⊂ 50 % core ⊂ 75 % core ⊂ C_k | LC 중단 |

---

## 5. Phase G — 사전 등록 (`prereg.py`) → `results/PREREG_IMP3.md`, `results/prereg_imp3.json`

학습을 하나라도 제출하기 **전에** commit한다. `train_unit.py`는 다음을 확인하고, 아니면 exit 3으로 멈춘다.
- 두 파일이 HEAD에 commit되어 있다.
- json에 적힌 sha256(`im_common.py`, `im_training.py`, `eq_model.py`, `train_unit.py`, `collect.py`, `compare.py`, P 산출물)이 현재 파일과 같다.

등록할 내용:
1. 0-1절 arm 정의와 0-4절 제외 목록
2. 3절 학습 규칙, 6-2절 AP epoch 규칙, 7절 EQ 층 정의, 4-2절 LC 분할 규칙과 seed
3. 9-2절 주 비교·판정 규칙과 Holm 범위
4. 9-3절 LC 판정 규칙

사전 등록 뒤에 코드를 고쳐야 하면(0-5절 3번) 고친 뒤 `prereg.py`를 다시 돌려 새 sha256으로 commit하고, 바뀐 파일과 이유를 `DECISIONS.md`에 적는다. 이미 끝난 unit 가운데 그 수정의 영향을 받는 것은 지우고 다시 돌린다.

---

## 6. arm AP — 같은 계열 안의 모든 짝

### 6-1. 정의

- 모델 = GNN3 (`gnn3.model.build_model`), 변경 없음.
- 표준화 = 학습 **기준 짝**과 그 반응으로 계산한다(GNN3R2와 같은 값). 추가 짝은 표준화 통계에 쓰지 않는다.
- 검증(early stopping)과 test = 기준 짝 그대로.

### 6-2. epoch 규칙 (T-2)

학습 기준 짝 n개, 추가 짝 pool m개(m ≥ n)일 때 매 epoch:

1. `pick = rng.choice(m, size=n, replace=False)` — 추가 짝 n개를 새로 뽑는다.
2. 기준 짝 n개와 뽑은 추가 짝 n개를 이어 붙인다(기준 짝이 앞). 길이 2n.
3. `order = rng.permutation(2n)`, `swap = rng.random(2n) < 0.5`.
4. batch 64로 나누고, `swap`인 짝은 (b, a)로 넣고 타깃 부호를 뒤집는다.

- `rng` = `np.random.default_rng(seed)` (원본과 같은 생성기). 호출 순서는 위 1 → 3이다.
- 타깃은 모두 같은 `target_scale`로 나눈다.
- m < n인 fit이 있으면 `size = m`으로 뽑는다(`DECISIONS.md`에 기록).
- 한 epoch의 step 수는 GNN3R2의 2배다. cosine T_max 300, patience 30, best_epoch 규칙은 그대로다.

**이 규칙의 이유:** 추가 짝은 기준 짝의 약 21배다. 전부 한 epoch에 넣으면 기준 짝(검증·test와 같은 종류)의 비중이 5 % 아래로 떨어지고 계산이 20배가 된다. 1 : 1로 섞으면 기준 짝의 비중을 지키면서 epoch마다 다른 추가 짝을 본다.

### 6-3. gate

| # | 검사 | 실패 시 |
|---|---|---|
| AP-3 | 최종 fit 5개의 `std_sha256` = GNN3R2 `cv/gnn3_fold<k>.json`의 `final[j].std_sha256` (같은 fold) | AP 중단 |
| AP-4 | 튜닝 fit의 `sy`(타깃 scale) = GNN3R2 같은 fold·같은 칸의 `tune[i].sy` (max \|차\| ≤ 1e-12) | AP 중단 |
| AP-5 | M-1 반대칭, 누출 검사, NaN 없음 | AP 중단 |

---

## 7. arm EQ — 방향까지 쓰는 원자 층 (`eq_model.py`)

### 7-1. 정의

- 학습 짝, 표준화, epoch 규칙 = GNN3R2 그대로(추가 짝 없음).
- `GNNPairModel`에서 **message-passing 층만** 바꾼다. 원자 embedding, 읽어내기(masked sum ‖ attention pool ‖ global 투영), 짝 머리, 반대칭 식은 그대로다.
- 그래프도 그대로다: 결합(edge type 1)과 형성 중 결합(edge type 2)으로만 메시지를 보낸다. 거리 cutoff 그래프는 쓰지 않는다(바꾸는 것을 하나로 유지).

### 7-2. 층 (PaiNN 방식; 원자 i의 상태 = 스칼라 s_i ∈ ℝ^W, 벡터 v_i ∈ ℝ^{W×3})

기호: x_i = 원자 좌표(Å, 토큰의 `pos`), d_ij = \|x_j − x_i\|, u_ij = (x_j − x_i) / (d_ij + 1e-12), A_ij = 결합 여부, e_ij = `Embedding(3, W)[type_ij] + MLP(RBF32(d_ij))` (GNN3와 같은 식, 층마다 따로).

시작: s⁰ = `SiLU(Linear(29 → W))(토큰)` (GNN3와 같음), v⁰ = 0.

**(1) 메시지**
- φ = `Linear(W, W) → SiLU → Linear(W, 3W)`, ω = `Linear(W, 3W)`
- x_ij = φ(s_j) ⊙ ω(e_ij) → 세 조각 (x^s, x^vv, x^vs), 각 W
- Δs_i = Σ_j A_ij x^s_ij
- Δv_i = Σ_j A_ij [ x^vv_ij ⊙ v_j + x^vs_ij ⊙ u_ij ]
- s ← s + Δs, v ← v + Δv

**(2) 갱신**
- U, V = `Linear(W, W, bias=False)` (벡터의 W축에 적용, xyz 성분마다 같은 가중치)
- n_i = sqrt(Σ_xyz (V v_i)² + 1e-8)
- a = `Linear(2W, W) → SiLU → Dropout(0.1) → Linear(W, 3W)` 에 [s_i ‖ n_i] 입력 → (a^vv, a^sv, a^ss)
- Δv_i = a^vv ⊙ (U v_i)
- Δs_i = a^sv ⊙ ⟨U v_i, V v_i⟩ + a^ss
- s ← LayerNorm(s + Δs), v ← v + Δv

**읽어내기:** 마지막 층의 스칼라 s만 쓴다. `r = [masked sum(s) ‖ attention pool(s) ‖ Linear(182 → W)(global)]`. 머리와 반대칭 식은 GNN3와 같다.

- LayerNorm은 PaiNN 원형에는 없고 GNN3 층에 있어서 스칼라에만 둔다(`DECISIONS.md`에 기록).
- 패딩 원자는 `atom_mask`로 가려 s, v 모두 0으로 둔다.
- **구현:** 메시지는 결합 목록(A의 0이 아닌 칸)에서 `index_add_`로 모은다. 조밀한 [r, N, N, W, 3] 텐서는 만들지 않는다(GPU 메모리).
- grid = L ∈ {4, 6} × W ∈ {64, 128} (같음). 칸마다 가중치 수를 unit json에 적는다.

### 7-3. gate

| # | 검사 | 실패 시 |
|---|---|---|
| EQ-1 | **회전·반사·이동 불변:** fit마다 test 짝 200개(seed = fit seed)에서, 반응마다 무작위 직교 행렬(가우스 행렬의 QR; 절반은 det = −1)과 무작위 이동(±10 Å)을 좌표에 적용한다. float64 예측의 변화 max ≤ 1e-6 kcal/mol | EQ 중단 |
| EQ-2 | **방향 정보가 실제로 쓰이는지:** 학습 전 모델(seed 20261019, 4×64)에서 한 반응의 말단 원자 하나를 결합 길이는 그대로 두고 결합 축에 수직으로 30° 돌린다(결합 길이는 모두 유지, 결합각만 변함). 반응 벡터 r의 변화 max ≥ 1e-6. 같은 조작에서 GNN3의 r은 변하지 않아야 한다(≤ 1e-6) | EQ 중단 |
| EQ-3 | 최종 fit의 `std_sha256` = GNN3R2 같은 fold 값 | EQ 중단 |
| EQ-4 | M-1 반대칭, 누출 검사, NaN 없음 | EQ 중단 |

EQ-1, EQ-2는 학습 전에 CPU에서도 한 번 돌린다(`train_unit.py --arm EQ --selftest`, R0 job에 붙인다).

---

## 8. arm LC — 학습 곡선 · R0 — 재현 검사

### 8-1. LC

- 모델·규칙 = GNN3R2 그대로. 분할만 4-2절의 것을 쓴다.
- unit 45개. 각 unit은 3절 규칙 전체(4칸 튜닝 + 5 seed)를 따른다.
- 100 % 점 = GNN3R2 CV 예측(다시 돌리지 않는다).

### 8-2. R0 — 복사한 학습 코드가 GNN3R2를 재현하는지 (다른 arm보다 먼저)

`train_unit.py --arm CTRL --fold 4` (기본 인자: `model_builder` 기본, `extra_pairs` 없음, 분할 = `T1__f4.json`).

| # | 검사 | 판정 |
|---|---|---|
| R0-1 | 고른 칸 = 6×64, best_epoch = 18 (`cv/gnn3_fold4.json`의 `chosen`) | 다르면 R0-3으로 판정 |
| R0-2 | test 예측 `yhat`과 `cv/gnn3_fold4.parquet`의 max \|차\| ≤ 1e-6 kcal/mol | 통과 → 진행 |
| R0-3 | R0-2가 실패했을 때: 4개 타깃의 fold 4 test MAE 차이가 모두 ≤ 0.005 kcal/mol | 통과 → 편차를 `DECISIONS.md`에 적고 진행. 실패 → **전체 중단** (사본이 원본과 다르게 동작) |

AP·EQ·LC array는 R0 job에 `--dependency=afterok`로 건다. R0가 exit 0이 아니면 뒤 작업은 시작하지 않는다.

---

## 9. Phase C·E — 모으기와 평가 (`collect.py`, `compare.py`, `env_d1fu2`, CPU)

### 9-1. 모으기 → `results/C_predictions.parquet`

- 모델 사전: `GNN3`(GNN3R2 CV 예측), `AP`, `EQ`, `LC25_r0` … `LC75_r2`(9개). 각 모델은 5개 fold를 이어 붙여 test 짝 8,175개를 갖는다.

| # | 검사 | 실패 시 |
|---|---|---|
| C-1 | 모델마다 짝 집합과 fold = GNN3 CV 예측과 같다(8,175) | 그 arm 중단 |
| C-2 | y = `gnn3.metrics.channel_truth(F_pairs_r.csv)` (≤ 1e-9) | 그 arm 중단 |
| C-3 | NaN 없음. unit이 비면 exit 2(학습 재제출) | — |
| E-0 | GNN3 예측을 `M.channel_truth` / `M.pair_sets` / `M.assemble` / `M.error_table`로 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (수치 열 ≤ 1e-12) | 전체 중단 |

### 9-2. AP, EQ의 주 비교 (확증, 사전 등록) → `results/E_primary.csv`

- 집합 P_main(6,978짝, 44 core), 위치 all, 타깃 4개.
- 값: MAE(GNN3), MAE(arm), d = MAE(arm) − MAE(GNN3).
- 검정: `M.bootstrap_mae_difference(err_arm, err_GNN3, core)` — core bootstrap 2,000번, seed 20261019. 95 % CI와 양측 p.
- 다중 비교: **arm마다** 타깃 4개에 Holm.
- **판정(타깃별):** d < 0이고 Holm p < 0.05 → "개선". d > 0이고 Holm p < 0.05 → "악화". 그 밖 → "차이 없음".
- **arm 판정:** barrier가 "개선"이고 나머지 세 채널에 "악화"가 없으면 "채택 후보". 그 밖은 "채택 안 함".

**보조 (설명용)** → `results/E_secondary.csv`
- test_all, P_main para, 위치별(p, m, o, direct), series별(R1, R2), anchor 짝
- 0 예측 MAE와 개선율(1 − MAE / MAE(0))
- 수축 기울기(P_main, y에 대한 yhat의 OLS 기울기, 타깃 4개)
- Pearson r, 부호 정확도(\|y\| ≥ 1), para 계열 top-1 / top-3 (`M.ranking_table`)
- 표 3종: `E_metrics.csv`(`M.error_table`), `E_rank.csv`, `E_breakdown.csv`
- 계산 비용: unit별 wall 시간, epoch당 초, 가중치 수

### 9-3. LC 판정 (사전 등록) → `results/E_lc.csv`, `results/E_lc_fit.json`

- 점: 비율 25 / 50 / 75 / 100 %. x = 학습 core 수의 fold 평균(및 학습 짝 수의 fold 평균). y = P_main MAE(타깃 4개). 25–75 %는 반복 3개의 평균과 최소·최대를 적는다.
- **기울기:** log MAE = α − β log(core 수)를 네 점(평균)에 최소제곱으로 맞춘다. β와 R²를 적는다.
- **마지막 구간:** 반복 r마다 d75_r = MAE(LC75_r) − MAE(GNN3)와 core bootstrap 95 % CI.
- **판정(barrier 기준, 나머지 타깃은 같은 표로 보고):**
  - "아직 내려가는 중" = 반복 3개 중 2개 이상에서 d75_r > 0이고 CI가 0을 포함하지 않는다.
  - "평평" = 그 밖.
- **외삽(참고값):** 맞춘 식으로 core 수 2배일 때의 MAE를 계산해 적는다. 표와 본문에 "외삽이며 측정값이 아님"이라고 쓴다.

---

## 10. Phase F·R — 그림, 보고, commit, push

### 10-1. 그림 (`figures.py`, matplotlib) → `results/figures/`

- PDF와 PNG(300 dpi), 그림마다 같은 이름의 CSV(그린 값).
- Arial(없으면 DejaVu Sans) 7 pt, 폭 89 mm 또는 183 mm. 이중 y축 없음. 글자는 검정·회색.
- 색은 모델에 고정한다: GNN3 `#eb6834`, AP `#2a78d6`, EQ `#009E73`, LC `#6b6b6b`. 계열이 2개 이상이면 범례를 둔다.

| 파일 | 내용 |
|---|---|
| `fig1_arms` | 타깃 4개 × (GNN3, AP, EQ)의 P_main MAE 막대, core bootstrap 95 % CI, 값 라벨 |
| `fig2_learning_curve` | 타깃 4개 small multiples. x = 학습 core 수(log), y = P_main MAE(log). 반복별 점, 평균선, 맞춘 직선, 0 예측 MAE 점선 |
| `fig3_parity` | P_main barrier ΔΔ: x = DFT, y = 예측. 세 패널(GNN3, AP, EQ), 축 공유, y = x선, ±1 kcal/mol 띠, MAE와 r |

저장한 PNG를 열어 라벨 겹침과 잘림을 직접 확인한다.

### 10-2. `results/RUN_REPORT_IMP3.md` (한국어, 표 위주, 짧은 문장)

1. 단계별 판정 표 (1, P, G, R0, AP, EQ, LC, C, E, F)
2. **주 비교 표** (9-2절): arm × 타깃 × MAE(GNN3), MAE(arm), d (95 % CI), Holm p, 판정. arm 판정 한 줄
3. **학습 곡선 표** (9-3절): 비율 × 타깃 MAE, β, d75, 판정, 외삽값
4. 보조 표: 0 예측 대비 개선율, 수축 기울기, r, 부호 정확도, top-1 / top-3, 위치별, anchor
5. 계산 비용 표
6. gate 값 전부 (P-2, AP-1 … AP-5, EQ-1 … EQ-4, R0-1 … R0-3, E-0)
7. `DECISIONS.md` 요약 (0-5절로 정한 것 전부)
8. 중단한 arm이 있으면 사유

**화합물 표기:** 개별 반응이나 치환기를 예로 들 때는 이름이 아니라 구조식 그림(RDKit, d1 SMILES, `results/figures/struct_*.png`)으로 보인다. 많으면 대표 하나만 보인다.

### 10-3. manifest · commit · push

- `results/imp3.json`: 모든 결과 파일·입력·코드의 sha256, 판, SLURM job id.
- commit 대상: `analysis/imp3/`(코드, `results/`, 그림), `docs/specs/IMP3.md`. `$IM` 아래 파일은 commit하지 않는다.
- commit 시점: (1) 지시서 + 코드 + S0 + Phase P 통과 + 사전 등록 — 학습 제출 전, (2) 결과 + 보고서 — 끝난 뒤.
- `git push -u origin imp3`. push한 HEAD를 보고서에 적어 다시 commit·push한다.

**여기서 멈춘다.** 삭제할 이전 판은 없다.

---

## 11. 중단 규칙 (묻지 않는다, 0-5절)

| 상황 | 행동 |
|---|---|
| 1절 시작 조건 실패, P-1 실패, R0-3 실패, E-0 실패 | **전체 중단.** 그때까지의 산출물과 사유를 `RUN_REPORT_IMP3.md`에 적어 commit·push하고 멈춘다 |
| P-3, P-4, AP-3 … AP-5 실패 | 원인을 찾아 고칠 수 있으면 고치고(`DECISIONS.md`) AP를 다시 돌린다. 못 고치면 **AP만 중단** |
| EQ-1 … EQ-4 실패 | 같은 방식. 못 고치면 **EQ만 중단** |
| P-5 … P-7 실패 | 같은 방식. 못 고치면 **LC만 중단** |
| GPU 메모리 부족(EQ) | 7-2절의 결합 목록 구현을 확인한다. 그래도 부족하면 예측 batch만 줄인다(학습 batch 64는 유지). 그래도 안 되면 그 칸의 오류를 기록하고 EQ 중단 |
| 48 h 벽에 걸린 job | 같은 명령으로 다시 제출(fit 단위 캐시, T-4). 중단 아님 |
| AP·EQ가 GNN3보다 나쁘거나 차이가 없음, LC가 평평함 | 중단 아님. 그대로 보고한다 |
| 지시서에 없는 선택 | 0-5절대로 정하고 기록한 뒤 진행 |

---

## 12. 계산 규모와 제출 (`jobs/submit_train.sh`, 로그인 노드에서 한 번 실행)

GNN3R2 실측: fold 하나(4칸 튜닝 + 5 seed) = RTX 3090에서 0.6–1.5 h.

| 묶음 | 내용 | 자원 | array | 예상 |
|---|---|---|---|---|
| prep | Phase P | `-p cpu1,cpu2 --cpus-per-task=4 --mem=32G`, `PYENV=espley` | 1 | 10분 |
| R0 | `--arm EQ --selftest` ::: `--arm CTRL --fold 4` | `-p gpu1 --gres=gpu:rtx3090:1 --cpus-per-task=4 --mem=32G` | 1 | 1 h |
| AP | `--arm AP --fold @I` | 같음 | 0-4 | fold당 2–4 h |
| EQ | `--arm EQ --fold @I` | 같음, `--mem=48G` | 0-4 | fold당 3–8 h |
| LC | `--arm LC --fold @I` (unit 9개를 차례로) | 같음 | 0-4 | fold당 4–8 h |
| collect → compare → figures ::: report | `afterok` 사슬 | CPU | 각 1 | 30분 |

**제출 순서**
1. `sbatch … s0_start.py ::: prep.py` (CPU). 끝나면 `P_report.json`을 확인한다.
2. `prereg.py`를 돌리고 commit 1을 한다(10-3절).
3. `bash jobs/submit_train.sh` — R0 1칸, 이어서 AP 5 + EQ 5 + LC 5칸을 `--dependency=afterok:<R0>`로, 이어서 collect·compare·report 3칸을 `--dependency=afterok:<AP>:<EQ>:<LC>`로 제출한다. 합계 19칸. 제출 전 `squeue` 수 + 19 ≤ 20을 확인한다.
4. 모든 `sbatch`에 `--kill-on-invalid-dep=yes`를 준다.
5. 한 arm을 중단하면(11절), 남은 arm의 unit으로 collect·compare·report를 다시 제출한다. `collect.py --arms AP,LC`처럼 arm 목록을 받게 만든다.
6. 사슬이 끝나면 commit 2와 push를 한다.

- GPU 파티션은 `sinfo -p gpu1 -o "%.9P %.6t %G"`로 RTX 3090이 있는지 확인한다. RTX 3090이 다른 파티션에 있으면 그 파티션을 쓴다. RTX 3090이 아닌 GPU는 쓰지 않는다.
