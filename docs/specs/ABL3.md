# ABL3 — 기준 없는 3출력 모델(B0)을 만들고 부품을 하나씩 바꿔 확인 — Claude Code 실행 지시서

> 이 판은 2026-11-30 초안(GNN3R2를 기준으로 한 판)을 대체한다. 바뀐 점: 기준 모델이 GNN3R2가 아니라 새 모델 **B0**다.

**저장소:** `origin/imp3` HEAD(`3303653` 또는 그 뒤)에서 새 브랜치 **`abl3`**를 만든다. 새 worktree는 `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-abl3`(이하 `$WT`)다.
**이 파일:** `docs/specs/ABL3.md`로 commit한다.
**새 코드:** `analysis/abl3/` · **결과:** `analysis/abl3/results/` · **scratch:** `$AB=/gpfs/tmp_cpu2/yeseo1ee/abl3`

**읽기만 하는 것**
- GNN3R2 결과: `analysis/gnn3r2/results/` (짝 표, 분할, CV 예측, 평가)
- IMP3 코드: `analysis/imp3/` (학습 코드 사본의 원본)
- ESPB 결과: `analysis/espb/results/P_reactions.csv` (반응별 채널 값)
- g2r 입력: `$G2R=/gpfs/tmp_cpu2/yeseo1ee/g2r`
- 코드: `gnn3/` 패키지

**기존 코드와 기존 결과는 고치지 않는다.** 필요한 코드는 `analysis/abl3/`로 복사한 뒤 3-3절 표에 적은 곳만 바꾼다.

**순서:** 1 시작 조건 → 2 브랜치·폴더 → P(짝 표, CPU) → G(사전 등록 commit) → R0(재현 검사, GPU) → 학습(B0 + arm 11개, GPU) → X(일관성 측정, GPU) → C(모으기) → E(평가) → F(그림) → R(보고·commit·push) → **멈춤**

---

## 0. 무엇을, 왜

### 0-1. 사용자 결정 (2026-11-30)

1. **기준 반응을 두지 않는다.** H · Ph · anchor 기준 짝 대신, 같은 계열 안의 모든 반응이 서로 짝이 되어 학습한다. 반응 8,594개를 모두 쓴다.
2. **출력은 3개**(strain, inter, solv)다. barrier는 세 출력의 합으로 낸다. 네 번째 출력과 항등식 벌점 L_id는 없앤다.
3. **loss는 B안:** 세 채널의 L1 + 합(= barrier)의 L1.
4. 이 모델(B0)을 기준으로 **ablation을 모두** 한다.

### 0-2. 목표

- **비유:** 새 표준 반응 조건(B0)을 먼저 정하고, 거기서 시약을 하나씩 빼거나 바꾼 대조 실험을 돌린다.
- **목적은 성능 향상이 아니다.** 각 부품이 필요한지, 더 단순하게 해도 되는지를 본다.

| 묶음 | arm | B0에서 바꾸는 것 하나 | 답하는 질문 |
|---|---|---|---|
| 기준 | **B0** | — (계열 안 모든 짝 + 3출력 + B안 loss + GNN3 구조) | — |
| 기준 | **B0S** | seed만 바꾼다(+1000) | 다시 학습하면 숫자가 얼마나 흔들리나 |
| S 구조 | **G** | 원자 정보를 뺀다. 전역 특성 182개만 쓴다 | 182개에 MLP만 써도 되나 |
| S 구조 | **A0G** | 결합을 따라 정보를 주고받는 층을 뺀다(0층) | message passing이 필요한가 |
| S 구조 | **A** | 전역 특성 182개를 뺀다 | 182개가 필요한가 |
| H 머리 | **NOFLIP** | 학습 때 짝 순서를 뒤집지 않는다 | 순서 뒤집기가 하는 일이 있나 |
| H 머리 | **PLAIN** | 반대칭 식을 뺀다. 뒤집기 없음 | 반대칭 구조가 필요한가 |
| H 머리 | **PLAINFLIP** | PLAIN + 순서 뒤집기 | 뒤집기만으로 반대칭을 배울 수 있나 |
| H 머리 | **DIFF** | 반응마다 점수를 내고 짝은 점수 차로 낸다. 뒤집기 없음 | 더 단순한 머리로 되나 |
| P 짝 | **REF** | 학습 짝: 예전처럼 기준 짝(H · Ph · anchor)만 | 모든 짝으로 바꾼 것이 손해인가 이득인가 |
| Y 출력 | **Y4** | 예전처럼 출력 4개 + L_id | 3출력으로 바꾼 것이 손해인가 |
| Y 출력 | **Y3** | loss에서 합(barrier) 항을 뺀다(A안) | barrier 항이 loss에 필요한가 |

- 참고 행: **GNN3R2**(이전 모델 = 기준 짝 + 4출력)의 CV 예측을 표에 함께 싣는다. 다시 학습하지 않는다.

### 0-3. 근거

- 부품을 하나씩 바꾸는 비교는 화학 저널의 반응성 ML 논문에서도 쓴다: Guan et al., *Chem. Sci.* 2021, 12, 2198 (doi:10.1039/D0SC04823B).
- 가능한 모든 짝을 만들어 차이를 학습하는 방식: Fralish et al., *J. Cheminform.* 2023, 15, 101 (doi:10.1186/s13321-023-00769-x).
- message passing: Gilmer et al., *Proc. ICML* 2017, PMLR 70, 1263 (PMLR은 DOI를 발급하지 않음; arXiv doi:10.48550/arXiv.1704.01212).
- 원자 표현을 그냥 더해 읽어내는 방식(A0G): Zaheer et al., *NeurIPS* 2017 (DOI 없음; arXiv doi:10.48550/arXiv.1703.06114).

### 0-4. 미리 확인한 사실 (지시서 작성 때 저장소에서 계산)

| 사실 | 값 |
|---|---|
| 반응 | 8,594개(core 50개). fold마다 학습 반응 + test 반응 = 8,594 |
| 계열(5-1절 키) | 182개. 크기 중앙값 58, 최대 81 |
| 계열 안 모든 짝(전체) | 277,374개 |
| test에 한 번도 들어가지 않는 반응 | 186개(항상 학습에만 있는 core 6개) |
| 라벨 항등식 | strain + inter + solv = barrier, 차 최대 0.096 kcal/mol |
| 순서 뒤집기 | `identity_penalty_loss`는 (b, a)와 부호를 바꾼 정답에 대해 (a, b)와 같은 값을 낸다. 반대칭 머리에서는 dropout 난수만 달라진다 |

- 짝이 많아져도 독립인 정보는 늘지 않는다. 반응 N개의 계열에서 독립인 차이는 N − 1개다. 그래서 통계는 계속 core 단위로 낸다.

### 0-5. 하지 않는 것

| 항목 | 이유 |
|---|---|
| 새 DFT · xTB 계산 | 필요 없다 |
| 두 가지 이상을 함께 바꾼 arm | 한 번에 하나만 바꾼다. 최종 조합은 이 결과를 본 뒤 따로 정한다 |
| grid · 최적화 규칙 변경 | GNN3R2와 같게 둔다(`gnn3/gnn3/constants.py`). G · A0G만 층 수가 없어 grid가 폭 2칸이다 |
| 골격(core) 전체를 한 묶음으로 하는 짝 | 위치 · 입체가 다른 반응까지 짝이 된다. 계열 안에서만 만든다 |
| core 분할 변경 | GNN3R2의 5-fold를 그대로 쓴다 |
| ESPB baseline 다시 학습 | 이 지시서 범위 밖이다. 최종 모델을 정한 뒤 따로 한다 |
| IMP3 코드 · 결과 수정, 이전 결과 삭제 | IMP3는 사전 등록된 실험이다 |

### 0-6. 분기 규칙

**이 지시서에 정해지지 않은 선택이 나오면 묻지 않는다. 추천하는 쪽으로 정하고 진행한다.**

1. 정한 내용은 그때마다 `results/DECISIONS.md`에 한 줄씩 적는다: 상황 / 선택지 / 고른 것 / 이유.
2. 우선순위: (a) arm 사이 비교가 공정한 쪽, (b) test 점수를 보지 않고 정할 수 있는 쪽, (c) 계산이 적은 쪽.
3. 버그를 찾으면 고치고, 무엇을 왜 고쳤는지 적은 뒤 계속한다.
4. 11절의 "arm 중단" 상황에서는 **그 arm만 중단**한다. B0가 중단되면 전체 중단이다.
5. 다음 두 가지는 어떤 경우에도 하지 않는다: **test 점수를 보고 grid · 규칙 · 모델을 바꾸는 것**, **기존 코드와 기존 결과 파일을 고치거나 지우는 것**.

### 0-7. HPC 규칙

저장소 `CLAUDE.md`와 `docs/specs/IMP3.md` 0-6절을 그대로 따른다.
- 모든 계산은 `sbatch`, `--time=48:00:00`. 로그인 노드에서는 one-shot 제출, git, `squeue`, `scancel`, `sinfo`만 한다.
- MaxSubmit 20, MaxJobs 10. array 원소 하나가 한 칸이다. 제출 전에 `squeue -u $USER -h | wc -l`을 확인한다.
- 로그인 노드에 남는 프로세스는 쓰지 않는다. 의존성 사슬과 array만 쓴다.
- 모든 작업은 멱등이고 출력은 원자적으로 쓴다. `/gpfs` 아래 scratch 파일은 commit하지 않는다.
- GPU는 **RTX 3090만** 쓴다(`-p gpu1 --gres=gpu:rtx3090:1`).
- IMP3 job이 `squeue`에 남아 있으면 칸 수를 넘지 않게 한 번에 내는 array 수를 줄인다. IMP3 job은 건드리지 않는다.

---

## 1. 시작 조건 → `results/S0_start.json`

하나라도 다르면 11절 "전체 중단"이다.

| # | 조건 |
|---|---|
| 1-1 | `origin/imp3` = `3303653` 또는 그 뒤. `analysis/imp3/results/R0_check.json`의 R0-1, R0-2가 ok |
| 1-2 | `analysis/gnn3r2/results/` sha256: `F_pairs_r.csv` `9d75fae8b7ba39ab7d83112342a7ddd299017ad7eb3b05f97a4409deec4f3455`, `S_folds_r.csv` `0f0895611d42c276bcf28e0346027aac33c7c0c8454b4e64a4366e7cd7ce278a`, `S_splits_r.json` `8b660f9fb8f3e3d794b166d18c0e93bce50a1c3ae93f0f4de3fe57fbfc260ef5`, `eval/metrics.csv` `9d176e94eac49bc12912ffa2c3f1d27f2d61352bce7a159e3727dacabbe30cc1` |
| 1-3 | split 파일과 GNN3 CV 예측의 sha256 = `docs/specs/IMP3.md` 1-3 · 1-4절의 값 |
| 1-4 | `$G2R/lf/X182_lf.parquet` sha256 = `66c40316319870214e4773b5a838af380d90220f1318536d5b6ac7524955754d` |
| 1-5 | `gnn3` 패키지 sha256: `model.py` `5a3fe1ffdeeec9e72e9b11a745e27fcf3d82a9fc7b025adc926c5140d11bc8c6`, `training.py` `bbd6e6c050eb6039ac00350af258051db204368a6c428dcca1e2c6029bb61a76`, `data.py` `d21d4e3a7b17a051e955262266adcfab5bb01227d8a080b85eb325f8bf5477b6`, `constants.py` `e0695828054e8566c860701687d4697ef7f4619b74329a90927ef30cb0a4c175`, `metrics.py` `86bb77c685255f1da07bc99dee33cfd79902c499f647ade31d041d04644a6d88` |
| 1-6 | `analysis/espb/results/P_reactions.csv` sha256 = `085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e`. `rxn_id` 집합 = `F_pairs_r.csv`의 반응(a_rxn ∪ b_rxn) 8,594개. 모든 행에서 \|strain + inter + solv − barrier\| ≤ 0.12 |
| 1-7 | 환경: `env_d1fu2`(torch 2.2.1+cu118)에서 `gnn3`가 import된다. `env_espley`에 sklearn 1.3.1이 있다. 판을 기록한다 |
| 1-8 | `$AB`가 없거나 비어 있다. 디스크 여유 60 GB 이상 |

- IMP3 사본 원본의 sha256은 값을 고정하지 않고, 복사 시점의 값을 `results/COPY.json`에 적는다.

---

## 2. 브랜치 · 폴더

```
cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction        # 주 저장소 (실제 경로 확인)
git fetch origin imp3:refs/remotes/origin/imp3
git worktree add -b abl3 /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-abl3 origin/imp3
sbatch -p cpu1,cpu2 --time=48:00:00 --wrap "mkdir -p $AB/logs $AB/P $AB/units $AB/X"
```

### 2-1. 새 폴더 `analysis/abl3/`

| 파일 | 내용 | 환경 |
|---|---|---|
| `ab_common.py` | 경로, 상수, arm 표(7-3절), 원자적 쓰기. `analysis/imp3/im_common.py`의 사본에서 경로와 상수만 바꾼다 | 표준 라이브러리 |
| `s0_start.py` | 1절 | reactot |
| `prep.py` | Phase P (5절) | env_espley |
| `prereg.py` | Phase G (6절). `analysis/imp3/prereg.py`의 사본 | reactot |
| `ab_training.py` | `analysis/imp3/im_training.py`의 사본 + 3-3절 변경 | env_d1fu2 |
| `ab_models.py` | 모델 (4절) | env_d1fu2 |
| `train_unit.py` | 학습 실행기: `--arm <이름> --fold k`, `--fold-from-array`, `--smoke`, `--selftest`, `--replace-stale` | env_d1fu2, GPU |
| `consistency.py` | Phase X (8절) | env_d1fu2, GPU |
| `collect.py`, `compare.py`, `figures.py`, `report.py` | Phase C · E · F · R. IMP3의 같은 이름 파일을 복사해 9 · 10절에 맞게 고친다 | env_d1fu2 / reactot |
| `jobs/` | `analysis/imp3/jobs/`의 `run.slurm`, `py.slurm`, `env.sh` 사본. scratch 변수(`ABL3_SCRATCH`, 기본 `$AB`)와 로그 경로만 바꾼다. `submit_train.sh`는 12절 | — |

- 원본과 사본의 diff를 `results/COPY_DIFF.patch`에, 원본 sha256을 `results/COPY.json`에 기록한다.

---

## 3. 학습 규칙

### 3-1. GNN3R2와 같게 두는 것

| 항목 | 값 |
|---|---|
| 입력 | g2r 원자 토큰(29) + 전역 특성 182 (`gr_common.dataset()`과 같은 인자의 `PairDataset`) |
| 분할 | GNN3R2 core 5-fold(`results/splits/T1__f<k>.json`). 이 파일의 짝 목록은 **어느 반응이 학습 · 검증 · test인지 읽는 데만** 쓴다 |
| 최적화 | AdamW lr 1e-3, weight decay 1e-4, cosine T_max 300, dropout 0.1, batch 64짝 |
| 튜닝 | grid L ∈ {4, 6} × W ∈ {64, 128}. inner 학습 반응으로 학습, inner 검증 반응으로 early stopping(patience 30). 동률이면 grid 앞 칸. 발산한 칸은 IMP3 DEC-18 규칙 |
| 최종 | 고른 칸을 fold 학습 반응 전체로 best_epoch만큼 학습. seed 5개(`K.FINAL_SEEDS`). test 예측 = 5개 평균 |
| 특징 표준화 | 그 fit의 학습 반응에서 계산 |

### 3-2. B0에서 새로 정하는 것

| 항목 | 값 |
|---|---|
| 학습 짝 | 그 fit의 학습 반응으로 만든 계열 안 모든 짝(pool, 5-2절) |
| epoch | pool에서 **학습 반응 수만큼**의 짝을 새로 뽑는다(5-3절). REF arm과 step 수가 거의 같아진다 |
| 타깃 | 표준화한 4열: strain, inter, solv, 그리고 합(= barrier) |
| 타깃 scale | 그 fit의 pool 전체에서 열마다 표준편차(ddof 0, 평균은 빼지 않음) |
| 출력 | 3개. 네 번째 열은 세 출력의 합으로 만든다(4-4절) |
| loss | `mean |f − y|` over 4열. `gnn3.training.identity_penalty_loss`를 그대로 쓴다. 네 번째 열이 합이므로 벌점 항은 정확히 0이다 |
| 검증 짝 | inner 검증 반응으로 만든 계열 안 모든 짝(V_fam). 지표 = 4열 표준화 MAE의 평균 |
| 순서 뒤집기 | 있음(GNN3R2와 같음). NOFLIP이 뺀다 |

### 3-3. `ab_training.py`에서 바꿀 곳 (이 밖은 `im_training.py` 그대로)

| # | 바꾸는 내용 |
|---|---|
| U-1 | `train_one_fit`에 `loss_fn`(기본 `identity_penalty_loss`) 인자를 더한다 |
| U-2 | `train_one_fit`에 `swap`(기본 True) 인자를 더한다. False면 `rng.permutation`과 `rng.random`을 같은 순서로 호출하되, 뽑은 값을 쓰지 않고 모든 짝을 표에 적힌 방향 그대로 넣는다 |
| U-3 | `run_unit`에 `require_antisymmetry`(기본 True) 인자를 더한다. False면 검사 값만 기록하고 실패로 보지 않는다(PLAIN, PLAINFLIP) |
| U-4 | 모델을 만든 직후, 모델에 `set_target_scale` 메서드가 있으면 `model.set_target_scale(target_scale)`을 부른다 |
| U-5 | `train_one_fit`에 `pair_pool`(기본 None; `(rows_a, rows_b, targets_kcal)`) 인자를, `run_unit`에 `pool_builder`(기본 None) 인자를 더한다. 주어지면 5-3절의 epoch 규칙을 쓰고, **타깃 scale을 pool에서 계산한 값으로 바꾼다** |
| U-6 | `train_one_fit`에 `validation_pool`(기본 None) 인자를 더한다. 주어지면 `validation_pairs` 대신 이 짝들로 검증 지표를 낸다. `run_unit`은 `test_pool`도 받아 최종 fit의 test 예측을 이 짝들로 낸다 |
| U-7 | 빠른 예측 `predict_pairs_fast`: 반응 벡터를 반응마다 한 번만 계산하고(반응 256개씩), 머리만 짝마다 돌린다. 모델은 `encode_reactions(batch)`와 `pair_output(vec_a, vec_b)`를 제공한다(4절). pool을 쓰는 검증 · test 예측 · Phase X는 모두 이것을 쓴다 |
| U-8 | 누출 검사(pool용): 특징 통계와 타깃 scale을 학습 반응 · 학습 pool에서 다시 계산한 값과 같다. 검증 · test 반응이 학습 반응에 없다. pool의 반응 ⊆ 학습 반응 |
| U-9 | 지문: `CODE_VERSION = "abl3-2"`. `UnitSettings`에 `swap`, `head`, `outputs`, `loss`, `pairs`, `pool_sha256`, seed 묶음을 더한다. `CODE_FILES`는 모든 arm에 `("ab_training.py", "ab_models.py")` |

- 새 인자가 모두 기본값이면 연산 순서와 난수 호출이 `im_training.py`와 정확히 같아야 한다(R0가 확인).
- unit 출력(`<이름>.parquet`)은 긴 형식이다: `a_rxn, b_rxn, fold, arm, target, y, yhat, yhat_seed_sd`. 짝은 pool 방향(5-2절) 그대로다.

---

## 4. 모델 (`ab_models.py`)

기호: W = 폭, r = 반응 벡터. 인코더는 `gnn3.model.GNNPairModel`의 것을 쓴다.
- r = [원자 상태의 합 ‖ attention pool ‖ `Linear(182 → W)`(전역 특성)] (폭 3W)
- 머리 h = `make_mlp(6W, 2W, n_out, dropout, n_hidden_layers=2)`
- 반대칭 식 f(a, b) = ½ [h(r_a, r_b) − h(r_b, r_a)]

모든 builder는 `(cell, token_width, n_global, n_outputs, dropout)`을 받는다. unit json에 가중치 수를 적는다.

### 4-1. 출력 묶음 `SumBarrier` (B0를 포함해, Y4를 뺀 모든 arm)

- 안쪽 모델의 출력 o = (strain, inter, solv), 표준화 단위, `n_outputs = 3`.
- buffer `target_scale` [4] (kcal/mol). `set_target_scale`이 채운다(U-4).
- 네 번째 열 = Σ_c (o_c · s_c) / s_4. 출력은 [짝 수, 4]다.
- 예측 표의 barrier는 세 채널의 합과 정확히 같다. 선형 결합이므로 안쪽 모델의 반대칭이 그대로 성립한다.

### 4-2. arm별 안쪽 모델

| arm | 안쪽 모델 | grid |
|---|---|---|
| B0, B0S, NOFLIP, REF, Y3 | `GNNPairModel(n_outputs=3)` | 4칸 |
| G | r = `Linear(182 → W)`(전역 특성)만 (폭 W). 머리 = `make_mlp(2W, 2W, 3, dropout, n_hidden_layers=2)`. 반대칭 식 같음. 원자 토큰과 좌표는 쓰지 않는다 | W ∈ {64, 128} (칸은 `dict(n_layers=0, width=W)`) |
| A0G | `GNNPairModel(n_layers=0, n_outputs=3)`. 원자 embedding 뒤 바로 합과 attention pool | W ∈ {64, 128} |
| A | `GNNPairModel(n_global=0, n_outputs=3)`. r = [합 ‖ attention pool] (폭 2W) | 4칸 |
| PLAIN, PLAINFLIP | `GNNPairModel`을 상속해 출력만 f(a, b) = h(r_a, r_b)로 바꾼다. 크기는 B0와 같다 | 4칸 |
| DIFF | 인코더는 B0와 같다. f(a, b) = g(r_a) − g(r_b), g = `make_mlp(3W, 2W, 3, dropout, n_hidden_layers=2)` | 4칸 |
| Y4 | `GNNPairModel(n_outputs=4)`. `SumBarrier`로 감싸지 않는다(GNN3R2와 같은 모델) | 4칸 |

### 4-3. loss

| arm | loss |
|---|---|
| Y3 | `mean |f[:, :3] − y[:, :3]|` (세 채널만) |
| Y4 | `identity_penalty_loss` 그대로. 출력이 4개라 벌점 항 L_id(λ = 0.1)가 살아 있다 |
| 그 밖 | `identity_penalty_loss` 그대로(벌점 항 0, 4열 L1) |

- 모든 arm의 early stopping 지표는 4열 표준화 MAE의 평균이다. 칸을 고르는 기준을 같게 두기 위해서다.

---

## 5. Phase P — 계열 안 모든 짝 (`prep.py`, `env_espley`, CPU) → `results/P_report.json`

### 5-1. 계열

- 계열 키 = `F_pairs_r.csv`의 일곱 열 `(dipole, skeleton, series, cfg, orient, face, c3)` (= `gr_common.F`). 위치(`pos`)와 기준 반응은 키에 없다.
- 짝 표의 각 행에서 a_rxn, b_rxn을 그 행의 계열에 넣는다. 짝 표는 **계열의 구성원 목록으로만** 쓴다.
- 한 계열에는 치환기를 직접 단 반응, 아릴 고리에 단 반응, H 반응, Ph 반응이 함께 들어간다.

### 5-2. fold k의 pool

1. 반응 집합: 학습 반응 = `T1__f<k>.json`의 `train` 짝에 나오는 반응. test 반응 = `test` 짝에 나오는 반응.
2. 계열마다 그 집합에 든 반응을 `rxn_id` 오름차순으로 놓고, 모든 두 반응 조합 (a, b), a < b를 만든다.
3. 계열을 모두 합쳐 중복을 없앤다(한 반응이 두 계열에 드는 경우가 33개 있다).
4. 타깃(4개) = `P_reactions.csv`의 값(a) − 값(b), 열 `strain, inter, solv, barrier`.
- **출력:** `$AB/P/fam_train_f<k>.parquet`, `$AB/P/fam_test_f<k>.parquet` (열: a_rxn, b_rxn, core, strain, inter, solv, barrier, ref_pair_id, ref_sign, in_P_main). 행은 (a_rxn, b_rxn) 오름차순.
  - `ref_pair_id` = 그 조합이 `F_pairs_r.csv`의 짝과 같으면 그 pair_id, 아니면 빈칸. `ref_sign` = 짝 표의 방향이 pool 방향과 같으면 +1, 반대면 −1. `in_P_main`은 `S_folds_r.csv`에서 가져온다.
- **fit의 pool:** 표에서 두 반응이 모두 그 fit의 학습 반응인 행. **V_fam:** 두 반응이 모두 inner 검증 반응인 행. 계열은 core 안에 있고 inner 분할은 core 단위이므로 섞이는 행은 없다(P-5).

### 5-3. epoch 규칙 (U-5)

그 fit의 학습 반응 N개, pool m개일 때 매 epoch:
1. `pick = rng.choice(m, size=min(N, m), replace=False)`
2. `order = rng.permutation(len(pick))`, `swap = rng.random(len(pick)) < 0.5` (U-2에 따라 쓰거나 버린다)
3. batch 64로 나눈다. 타깃은 그 fit의 타깃 scale로 나눈다.

### 5-4. gate

| # | 검사 | 실패 시 |
|---|---|---|
| P-1 | fold별 학습 반응 수 = {0: 6,856, 1: 6,847, 2: 7,142, 3: 7,216, 4: 6,501}, test 반응 수 = {0: 1,738, 1: 1,747, 2: 1,452, 3: 1,378, 4: 2,093}. 둘은 서로소이고 합집합은 8,594개 | 전체 중단 |
| P-2 | 학습 pool 행 수 = {0: 225,283, 1: 215,965, 2: 228,770, 3: 229,154, 4: 212,243}. test pool 행 수 = {0: 52,091, 1: 61,409, 2: 48,604, 3: 48,220, 4: 65,131} | 규칙이 5-2절과 같은지 다시 확인한다. 같으면 실제 값을 `DECISIONS.md`에 적고 진행 |
| P-3 | test pool에 `ref_pair_id`가 있는 행 수 = fold의 test 짝 수 {0: 1,682, 1: 1,705, 2: 1,414, 3: 1,344, 4: 2,030}. 그 가운데 `in_P_main` = {0: 1,415, 1: 1,399, 2: 1,243, 3: 1,308, 4: 1,613} | 전체 중단 |
| P-4 | `ref_pair_id`가 있는 모든 행에서 타깃 × `ref_sign` = `gnn3.metrics.channel_truth(F_pairs_r.csv)` (max \|차\| ≤ 1e-9) | 전체 중단 |
| P-5 | 학습 pool의 모든 행은 두 반응이 같은 core다. inner 학습 반응과 inner 검증 반응에 걸친 행이 없다. a ≠ b, 중복 행 없음 | 전체 중단 |

---

## 6. Phase G — 사전 등록 (`prereg.py`) → `results/PREREG_ABL3.md`, `results/prereg_abl3.json`

학습을 하나라도 제출하기 **전에** commit한다. `train_unit.py`는 IMP3와 같은 gate(등록 파일이 HEAD에 있고 sha256이 현재 파일과 같음)를 통과해야 돈다.

등록할 내용: 0-1 · 0-2 · 0-5절, 3절 규칙과 U-1 … U-9, 4절 모델, 5절 pool 규칙, 8절 측정 정의, 9-2절 판정 규칙, 9-3절 해석 표.

사전 등록 전에 `train_unit.py --smoke`(2 epoch, 1칸, seed 2개, `$AB/smoke`에만 씀)로 모든 arm을 한 번 돌려 본다. smoke 결과는 어떤 판정에도 쓰지 않는다.

---

## 7. R0와 학습

### 7-1. R0 — 사본이 GNN3R2를 재현하는지 (다른 arm보다 먼저)

`train_unit.py --arm CTRL --fold 4` (새 인자 모두 기본값 = 기준 짝 + 4출력 + 원래 모델).

| # | 검사 | 판정 |
|---|---|---|
| R0-1 | 고른 칸 = 6×64, best_epoch = 18 | 다르면 R0-3으로 판정 |
| R0-2 | test 예측과 `analysis/gnn3r2/results/cv/gnn3_fold4.parquet`의 max \|차\| ≤ 1e-6 kcal/mol | 통과 → 진행 |
| R0-3 | R0-2 실패 시: 4개 타깃의 fold 4 test MAE 차이가 모두 ≤ 0.005 kcal/mol | 통과 → 편차를 적고 진행. 실패 → **전체 중단** |

### 7-2. 학습 전 자체 검사 (`train_unit.py --selftest`, CPU float64, R0 job에 붙인다) → `results/C_selftest.json`

| # | 검사 |
|---|---|
| C-1 | PLAIN · PLAINFLIP을 뺀 모든 arm의 학습 전 모델: 무작위 짝 200개에서 \|f(a,b) + f(b,a)\| ≤ 1e-9, \|f(a,a)\| ≤ 1e-9 |
| C-2 | DIFF: 무작위 세 반응 200조에서 \|f(a,c) − f(a,b) − f(b,c)\| ≤ 1e-9 |
| C-3 | `SumBarrier`: 네 번째 열 × s_4 = 앞 세 열 × 각 scale의 합(≤ 1e-9). `set_target_scale` 전에는 forward가 오류를 낸다 |
| C-4 | G: 원자 토큰과 좌표를 무작위로 바꿔도 출력이 같다. A: 전역 특성을 바꿔도 출력이 같다. A0G: `edge_types`를 모두 0으로 바꿔도 출력이 같다 |
| C-5 | U-2: `swap=False`일 때 batch의 짝 순서가 `swap=True`일 때와 같고, 뒤집힌 짝이 없다 |
| C-6 | PLAIN: 학습 전 모델에서 \|f(a,b) + f(b,a)\| ≥ 1e-6 (반대칭 식이 정말 빠졌는지) |
| C-7 | U-7: 모든 arm에서 `predict_pairs_fast`의 출력 = `model(batch, index_a, index_b)`의 출력(eval 모드, 무작위 짝 500개, ≤ 1e-9) |
| C-8 | U-5: 타깃 scale = pool 타깃의 열별 표준편차(ddof 0, 평균을 빼지 않음)를 따로 계산한 값(≤ 1e-12) |

실패하면 고치고(0-6절) 다시 돌린다. 못 고치면 그 arm만 중단한다.

### 7-3. arm별 설정

| arm | 안쪽 모델 | 출력 묶음 | grid | swap | 반대칭 검사 | loss | 학습 짝 | seed |
|---|---|---|---|---|---|---|---|---|
| CTRL (R0) | 원래 `build_model` | 없음(4출력) | 4칸 | True | 필수 | 기준 | 기준 짝(원래 경로) | 기준 |
| **B0** | GNN | SumBarrier | 4칸 | True | 필수 | 4열 L1 | pool | 기준 |
| B0S | GNN | SumBarrier | 4칸 | True | 필수 | 4열 L1 | pool | 튜닝 `K.BASE_SEED + 1000`, 최종 `+ 1000 … + 1004` |
| G | 4-2 | SumBarrier | 2칸 | True | 필수 | 4열 L1 | pool | 기준 |
| A0G | 4-2 | SumBarrier | 2칸 | True | 필수 | 4열 L1 | pool | 기준 |
| A | 4-2 | SumBarrier | 4칸 | True | 필수 | 4열 L1 | pool | 기준 |
| NOFLIP | GNN | SumBarrier | 4칸 | False | 필수 | 4열 L1 | pool | 기준 |
| PLAIN | 4-2 | SumBarrier | 4칸 | False | 기록만 | 4열 L1 | pool | 기준 |
| PLAINFLIP | 4-2 | SumBarrier | 4칸 | True | 기록만 | 4열 L1 | pool | 기준 |
| DIFF | 4-2 | SumBarrier | 4칸 | False | 필수 | 4열 L1 | pool | 기준 |
| REF | GNN | SumBarrier | 4칸 | True | 필수 | 4열 L1 | 기준 짝만 | 기준 |
| Y4 | GNN(4출력) | 없음 | 4칸 | True | 필수 | 4열 L1 + L_id | pool | 기준 |
| Y3 | GNN | SumBarrier | 4칸 | True | 필수 | 세 채널 L1 | pool | 기준 |

- **REF:** 매 epoch 그 fit의 기준 짝(split 파일의 짝 목록)을 `iterate_training_batches`로 한 번씩 돈다. 타깃 scale은 그 기준 짝에서 계산한다(GNN3R2 방식). 검증(V_fam)과 test 예측은 다른 arm과 같다.
- unit: (B0 + arm 11개) × fold 0–4 = 60개, 이름 `<ARM>__f<k>`. R0 전용 `CTRL__f4` 1개.
- 모든 unit의 test 예측은 `fam_test_f<k>.parquet`의 모든 짝이다(U-6).

### 7-4. 학습 gate (unit마다, `$AB/units/<이름>.gates.json`)

| # | 검사 | 실패 시 |
|---|---|---|
| A-1 | 누출 검사 U-8(REF는 원래 `check_no_leak`), NaN 없음 | 그 arm 중단 |
| A-2 | 반대칭 M-1(검사가 "필수"인 arm; test pool에서 뽑은 200짝) | 그 arm 중단 |
| A-3 | `SumBarrier` arm: test 예측에서 \|barrier − (strain + inter + solv)\| ≤ 1e-4 kcal/mol | 그 arm 중단 |
| A-4 | test 예측 행 수 = P-2의 test pool 행 수 × 4 | 그 arm 중단 |

---

## 8. Phase X — 일관성 측정 (`consistency.py`, GPU) → `$AB/X/`, `results/X_report.json`

B0와 arm 11개에 대해, 각 fold의 최종 네트워크 5개 평균으로 test 반응에서 잰다(`predict_pairs_fast`).

| # | 측정 | 정의 |
|---|---|---|
| X-1 | 반대칭 위반 | test pool의 모든 짝에서 \|f(a,b) + f(b,a)\|, test 반응마다 \|f(a,a)\|. 평균 · 95번째 백분위수 · 최대 (kcal/mol) |
| X-2 | 이행성 위반 | 같은 계열의 test 반응 셋 x < y < z에 대해 v = \|f(x,z) − f(x,y) − f(y,z)\|. fold마다 무작위 20,000조(seed 20261130 + k; 모자라면 전부). 평균 · 95번째 백분위수 |

- X-1은 PLAIN · PLAINFLIP을 뺀 arm에서 0이어야 한다(≤ 1e-4). X-2는 DIFF에서 0이어야 한다(≤ 1e-4). 아니면 구현 오류다.

---

## 9. Phase C · E — 모으기와 평가 (`collect.py`, `compare.py`)

### 9-1. 모으기

- `results/C_fam.parquet`: 모든 unit의 test pool 예측(짝 275,455개 × 타깃 4 × 모델).
- `results/C_ref.parquet`: 그 가운데 `ref_pair_id`가 있는 8,175짝을 `gnn3`의 `PREDICTION_COLUMNS` 형식으로 바꾼 것. `yhat`과 `y`에 `ref_sign`을 곱해 짝 표의 방향(a = 치환 반응, b = 기준 반응)으로 돌린다. 여기에 `GNN3R2`(CV 예측 그대로)를 모델로 더한다.

| # | 검사 | 실패 시 |
|---|---|---|
| C-1 | 모델마다 `C_ref`의 짝 집합과 fold = GNN3R2 CV 예측과 같다(8,175) | 그 arm 중단 |
| C-2 | `C_ref`의 y = `gnn3.metrics.channel_truth(F_pairs_r.csv)` (≤ 1e-9) | 전체 중단 |
| C-3 | NaN 없음 | 그 arm 중단 |
| E-0 | GNN3R2를 다시 채점한 표 = `analysis/gnn3r2/results/eval/metrics.csv` (≤ 1e-12) | 전체 중단 |

### 9-2. 주 비교 (사전 등록) → `results/E_primary.csv`

- **집합 P_main**(H 기준 짝 6,978개, 44 core), 위치 all, 타깃 4개. 모델은 기준이 없지만, 평가는 화학에서 읽는 값인 "H 대비 치환기 효과"로 한다. 이전 결과(GNN3R2, ESPB)와도 같은 집합이다.
- d = MAE(arm) − MAE(B0). `M.bootstrap_mae_difference`(core bootstrap 2,000번, seed 20261019)로 95 % CI와 양측 p.
- 상대 차 r = d / MAE(B0). CI는 같은 재추출에서 (MAE_arm* − MAE_B0*) / MAE_B0*로 구한다.
- 다중 비교: arm마다 타깃 4개에 Holm.
- **타깃 판정:** d > 0이고 Holm p < 0.05 → "B0가 낫다". d < 0이고 Holm p < 0.05 → "arm이 낫다". 그 밖 → "차이 없음".
- **arm 판정:** 타깃 4개 모두에서 r의 95 % 상한 ≤ +5 % → "**동등**"(B0를 이 arm으로 바꿔도 된다). 그 밖 → "**B0가 필요**".
- **흔들림 확인:** B0S의 \|r\| 95 % 구간이 어느 타깃에서든 ±5 %를 벗어나면, 보고서 맨 앞에 "seed만 바꿔도 5 % 넘게 흔들린다"고 적고 arm 판정을 "판정 보류"로 함께 표시한다.

### 9-3. 해석 표 (사전 등록; 결과를 대입해 보고서에 쓴다)

| arm 판정 | 결론 문장 |
|---|---|
| G "동등" | 원자 수준 입력과 GNN 없이 전역 특성 182개로 충분하다 |
| G "B0가 필요", A0G "동등" | 원자 정보는 필요하지만 message passing은 필요 없다 |
| A0G "B0가 필요" | message passing이 필요하다 |
| A "동등" | 전역 특성 182개 없이 원자 입력만으로 충분하다 |
| NOFLIP "동등" | 순서 뒤집기는 뺄 수 있다 |
| PLAIN "B0가 필요" | 반대칭을 지키는 구조가 필요하다 |
| PLAIN "B0가 필요", PLAINFLIP "동등" | 반대칭은 구조 대신 뒤집기로도 얻을 수 있다 |
| DIFF "동등" | 점수 차 머리로 바꿀 수 있다 |
| REF "동등" | 기준 짝만으로 학습한 것과 모든 짝으로 학습한 것이 같다. 모든 짝은 단순화의 이유로만 택한다 |
| REF에서 "arm이 낫다"가 있음 | 모든 짝 학습이 H 대비 정확도를 떨어뜨린다. 그 크기를 적는다 |
| Y4 "동등" | 3출력으로 바꿔도 손해가 없다 |
| Y3 "동등" | loss의 합(barrier) 항도 뺄 수 있다(A안) |
| Y3 "B0가 필요" | loss에 합(barrier) 항이 필요하다(B안 유지) |

### 9-4. 보조 (설명용) → `results/E_secondary.csv`

- **계열 전체 짝(T_fam):** `C_fam`의 모든 짝에서 타깃별 MAE와 B0 대비 차(core bootstrap). 큰 계열이 짝 수로 더 무겁게 들어간다는 점을 표 아래에 적는다
- test_all, P_main para, 위치별(p, m, o, direct), series별(R1, R2), anchor 짝
- 0 예측 MAE와 개선율, 수축 기울기, Pearson r, 부호 정확도(\|y\| ≥ 1), para 계열 top-1 / top-3
- GNN3R2 행(참고): P_main MAE와 B0 대비 차. 판정은 붙이지 않는다
- 8절 X-1 · X-2
- 계산 비용: unit별 wall 시간, epoch당 초, 가중치 수

---

## 10. Phase F · R — 그림, 보고, commit, push

### 10-1. 그림 (`figures.py`) → `results/figures/`

PDF와 PNG(300 dpi), 그림마다 같은 이름의 CSV. Arial(없으면 DejaVu Sans) 7 pt, 폭 89 mm 또는 183 mm. 이중 y축 없음. 색은 묶음에 고정한다.

| 파일 | 내용 |
|---|---|
| `fig1_ablation` | 타깃 4개 small multiples. arm마다 상대 차 r과 95 % CI(가로 막대). 0 % 실선, +5 % 점선. B0S와 GNN3R2 행 포함 |
| `fig2_structure` | S 묶음: x = 가중치 수(log), y = P_main MAE. G, A0G, A, B0. 타깃 4개 |
| `fig3_consistency` | arm마다 X-1 반대칭 위반과 X-2 이행성 위반(평균, log 축) |

저장한 PNG를 열어 라벨 겹침과 잘림을 확인한다.

### 10-2. `results/RUN_REPORT_ABL3.md` (한국어, 표 위주, 짧은 문장)

1. 단계별 판정 표
2. **B0 성능:** P_main(all, para)과 T_fam의 MAE · r, GNN3R2와 나란히
3. **주 비교 표:** arm × 타깃 × MAE(B0), MAE(arm), d (95 % CI), r (95 % CI), Holm p, 타깃 판정. arm 판정
4. **해석:** 9-3절 표에 대입한 결론 문장
5. 보조 표: T_fam, X-1 · X-2, 위치별, para, 가중치 수와 비용
6. gate 값 전부, `DECISIONS.md` 요약, 중단한 arm과 사유

- 처음 읽는 사람도 읽을 수 있게, 표마다 arm 옆에 "무엇을 바꿨는지"를 한 줄로 적는다.
- **화합물 표기:** 개별 반응이나 치환기를 예로 들 때는 이름이 아니라 구조식 그림(RDKit)으로 보인다. 많으면 대표 하나만 보인다.

### 10-3. manifest · commit · push

- `results/abl3.json`: 모든 결과 파일 · 입력 · 코드의 sha256, 판, SLURM job id.
- commit 시점: (1) 지시서 + 코드 + S0 + Phase P + 사전 등록 — 학습 제출 전, (2) 결과 + 보고서 — 끝난 뒤.
- `git push -u origin abl3`. push한 HEAD를 보고서에 적어 다시 commit · push한다.

**여기서 멈춘다.** 최종 모델과 그 뒤의 baseline 재비교는 보고서를 보고 사용자가 정한다.

---

## 11. 중단 규칙 (묻지 않는다, 0-6절)

| 상황 | 행동 |
|---|---|
| 1절 시작 조건 실패, P-1 · P-3 · P-4 · P-5 실패, R0-3 실패, C-2 · E-0 실패, B0 중단 | **전체 중단.** 그때까지의 산출물과 사유를 보고서에 적어 commit · push하고 멈춘다 |
| 7-2절 자체 검사, A-1 … A-4 실패 | 고칠 수 있으면 고치고 다시 돌린다. 못 고치면 **그 arm만 중단** |
| X-1 · X-2가 0이어야 할 arm에서 0이 아님 | 구현 오류다. 고치고 그 arm을 다시 학습한다 |
| 48 h 벽에 걸린 job | 같은 명령으로 다시 제출(fit 단위 캐시) |
| arm이 B0보다 나쁘거나 차이가 없음, PLAIN의 반대칭 위반이 큼 | 중단 아님. 그것이 결과다 |

---

## 12. 제출 사슬 (`jobs/submit_train.sh`, 로그인 노드 one-shot)

- arm마다 `--array=0-4`(5칸). 한 번에 떠 있는 칸이 20을 넘지 않게 묶음으로 나눠 `--dependency=afterany`로 잇는다.

| 순서 | job | 의존 |
|---|---|---|
| 1 | R0 = selftest ::: CTRL fold 4 | — |
| 2 | B0, B0S, REF | afterok R0 |
| 3 | G, A0G, A | afterany 2 |
| 4 | NOFLIP, PLAIN, PLAINFLIP | afterany 3 |
| 5 | DIFF, Y4, Y3 | afterany 4 |
| 6 | X (일관성 측정) | afterany 5 |
| 7 | collect → compare → figures ::: report | afterok 차례로 |

- 예상 계산량(참고): GNN3R2 CV 5 fold가 5.6 GPU-h였다. epoch당 step 수가 비슷하므로 4칸 grid arm 10개가 각각 그 정도이고, G · A0G는 훨씬 적다. 검증과 test 예측이 늘어난 몫을 더해 합계 약 60–80 GPU-h로 본다.
- IMP3 job이 남아 있으면 0-7절 마지막 줄을 따른다.
