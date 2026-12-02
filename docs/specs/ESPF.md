# ESPF — Espley-type baseline을 "계열 안 모든 짝"으로 다시 학습하고 B0와 비교 — Claude Code 실행 지시서

**저장소:** `origin/abl3` HEAD(`796a920` = tag `tip_abl3`, 또는 그 뒤)에서 새 브랜치 **`espf`**를 만든다. 새 worktree는 `/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-espf`(이하 `$WT`)다.
**이 파일:** `docs/specs/ESPF.md`로 commit한다.
**새 코드:** `analysis/espf/` · **결과:** `analysis/espf/results/` · **scratch:** `$EF=/gpfs/tmp_cpu2/yeseo1ee/espf`

**읽기만 하는 것 (수정·삭제 금지):**
- abl3: `analysis/abl3/results/`(B0·REF 예측과 평가), `$AB=/gpfs/tmp_cpu2/yeseo1ee/abl3`의 `P/`(계열 pool 표)와 `C/C_fam.parquet`
- espb: `analysis/espb/`(코드와 결과), `$EB=/gpfs/tmp_cpu2/yeseo1ee/espb`의 `P/X46.parquet`, `units/EA/`, `units/EB/`
- gnn3r2: `analysis/gnn3r2/results/`(짝 표, 분할)
- `gnn3/` 패키지

**기존 코드는 고치지 않는다.** 필요한 코드는 `analysis/espf/`로 복사한 뒤 2-3절 표에 적은 곳만 바꾼다.

**순서:** 1 시작 조건 → 2 브랜치·복사 → P(데이터 표) → G(사전 등록 commit) → R(기존 ESPB의 T_fam 예측) → A(ESPF 학습) → C(모으기·대표 선택) → E(비교) → F(그림) → W(보고·commit·push) → **멈춤**
- 11절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 모든 계산은 `sbatch`, `--time=48:00:00`(저장소 `CLAUDE.md`). 로그인 노드에서는 one-shot 제출, git, `squeue`·`scancel`만 한다.
- 제출 전에 `squeue -u $USER -h | wc -l`을 확인한다. MaxSubmit 20, MaxJobs 10, array 원소 하나가 한 칸.
- **test 점수를 보고 grid·모델·규칙·표본 크기를 바꾸지 않는다.** Espley 쪽이 이기거나 비슷해도 결과이지 STOP 사유가 아니다.
- **GNN3R2는 어떤 표·그림에도 넣지 않는다**(사용자 결정 2026-12-02: 기준 모델은 B0). GNN 쪽 "기준 짝 학습" 칸은 abl3의 REF arm이다.

---

## 0. 무엇을, 왜

### 0-1. 목표

- **비유:** 지금까지 B0 선수는 "계열 안 모든 짝" 문제집으로 연습했고, Espley 선수(ESPB)는 "H·Ph·anchor 기준 짝" 문제집으로만 연습했다. 시험지(P_H, T_fam)는 같았지만 연습 문제집이 달랐다. 이번에는 Espley 선수에게도 같은 문제집을 주고 다시 시험을 본다.
- **질문 두 개**
  1. 같은 학습 짝(계열 안 모든 짝)으로 학습해도 B0가 Espley-type보다 낮은가? → **주 비교** (ESPF 대 B0)
  2. "모든 짝 학습"의 이득은 모델 종류와 상관없이 생기는가? → **2×2 보조 비교**

| | 기준 짝으로 학습 | 계열 안 모든 짝으로 학습 |
|---|---|---|
| GNN (B0 구조) | REF (abl3, 있음) | **B0** (abl3, 있음) |
| Espley-type | ESPB-REF (espb, 있음. **T_fam 예측만 새로 만듦**, Phase R) | **ESPF (새로 학습**, Phase A) |

- **평가 집합 두 개 (abl3와 같음)**
  - **P_H:** X = H 반응을 짝으로 둔 test 짝 6,978개(core 44개). abl3·ESPB의 `P_main`과 같은 집합. 화학에서 읽는 "H 대비 치환기 효과"
  - **T_fam:** test 반응끼리 만든 계열 안 모든 짝 275,455개(`$AB/P/fam_test_f<k>.parquet`의 합). 배포에서 실제로 묻는 "같은 계열 두 반응의 차이"
- **근거**
  - baseline: Espley et al., *Digital Discovery* 2024, 3, 2479–2486, doi:10.1039/D4DD00224E
  - "학습 집합 안의 모든 짝을 만들어 차이를 직접 학습"(cross-merge)과 "절대값 예측 뒤 빼기"의 구분: Fralish et al., *J. Cheminform.* 2023, 15, 101, doi:10.1186/s13321-023-00769-x, Fig. 1A–C. 이 논문도 분할을 먼저 하고, 그 뒤 학습 집합 안에서만 모든 짝을 만든다(누출 방지). 우리 pool 규칙과 같다.

### 0-2. ESPB에서 바꾸는 점 (보고서와 SI에 그대로 싣는다)

바꾸는 것은 **학습 짝, 대표 선택 점수, 평가 집합** 세 가지뿐이다. feature(ESPLEY46), 분할(GNN3R2 core 5-fold), inner 분할(GroupKFold(4), core), 모델 5종, grid, 전처리, seed는 ESPB와 같다.

| # | ESPB | ESPF | 이유 |
|---|---|---|---|
| F-1 | E-B 학습 짝 = 기준 짝(split json의 train 목록, fold당 약 6.7천) | E-B 학습 짝 = **그 fit의 계열 pool**(`$AB/P/fam_train_f<k>.parquet`, 두 반응이 모두 그 fit의 학습 반응인 행). 모델별 사용 방식은 0-3절 | B0와 같은 학습 짝 |
| F-2 | E-A(반응별 절대값) | **다시 학습하지 않는다.** E-A는 짝이 아니라 반응으로 학습하므로 학습 데이터가 ESPB와 똑같다. ESPB unit(`$EB/units/EA/`)을 그대로 쓰고, test 짝 예측만 T_fam으로 넓힌다 | 같은 학습을 반복하지 않음 |
| F-3 | 대표 선택 점수 = inner val **기준 짝** MAE | inner val 반응으로 만든 **계열 안 모든 짝(V_fam)** MAE | B0의 검증 짝(abl3 3-2절)과 같음 |
| F-4 | 평가 = P_main(= P_H)과 test_all(8,175) | **P_H와 T_fam** | abl3와 같은 두 집합 |
| F-5 | 특징 scale = 학습 짝에서 | 그 fit의 **pool 전체**에서(B0의 타깃 scale 규칙, abl3 U-5) | 같은 fit 안의 모든 모델이 같은 scale |

### 0-3. 모델별 pool 사용 방식 (사전 등록)

pool은 fit당 21만~23만 짝이다. 커널 모델(KRR, SVR)은 짝 수 m에 대해 메모리 O(m²), 시간 O(m³)이라 pool 전체를 쓸 수 없다. 그래서 모델마다 다음처럼 정한다.

| 모델 | 학습 짝 | 근거 |
|---|---|---|
| EB-Ridge | **pool 전체** | 선형이라 21만 × 46에서도 바로 풀린다 |
| EB-KRR, EB-SVR | fit마다 pool에서 **m = N_fit개를 무작위 비복원 추출**(N_fit = 그 fit의 학습 반응 수). 한 fit 안에서는 모든 모델·타깃이 같은 표본을 쓴다 | m = N은 B0가 한 epoch에 뽑는 짝 수(abl3 5-3절)이고, ESPB의 학습 짝 수(fold당 약 6.7천)와 거의 같다. 그래서 ESPB-REF와 ESPF의 차이는 "어떤 짝인가"이지 "몇 개인가"가 아니다 |
| EB-NN2, EB-NN4 | **B0의 epoch 규칙 그대로**: 매 epoch pool에서 N_fit개를 새로 뽑는다(500 epoch, batch 32) | B0와 같은 방식, ESPB NN과 같은 step 수 |

- 표본 난수: `np.random.default_rng([20261202, k, j])`. k = outer fold, j = inner fold 0–3, 최종 fit은 j = 4. 커널 표본은 모델·타깃과 무관하게 (k, j)로만 정한다.
- NN epoch 난수: `np.random.default_rng([20261202, k, j, nn_seed])`에서 epoch마다 `choice(m, size=N, replace=False)`를 차례로 부른다.
- **짝 순서 뒤집기는 하지 않는다.** E-B 모델은 모두 구조적으로 반대칭(g(−Δx, x̄) = −g(Δx, x̄))이라 (Δx, y)를 (−Δx, −y)로 바꿔도 L1 손실과 커널 해가 같다. pool 방향(a_rxn < b_rxn)을 그대로 쓴다.
- **민감도(보고만, 대표 선택에 쓰지 않음)**
  - S-1: EB-Ridge를 m = N 표본으로 다시 학습(고른 alpha). 선형 모델에서 "표본 m = N"이 "pool 전체"보다 얼마나 손해인지 본다.
  - S-2: EB-KRR, EB-SVR의 고른 칸으로 최종 fit만 m = 2N 표본(`rng([20261202, k, 5])`)으로 다시 학습한다. 표본을 두 배로 늘렸을 때 커널 모델이 얼마나 나아지는지 본다.

### 0-4. 하지 않는 것

| 항목 | 이유 |
|---|---|
| B0, REF 재학습 | abl3 예측(`C_ref.parquet`, `$AB/C/C_fam.parquet`)을 그대로 쓴다 |
| E-A 재학습 | F-2 |
| ESPB-REF의 NN 후보 재학습 | 최종 fit이 비결정적이라 저장된 예측을 재현할 수 없다. ESPB 대표는 4개 타깃 모두 EB-SVR이므로 2×2에 필요 없다. NN 후보의 T_fam 칸은 "없음"으로 적는다 |
| XGB, feature 효과와 구조 효과를 나누는 arm | ESPB 0-3절과 같음 |
| 이전 결과 삭제 | 대체하는 이전 판이 없다 |

---

## 1. 시작 조건 (하나라도 아니면 STOP) → `results/S0_start.json`

| # | 조건 |
|---|---|
| 1-1 | `origin/abl3` = `796a92004932d96ab60cd5f0bb134c3f5bd51f8c` 또는 그 뒤. `analysis/abl3/results/RUN_REPORT_ABL3.md`의 모든 단계 통과 |
| 1-2 | `analysis/abl3/results/` sha256: `C_ref.parquet` `4ff9e7d0a88eeb91fc11bbb3046b4a4984a2521310d49d1478b4266585dab668`, `P_pools.json` `c14d2edb058365fded41cd8b07fc1e744b739e1ad1b7943fec09b9b0c002b338`, `E_primary.csv` `aaeca50f268e936aebfb784a37b5c8d654388dea5da04aa59f0bb710e0f40bae` |
| 1-3 | `$AB/P/` sha256 (= `P_pools.json`): `families.parquet` `57f4316cb3f048789e7d616d31ec5d5ae805adb414db03f5ca7ecabb56051939`, `fam_train_f0` `f8eaa5e645ecf01f3268a4a248f2a7d39c95f5d601f49ace4917fe53c6c0d103`, `fam_test_f0` `4f1cddfc6e3739a4da5f581bf840a1b4e43a7ec8c096ee7bd0babb8f19a0d419`, `fam_train_f1` `0b89273c970edd1ce88ac7b5571c608bc90c5dd6547689c6d0ba1704fa2bafae`, `fam_test_f1` `dcc726b504cbdc2c5ca452b0aba8378fa1ba9f263e59f025996f214ccaa23e22`, `fam_train_f2` `1a767dbd31e5f5b28fdf29a7bcc01d8861b614246ce0d378f171bd2f1a7fc398`, `fam_test_f2` `151d6ab1b773775b425b7bba448eae1814379234f8969faca893e386ccef12c9`, `fam_train_f3` `006c8a29f5cbe6c882f55a85608e5214cfa0bc020966a778c511439204be8bc8`, `fam_test_f3` `43361e18eb8382c767b18be2c2c0f28135feba8c443c6110c300f8bf18f0128f`, `fam_train_f4` `75a5bc9311ba478060711e0df0e9e90a90344afe4b6fb0dc9efa4068a7fdb79f`, `fam_test_f4` `dbdfdede385730bfffa4c01d1acea59b432795ebac9de3fdd314dbdba9b8c91b` |
| 1-4 | `$AB/C/C_fam.parquet` sha256 = `96ca11f8cdb73aefa7b1f7b725bb68b3aed6887c402e11a82f93515bc96a82cb`(`C_fam_index.json`) |
| 1-5 | `analysis/espb/results/` sha256: `C_reactions.parquet` `a7c2f1f4be48c9747c837c4561cfe223b75ab3d1dc32de8382d20265434ec070`, `C_predictions.parquet` `830dd8fc22d07e89511e5b62e54ca6eefe0196241776ac8015858990712bbdf7`, `C_espb.parquet` `65d07645f4a83cc4f754c71b4c15f395e431a567d1470d250c7215892a209f9b`, `C_selection.csv` `9648ec120e2213a5f5cb0b896b6747463c37710bfbc4cbbf759163e3e751c886`, `P_reactions.csv` `085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e`, `P_inner_folds.csv` `cf94c9c02b34615312bff7fb4928f994cd4f97e3416b45db8ccac718733255ee` |
| 1-6 | `$EB/P/X46.parquet` sha256 = `e9163ce9586e17be3ad937c7b4932fc2c9ea144e7419f5f5c7feec24b26c89b4`(espb `P_report.json`) |
| 1-7 | `$EB/units/EA/`에 unit 125개(json + parquet), `$EB/units/EB/`에 100개가 있고, json의 지문이 `analysis/espb/` 코드 sha256과 맞다 |
| 1-8 | 환경: `env_espley`(sklearn 1.3.1, tensorflow 2.16.1, keras 3.3.3, keras_tuner), `env_d1fu2`(`gnn3.metrics` import). 판을 기록한다 |
| 1-9 | `$EF`가 없거나 비어 있다. 디스크 여유 40 GB 이상 |

---

## 2. 브랜치 · 복사 · 경로

### 2-1. 브랜치

```
cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction        # 주 저장소 (실제 경로 확인)
git fetch origin abl3:refs/remotes/origin/abl3
git worktree add -b espf /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-espf origin/abl3
sbatch -p cpu1,cpu2 --time=48:00:00 --wrap "mkdir -p $EF/logs $EF/P $EF/R $EF/units $EF/nn $EF/C"
```
- 이 지시서를 commit한다. 제출할 때마다 `--output=$EF/logs/%x_%j.out`(array는 `%x_%A_%a.out`).

### 2-2. 새 폴더 `analysis/espf/`

| 파일 | 내용 |
|---|---|
| `ef_common.py` | 경로, 상수(0-3절 seed·표본 규칙 포함), 원자적 쓰기. 상수는 `analysis/espb/eb_common.py`와 같은 값으로 다시 적고, `s0_start.py`가 import로 같은지 확인한다 |
| `s0_start.py` | 1절 |
| `prep.py` | Phase P |
| `prereg.py` | Phase G |
| `ref_tfam.py` | Phase R (ESPB-REF의 T_fam 예측) |
| `ef_train.py` | Phase A. `analysis/espb/eb_train.py`를 복사하고 2-3절 표대로 바꾼다 |
| `collect.py` | Phase C |
| `compare.py` | Phase E (`env_d1fu2`, `gnn3.metrics`) |
| `figures.py` | Phase F |
| `report.py` | Phase W (보고서와 manifest `results/espf.json`) |
| `jobs/env.sh`, `jobs/py.slurm` | `analysis/espb/jobs/`의 사본. scratch 변수(`ESPF_SCRATCH`, 기본 `$EF`)와 로그 경로만 바꾼다 |
| `jobs/submit.sh` | R → A → C → E → F → W 의존성 사슬(12절) |

### 2-3. `ef_train.py`에서 바꿀 곳 (원본 `eb_train.py`; 이 밖의 수정은 실행 전에 `results/DECISIONS.md`에 적고 보고)

| # | 바꿀 곳 | 그대로 둘 곳 |
|---|---|---|
| T-1 | `data()`: 짝 = `$AB/P/fam_train_f<k>.parquet`(학습), `fam_test_f<k>.parquet`(test). 타깃 = 그 표의 strain·inter·solv·barrier(pool 방향 a − b). feature = `X46.parquet` | `Scale`의 식, `sqd`·`dist3`·`kern`, `_krr_cell`·`_svr_cell`·`_svr_one`, `grid_cells`, `nn_model`·`nn_builder`, gate M-1, 상수 값(`GAMMAS`, `SVR_C`, `SVR_EPS`, `EB_RIDGE_ALPHA`, `EB_KRR_ALPHA`, `N_INNER`, `SCALE_EPS`, `ANTISYM_TOL`, `ANTISYM_N`, `SEED`, `CV_SEED`, `TUNE_SEED`, `NN_SIZE`, `r6_nn.FIT`·`HB`·`SEARCH_EPOCHS`) |
| T-2 | inner 분할: `analysis/espb/results/P_inner_folds.csv`의 core → inner fold 지도. inner fold j의 학습 pool = 두 반응이 모두 inner 학습 반응인 행, **V_fam = 두 반응이 모두 inner val 반응인 행** | GroupKFold(4, core)라는 규칙 |
| T-3 | `Scale`에 넣는 짝 = 그 fit의 **pool 전체**(F-5). 커널 표본이나 NN epoch 표본이 아님 | `Scale`의 계산 방식 |
| T-4 | 학습 짝 선택 = 0-3절(Ridge 전체, KRR·SVR 표본 m = N, NN epoch 재추출) | — |
| T-5 | NN epoch 재추출: `for epoch in range(500): pick = rng.choice(...); model.fit(x[pick], y[pick], epochs=1, batch_size=32, shuffle=False, verbose=0)`. 같은 모델 객체에 이어서 fit하므로 optimizer 상태가 이어진다. `FIT`의 다른 값은 그대로 | 모델 구조, optimizer, 손실 |
| T-6 | NN tune(Hyperband, seed 23): 학습 = inner fold 0 pool에서 m = N 고정 표본, validation = 그 V_fam에서 무작위 10,000짝(`rng([20261202, k, 0, 99])`). cv: inner fold 4개, 학습 = epoch 재추출, 점수 = V_fam 전체 MAE. final: seed 22, 23, 14, 1, 2, epoch 재추출, 예측 = 5개 평균 | `r6_nn.HB`, `SEARCH_EPOCHS`, tune·cv·fit을 프로세스마다 따로 도는 방식 |
| T-7 | 점수·예측은 20,000짝씩 끊어서 계산한다(V_fam·test pool이 5만~6만 짝). 거리 행렬은 원본처럼 memmap | 점수 정의(kcal/mol MAE) |
| T-8 | 출력: test pool 전체 예측(pool 방향), V_fam 점수(칸별, inner fold별), 표본 행 번호의 sha256 | 원자적 쓰기, 지문 검사, 캐시 |
| T-9 | `CODE_VERSION = "espf-1"`. 지문에 pool 표 sha256, 표본 규칙, m을 더한다. 사전 등록 gate = `prereg.py` | — |

- 원본과 사본의 diff를 `results/COPY_DIFF.patch`에, 원본 sha256을 `results/COPY.json`에 기록한다.

---

## 3. Phase P — 데이터 표 (`prep.py`, `env_espley`, CPU) → `results/P_report.json`

| # | 검사 | 실패 시 |
|---|---|---|
| P-1 | fold k의 학습 반응 수 = {0: 6,856, 1: 6,847, 2: 7,142, 3: 7,216, 4: 6,501}, test 반응 수 = {0: 1,738, 1: 1,747, 2: 1,452, 3: 1,378, 4: 2,093}. 학습 pool 행 = {225,283, 215,965, 228,770, 229,154, 212,243}, test pool 행 = {52,091, 61,409, 48,604, 48,220, 65,131}(합 275,455) | STOP |
| P-2 | 모든 pool 행의 타깃 = `espb/results/P_reactions.csv`의 반응별 채널 차 a − b(≤ 1e-9) | STOP |
| P-3 | inner fold마다: inner 학습 반응 ∩ inner val 반응 = ∅. 두 반응이 inner 학습과 inner val에 걸친 pool 행 = 0. 첫 split의 val 반응 = ESPB·B0의 inner val 반응 | STOP |
| P-4 | test pool에서 `ref_pair_id`가 있는 행: `y × ref_sign` = `gnn3.metrics.channel_truth(F_pairs_r.csv)`의 값(≤ 1e-9). `in_P_main` 행 수 합 = 6,978 | STOP |
| P-5 | `$AB/C/C_fam.parquet`에서 model ∈ {B0, REF}의 행이 fold마다 test pool 행 × 4 타깃이고, (a_rxn, b_rxn, target)의 y가 P-2의 값과 같다(≤ 1e-9) | STOP |
| P-6 | fit마다 N_fit, 커널 표본 m, 표본의 sha256, V_fam 행 수를 표로 기록(`results/P_fits.csv`) | 보고만 |
| P-7 | 반응별 E-A test 예측(`C_reactions.parquet`)이 test 반응 8,408개 × 모델 5 × 타깃 5를 모두 덮는다 | STOP |

---

## 4. Phase G — 사전 등록 (`prereg.py`) → `results/PREREG_ESPF.md`, `results/prereg_espf.json`

R·A를 하나라도 제출하기 **전에** commit한다. `ref_tfam.py`·`ef_train.py`는 두 파일이 HEAD에 commit되어 있고 등록된 sha256(`ef_common.py`, `ref_tfam.py`, `ef_train.py`, `collect.py`, `compare.py`, P 산출물)이 현재 파일과 같은지 확인하고, 아니면 exit 3으로 멈춘다.

등록할 내용:
1. 0-2절 변경 목록, 0-3절 pool 사용 방식과 표본 규칙, 0-4절 제외 목록
2. grid, 전처리, seed(ESPB와 같음을 명시)
3. 대표 선택 규칙(7-2절)
4. 주 비교·보조 비교 정의와 Holm 범위(8절)
5. 해석 표(8-4절)

---

## 5. Phase R — 기존 ESPB의 T_fam 예측 (`ref_tfam.py`, `env_espley`, CPU) → `$EF/R/`

ESPB(기준 짝 학습)는 test 예측을 기준 짝 8,175개에만 저장했다. 2×2를 채우려고 같은 모델로 T_fam 전체를 예측한다. **새로 학습하는 것이 아니라 같은 학습을 재현해 예측 대상만 넓힌다.**

| 후보 | 방법 |
|---|---|
| ESPB EA-{Ridge, KRR, SVR, NN2, NN4} | `C_reactions.parquet`의 반응별 test 예측으로 pool 짝마다 f(a) − f(b). strain = d1 + d2. NN은 이미 5-seed 평균 |
| ESPB EB-{Ridge, KRR, SVR} | `$EB/units/EB/<model>__<target>__f<k>.json`의 고른 칸으로 `analysis/espb/eb_train.fit_final`을 **그대로 다시 실행**(import, 읽기 전용). 학습 짝 = ESPB와 같은 기준 짝 |
| ESPB EB-{NN2, NN4} | 하지 않음(0-4절) |
| **ESPB-REF**(대표) | `espb/results/C_selection.csv`에서 `chosen`인 후보(타깃마다). 파일에서 읽고 코드에 적지 않는다 |

| # | 검사 | 실패 시 |
|---|---|---|
| R-1 | 다시 실행한 EB-{Ridge, KRR, SVR}의 기준 짝 test 예측 = `$EB/units/EB`의 저장 예측(max \|차\| ≤ 1e-6 kcal/mol) | STOP (재현 실패) |
| R-2 | ESPB-REF로 고른 후보가 R에서 예측을 만든 후보 안에 있다 | STOP |
| R-3 | E-A 짝 예측을 기준 짝으로 좁힌 값 × ref_sign = `C_predictions.parquet`의 EA 행(≤ 1e-9) | STOP |
| R-4 | M-1(반대칭) 200짝, NaN·inf 없음 | STOP |

- `eb_train.py`를 import할 때 사전 등록 gate나 경로 부작용이 있으면, 필요한 함수만 `analysis/espf/ref_tfam.py`로 복사하고 diff를 `COPY_DIFF.patch`에 더한다. 함수 본문은 바꾸지 않는다.
- 출력: `$EF/R/espb_tfam.parquet`(a_rxn, b_rxn, fold, model, target, y, yhat)

---

## 6. Phase A — ESPF 학습 (`ef_train.py`, `env_espley`, CPU)

- **unit:** (모델, 타깃, fold) = 5 × 4 × 5 = **100개**. 이름 `EB-<model>__<target>__f<k>`. `$EF/units/`에 json + parquet.
  - parquet: a_rxn, b_rxn(test pool 방향), yhat, NN이면 seed별 열
  - json: 고른 칸, 칸별 V_fam MAE(inner fold별), 표본 sha256, M-1 값, 시간, 지문, 판
- **민감도 unit:** S-1(EB-Ridge, m = N) 20개, S-2(EB-KRR·EB-SVR, m = 2N, 최종 fit만) 40개. 이름 `S1-…`, `S2-…`. 대표 선택에 쓰지 않는다.
- **튜닝:** inner GroupKFold(4, core) 칸마다 V_fam MAE의 평균이 가장 낮은 칸. 동률이면 grid 순서의 앞 칸.
- 실행 방식은 ESPB와 같다: `run <i> <n>`이 unit 목록의 i번째 조각을 맡는다. 끝난 unit은 지문이 맞으면 건너뛴다.

| # | 검사 | 실패 시 |
|---|---|---|
| A-1 | 캐시된 unit의 지문이 현재와 같다 | STOP |
| A-2 | 예측과 V_fam MAE에 NaN·inf가 없다 | STOP |
| A-3 | 학습 반응 ∩ test 반응 = ∅, 학습에 쓴 짝 ⊆ 그 fit의 pool(unit마다 assert) | STOP |
| A-4 | M-1: test pool 200짝에서 \|g(Δx) + g(−Δx)\| ≤ 1e-6, \|g(0)\| ≤ 1e-6 kcal/mol (NN은 seed마다) | STOP |
| A-5 | NN unit에 seed 5개 예측이 모두 있다. 예측 행 수 = test pool 행 수 | STOP |
| A-6 | 커널 표본 크기 = P_fits.csv의 m, 표본 sha256이 같은 (k, j)의 모든 커널 unit에서 같다 | STOP |

---

## 7. Phase C — 모으기와 대표 선택 (`collect.py`, `env_espley`)

### 7-1. 짝 예측
- ESPF 후보 10개: ESPF-EA-{Ridge, KRR, SVR, NN2, NN4}(Phase R의 E-A 예측과 같은 값. E-A는 학습 짝과 무관하므로 ESPB와 ESPF에서 같은 모델이다), ESPF-EB-{Ridge, KRR, SVR, NN2, NN4}(Phase A).
- 출력
  - `$EF/C/C_fam_espf.parquet`(scratch, 큼): a_rxn, b_rxn, fold, core, model, target, y, yhat, yhat_seed_sd, ref_pair_id, ref_sign, in_P_main. 모델 = ESPF 후보 10개 + ESPF + ESPB 후보(R) + ESPB-REF + 민감도 S-1·S-2. 색인 `results/C_fam_index.json`(경로, sha256, 행 수)
  - `results/C_ref_espf.parquet`(commit): 같은 모델들의 기준 짝 8,175개 행. abl3 `C_ref.parquet`와 같은 열·방향(y·yhat에 ref_sign을 곱함)

### 7-2. 대표 선택 (사전 등록, test 점수 미사용)
- **후보:** 타깃 t ∈ {strain, inter, solv, barrier}마다 ESPF 후보 10개.
- **점수:** outer fold k마다 inner fold 4개의 V_fam MAE를 평균하고, 그 값을 5개 fold에 대해 평균한다.
  - ESPF-EA: `$EB/units/EA`의 inner OOF 반응 예측(role = oof)으로 V_fam 짝 차를 만들어 계산한다.
  - ESPF-EB: unit json의 고른 칸 V_fam MAE(NN은 cv 단계 값).
- **고르기:** 점수가 가장 낮은 후보. 동률이면 EA → EB, Ridge → KRR → SVR → NN2 → NN4 순서의 앞 것.
- **순서 강제:** json·OOF만 읽어 `results/C_selection.csv`를 쓰고 sha256을 `C_report.json`에 기록한 **뒤에야** test 예측을 연다. 타깃마다 고른 후보의 행을 합성 모델 **"ESPF"**로 만든다.

### 7-3. gate

| # | 검사 | 실패 시 |
|---|---|---|
| C-1 | 모든 모델에서 (a_rxn, b_rxn, fold) 집합 = test pool(275,455), 타깃 4개 | STOP |
| C-2 | y = P-2의 값 = abl3 `C_fam`의 B0 y(≤ 1e-9) | STOP |
| C-3 | NaN 없음, unit 100 + 60개가 모두 있음 | STOP (비면 exit 2, 재제출) |
| C-4 | `C_selection.csv`가 test 예측을 열기 전에 기록됐다 | STOP |

---

## 8. Phase E — 비교 (`compare.py`, `env_d1fu2`, CPU)

### 8-1. 채점 코드 동일성 (E-0)
- abl3 `compare.py`와 같은 함수(`gnn3.metrics.bootstrap_mae_difference`, core bootstrap 2,000번, seed 20261019)로 다시 계산한 값이 다음과 같아야 한다(≤ 1e-9). 다르면 STOP.
  - P_H: B0 MAE = abl3 `E_primary.csv`의 `mae_b0`, REF MAE = REF 행의 `mae_arm`
  - T_fam: B0·REF MAE와 REF − B0의 d, CI = abl3 `E_secondary.csv`의 `T_fam` 행
- T_fam의 bootstrap 단위도 core다(짝의 두 반응은 같은 core). 큰 계열이 짝 수로 더 무겁게 들어간다는 점을 표 아래에 적는다(abl3와 같음).

### 8-2. 주 비교 (확증, 사전 등록) → `results/E_primary.csv`
- **ESPF 대 B0**, 집합 {P_H, T_fam} × 타깃 4개 = 8개 검정.
- 값: MAE(B0), MAE(ESPF)와 고른 후보 이름, d = MAE(ESPF) − MAE(B0), 95 % CI, r = d / MAE(B0)(%)와 그 CI, 양측 p.
- **Holm 보정: 8개 전체.** 한 줄 해석 = Holm p < 0.05와 d의 부호("B0 lower" / "ESPF lower" / "차이 없음").

### 8-3. 보조 비교 (설명용, Holm은 묶음마다 따로 표시) → `results/E_secondary.csv`
1. **2×2 표:** {B0, REF, ESPF, ESPB-REF} × {P_H, T_fam} × 타깃 4개의 MAE와 95 % CI
2. **모든 짝 학습의 효과:** 모델마다 (모든 짝) − (기준 짝)
   - GNN: Δ_GNN = MAE(B0) − MAE(REF)
   - Espley: Δ_ESP = MAE(ESPF) − MAE(ESPB-REF)
   - 상호작용: Δ_ESP − Δ_GNN
   - 세 값 모두 **같은 core 재표본**으로 CI를 낸다(짝지은 bootstrap). 집합 2 × 타깃 4
3. P_H의 위치별(p, m, o, direct), series별(R1, R2), para. T_fam의 series별
4. 0 예측 MAE와 모델별 개선율 1 − MAE / MAE(0)
5. 후보 표: ESPF 후보 10개 + ESPB 후보(R에서 만든 8개)의 V_fam 점수, 순위, P_H·T_fam MAE
6. 민감도: S-1(Ridge m = N 대 pool 전체), S-2(KRR·SVR m = 2N 대 m = N)의 P_H·T_fam MAE와 차
7. 일관성: ESPF와 B0의 이행성 위반 v = \|f(x,z) − f(x,y) − f(y,z)\|. abl3 X-2와 같은 셋(fold마다 seed 20261130 + k, 20,000조), test pool 예측에서 바로 계산. E-A 후보는 정의상 0. 평균과 95번째 백분위수 → `results/E_consistency.csv`

### 8-4. 해석 표 (사전 등록)

| 결과 | 읽는 법 |
|---|---|
| 주 비교 8개 모두 "B0 lower" | 같은 학습 짝을 줘도 B0가 낮다 → B0의 우위는 학습 짝 차이 때문이 아니다 |
| 일부만 "B0 lower" | 그 집합·타깃에서만 B0가 낮다고 적는다 |
| "ESPF lower"가 하나라도 | 그대로 보고한다(STOP 아님). B0가 필요한 이유를 다시 논의해야 한다고 적는다 |
| Δ_ESP < 0 (CI가 0 미만) | 모든 짝 학습의 이득이 Espley-type에도 있다 |
| 상호작용 CI가 0을 포함 | 이득의 크기가 두 모델에서 다르다고 말할 수 없다 |

---

## 9. Phase F — 그림 (`figures.py`, matplotlib, `PYENV=reactot`) → `results/figures/`

**공통 규격**
- PDF와 PNG(300 dpi) 둘 다, 그림마다 같은 이름의 CSV(그린 값).
- 논문용: Arial(없으면 DejaVu Sans) 7 pt, 단단 89 mm 또는 양단 183 mm.
- 색은 엔티티에 고정한다(ESPB와 같은 검증 팔레트): **GNN(B0·REF) `#eb6834`, Espley-type(ESPF·ESPB-REF) `#2a78d6`**. 학습 짝은 모양으로 구분한다: **모든 짝 = 채운 막대·점, 기준 짝 = 빈 막대·점(같은 색 테두리)**.
- 글자는 검정·회색. 이중 y축 금지. 계열이 2개 이상이면 범례. 막대 사이 2 px 간격.
- 그림 안의 글자는 영어로 쓴다(발표 자료 글꼴 문제 회피). 집합 이름은 `P_H (vs H)`, `T_fam (all within-family pairs)`, 모델 이름은 `B0`, `REF`, `ESPF`, `ESPB-REF`.
- **GNN3R2는 넣지 않는다.**

| 파일 | 내용 |
|---|---|
| `fig1_main` | 주 비교. 두 패널(P_H, T_fam), 타깃 4개 × (B0, ESPF) MAE 막대와 core bootstrap 95 % CI, 값 라벨. 타깃마다 r(%)와 Holm p 주석. 0 예측 MAE를 막대 위 짧은 회색 가로선으로. ESPF 막대 아래에 고른 후보 이름(예: EB-SVR) |
| `fig2_pairs_2x2` | 2행(P_H, T_fam) × 4열(타깃). x = 학습 짝(Reference pairs, All within-family pairs), y = MAE. 선 두 개: GNN(REF → B0), Espley(ESPB-REF → ESPF). 점마다 95 % CI. 패널 제목 아래에 Δ_GNN, Δ_ESP 값 |
| `fig3_parity` | barrier. 2행(B0, ESPF) × 2열(P_H 산점도, T_fam hexbin). y = x선, ±1 kcal/mol 회색 띠, 축 공유, MAE와 r 주석 |
| `fig4_candidates` | 타깃 4개 small multiples. ESPF 후보 10개의 T_fam MAE 점(E-A ●, E-B ■)과 B0 가로선, 0 예측 점선. V_fam 점수 순위를 점 옆에 |
| `fig5_sensitivity` | S-1, S-2: 표본 크기(m = N, 2N, pool 전체)별 MAE. 타깃 4개 × (P_H, T_fam) |

**발표용 사본 (16:9 슬라이드 본문 폭에 맞춤)**
- `slide_fig1.png`, `slide_fig2.png`: fig1·fig2와 같은 값, figsize 7.0 × 2.8 in, 글자 9 pt, DejaVu Sans, **배경 투명**(`transparent=True`), 300 dpi.

저장한 PNG를 모두 열어 라벨 겹침과 잘림을 직접 확인한다.

---

## 10. Phase W — 보고 · commit · push

### `results/RUN_REPORT_ESPF.md` (한국어, 표 위주)
1. 단계별 판정 표(1, 2, P, G, R, A, C, E, F)
2. **주 비교 표**(E_primary): 집합 × 타깃, MAE(B0), MAE(ESPF)(고른 후보), d (95 % CI), r (%), p, Holm p, 한 줄 해석
3. **2×2 표**와 Δ_GNN, Δ_ESP, 상호작용(CI)
4. 위치·series·para, 0 예측 대비 개선율
5. 후보 표, 민감도(S-1, S-2), 일관성(E_consistency)
6. 0-2절 변경 목록, 0-3절 pool 사용 방식, 0-4절 제외 목록
7. 그림 5개 + 발표용 2개, 각 한 줄 설명
8. 결정·편차(`DECISIONS.md` 요약), gate 값, unit별 계산 시간 합계

**화합물 표기:** 개별 반응이나 치환기를 예로 들 때는 이름이 아니라 구조식 그림(RDKit, `results/figures/struct_*.png`)으로 보인다.

### manifest와 commit
- `results/espf.json`: 모든 결과 파일과 입력의 sha256, 코드 sha256, 판, SLURM job id.
- commit 대상: `analysis/espf/`(코드, `results/`, 그림)와 `docs/specs/ESPF.md`. `$EF` 아래 파일은 commit하지 않는다.
- `git push -u origin espf`. push한 HEAD를 보고서에 적어 다시 commit·push한다.

**여기서 멈춘다.**

---

## 11. STOP 조건

| 상황 | 행동 |
|---|---|
| 1절 시작 조건 실패 | 멈추고 보고 |
| P-1 … P-5, P-7 실패 | 멈추고 보고 |
| 사전 등록 파일이 commit되지 않았거나 sha256이 다른데 R·A를 시작하려 함 | 스크립트가 exit 3으로 멈춤 |
| R-1 … R-4 실패 (특히 R-1: ESPB 재현 실패) | 멈추고 보고(어느 후보·fold·타깃인지) |
| A-1 … A-6 실패 | 멈추고 보고(어느 unit인지) |
| C-1, C-2, C-4, E-0 실패 | 멈추고 보고 |
| 2-3절 밖의 코드 수정이 필요 | `DECISIONS.md`에 적고 보고한 뒤 승인을 받는다 |
| 커널 unit이 메모리 부족으로 죽음 | 같은 m으로 `--mem`만 늘려 재제출. **m을 줄이지 않는다**(사전 등록) |
| 48 h 벽에 걸린 job | 같은 명령으로 다시 제출(멱등). STOP 아님 |
| ESPF가 B0보다 낫거나 차이가 없음 | STOP 아님. 그대로 보고 |

---

## 12. 계산 규모와 제출 (`jobs/submit.sh`, 로그인 노드에서 한 번 실행)

| 묶음 | unit | 자원 (ESPB `submit_train.sh` 기준) | array |
|---|---|---|---|
| R (ESPB 재실행 + E-A 차) | EB 3모델 × 4타깃 × 5fold = 60 fit | `--cpus-per-task=48 --mem=160G` | 0-1 |
| A EB-Ridge (pool 전체) + S-1 | 20 + 20 | `--cpus-per-task=48 --mem=160G` | 0 |
| A EB-KRR | 20 | `--cpus-per-task=48 --mem=240G`(V_fam 거리 memmap 포함) | 0-1 |
| A EB-SVR | 20 (가장 오래 걸림: 칸 768개 × inner 4, V_fam 채점) | `--cpus-per-task=48 --mem=400G` | 0-3 |
| A EB-NN2, EB-NN4 | 40 (tune 1 + cv 4 + final 5 프로세스씩) | `--cpus-per-task=48 --mem=180G`, `ESPF_WORKERS=24` | 0-3 |
| S-2 (KRR, SVR, m = 2N, 최종만) | 40 | `--cpus-per-task=48 --mem=400G`, A의 KRR·SVR `afterok` | 0-1 |
| collect → compare → figures → report | — | `afterok` 사슬. collect는 unit이 비면 exit 2 | 각 1 |

- 합계 20칸 이하(예: 2 + 1 + 2 + 4 + 4 + 2 + 3 = 18). 넘으면 S-2 array를 `--dependency=afterany`로 뒤에 단다.
- 파티션은 `sinfo -p cpu1,cpu2 -o "%.9P %.6t %C"`로 idle CPU가 많은 쪽을 고른다.
- 로그인 노드에 남는 프로세스(poller, 반복 제출 루프)는 쓰지 않는다. 의존성 사슬과 array만 쓴다.
