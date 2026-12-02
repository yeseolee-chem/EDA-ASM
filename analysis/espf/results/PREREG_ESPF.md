# ESPF 사전 등록 (Phase G)

- 지시서: `docs/specs/ESPF.md` · 작성 2026-12-02 12:23:19 · R·A 제출 전에 commit한다.
- `ref_tfam.py`·`ef_train.py`는 이 파일과 `prereg_espf.json`이 HEAD에 commit되어 있고, json에 적힌 sha256이 현재 파일과 같을 때만 돈다(`prereg.gate`).
- 기준 모델은 B0(abl3). GNN3R2는 어떤 표·그림에도 넣지 않는다.

## 1. ESPB에서 바꾸는 점 (0-2)

| # | ESPB | ESPF | 이유 |
|---|---|---|---|
| F-1 | E-B 학습 짝 = 기준 짝(split json train 목록, fold당 약 6.7천) | 그 fit의 계열 pool(`$AB/P/fam_train_f<k>.parquet`); 모델별 사용 방식은 0-3 | B0와 같은 학습 짝 |
| F-2 | E-A(반응별 절대값) 학습 | 다시 학습하지 않음; ESPB unit 그대로, test 짝 예측만 T_fam으로 넓힘 | 같은 학습 반복 없음 |
| F-3 | 대표 선택 점수 = inner val 기준 짝 MAE | inner val 반응으로 만든 계열 안 모든 짝(V_fam) MAE | B0의 검증 짝과 같음 |
| F-4 | 평가 = P_main과 test_all | P_H와 T_fam | abl3와 같은 두 집합 |
| F-5 | 특징 scale = 학습 짝에서 | 그 fit의 pool 전체에서 | 같은 fit 안의 모든 모델이 같은 scale |

## 2. 모델별 pool 사용 방식 (0-3)

| 모델 | 학습 짝 | 근거 |
|---|---|---|
| EB-Ridge | pool 전체 | 선형이라 21만 × 46에서도 바로 풀린다 |
| EB-KRR, EB-SVR | fit마다 pool에서 m = N_fit개 무작위 비복원 추출(`rng([20261202, k, j])`, j = inner 0–3, 최종 4); 한 fit 안에서 모든 모델·타깃이 같은 표본 | m = N은 B0의 epoch당 짝 수이고 ESPB의 학습 짝 수와 거의 같다 |
| EB-NN2, EB-NN4 | B0의 epoch 규칙: 매 epoch pool에서 N_fit개를 새로 뽑는다(`rng([20261202, k, j, seed])`, 500 epoch × 1, batch 32, shuffle off) | B0와 같은 방식, ESPB NN과 같은 step 수 |
| S-1 | EB-Ridge를 m = N 표본(최종 fit, j = 4)으로 다시 학습(고른 alpha) | 보고만 |
| S-2 | EB-KRR·EB-SVR 고른 칸, 최종 fit만 m = 2N(`rng([20261202, k, 5])`) | 보고만 |

- NN tune(Hyperband, seed 23): 학습 = inner fold 0 pool의 고정 표본(= 커널 표본 (k, 0)), validation = 그 V_fam에서 무작위 10,000짝(`rng([20261202, k, 0, 99])`). cv: inner fold 4개, epoch 재추출, 점수 = V_fam 전체 MAE. final: seed 22, 23, 14, 1, 2, epoch 재추출, 예측 = 5개 평균.
- 짝 순서 뒤집기는 하지 않는다(E-B 모델은 구조적으로 반대칭). 점수·예측은 20,000짝씩 끊어 계산한다.
- 그 밖은 ESPB와 같다: feature ESPLEY46, GNN3R2 core 5-fold, inner GroupKFold(4, core) = `results/P_inner_folds.csv`, 모델 5종, grid(Ridge 8 · KRR 384 · SVR 768 칸, NN Hyperband `r6_nn.HB`), 전처리 `Scale`, seed(튜닝 23, cv 22, 최종 22·23·14·1·2), gate M-1 ≤ 1e-6.

## 3. 하지 않는 것 (0-4)

| 항목 | 이유 |
|---|---|
| B0, REF 재학습 | abl3 예측 그대로 |
| E-A 재학습 | F-2 |
| ESPB-REF의 NN 후보 재학습 | 비결정적; ESPB 대표는 4개 타깃 모두 EB-SVR |
| XGB, feature 효과와 구조 효과를 나누는 arm | ESPB 0-3과 같음 |
| 이전 결과 삭제 | 대체하는 이전 판이 없다 |
| GNN3R2 행 | 사용자 결정 2026-12-02: 기준 모델은 B0 |

## 4. 대표 선택 규칙 (7-2, test 점수 미사용)

- 후보: 타깃마다 ESPF-EA-{Ridge, KRR, SVR, NN2, NN4} + ESPF-EB-{Ridge, KRR, SVR, NN2, NN4} = 10개.
- 점수 = outer fold k마다 inner fold 4개의 V_fam MAE 평균 → 5 fold 평균. E-A는 `$EB/units/EA`의 inner OOF 반응 예측으로 V_fam 짝 차를 만들어 계산, E-B는 unit json의 고른 칸 V_fam MAE(NN은 cv 단계).
- 고르기 = 점수 최저. 동률이면 EA → EB, Ridge → KRR → SVR → NN2 → NN4 순서의 앞 것. `C_selection.csv`를 test 예측을 열기 전에 쓴다(C-4).

## 5. 비교 (8)

- E-0: 같은 함수(`gnn3.metrics.bootstrap_mae_difference`, core bootstrap 2000번, seed 20261019)로 다시 계산한 B0·REF의 P_H MAE와 T_fam MAE·d·CI = abl3 `E_primary.csv`·`E_secondary.csv`(≤ 1e-9).
- **주 비교(확증):** ESPF 대 B0, 집합 {P_H, T_fam} × 타깃 4개 = 8개 검정. d = MAE(ESPF) − MAE(B0), 95 % CI, r = d / MAE(B0)와 CI(같은 재추출), 양측 p. **Holm 보정 = 8개 전체.** 한 줄 해석 = Holm p < 0.05와 d의 부호("B0 lower" / "ESPF lower" / "차이 없음").
- **보조(설명용):** 2×2 표 {B0, REF, ESPF, ESPB-REF} × {P_H, T_fam} × 타깃 4개; Δ_GNN = MAE(B0) − MAE(REF), Δ_ESP = MAE(ESPF) − MAE(ESPB-REF), 상호작용 = Δ_ESP − Δ_GNN(같은 core 재표본); P_H 위치별·series별·para, T_fam series별; 0 예측 MAE와 개선율; 후보 표(ESPF 10 + ESPB 8); 민감도 S-1·S-2; 이행성 위반(abl3 X-2와 같은 셋). Holm은 묶음마다 따로.

| 결과 | 읽는 법 |
|---|---|
| 주 비교 8개 모두 "B0 lower" | 같은 학습 짝을 줘도 B0가 낮다 → B0의 우위는 학습 짝 차이 때문이 아니다 |
| 일부만 "B0 lower" | 그 집합·타깃에서만 B0가 낮다고 적는다 |
| "ESPF lower"가 하나라도 | 그대로 보고한다(STOP 아님). B0가 필요한 이유를 다시 논의해야 한다고 적는다 |
| Δ_ESP < 0 (CI가 0 미만) | 모든 짝 학습의 이득이 Espley-type에도 있다 |
| 상호작용 CI가 0을 포함 | 이득의 크기가 두 모델에서 다르다고 말할 수 없다 |

## 6. Phase P 통과값

- P-1 … P-5, P-7 통과: True; fit별 (N_fit, pool 행, 표본 m, V_fam 행): f0_j0: (5144, 165044, 5144, 60239), f0_j1: (5148, 164860, 5148, 60423), f0_j2: (5139, 174317, 5139, 50966), f0_j3: (5137, 171628, 5137, 53655), f0_j4: (6856, 225283, 6856, 0), f0_j5: (6856, 225283, 13712, 0), f1_j0: (5140, 158982, 5140, 56983), f1_j1: (5141, 157273, 5141, 58692), f1_j2: (5128, 168262, 5128, 47703), f1_j3: (5132, 163378, 5132, 52587), f1_j4: (6847, 215965, 6847, 0), f1_j5: (6847, 215965, 13694, 0), f2_j0: (5342, 174395, 5342, 54375), f2_j1: (5375, 169946, 5375, 58824), f2_j2: (5355, 167645, 5355, 61125), f2_j3: (5354, 174324, 5354, 54446), f2_j4: (7142, 228770, 7142, 0), f2_j5: (7142, 228770, 14284, 0), f3_j0: (5412, 173502, 5412, 55652), f3_j1: (5412, 168090, 5412, 61064), f3_j2: (5406, 172765, 5406, 56389), f3_j3: (5418, 173105, 5418, 56049), f3_j4: (7216, 229154, 7216, 0), f3_j5: (7216, 229154, 14432, 0), f4_j0: (4874, 158107, 4874, 54136), f4_j1: (4881, 156160, 4881, 56083), f4_j2: (4888, 158284, 4888, 53959), f4_j3: (4860, 164178, 4860, 48065), f4_j4: (6501, 212243, 6501, 0), f4_j5: (6501, 212243, 13002, 0)

## 7. 등록 파일 sha256

| 파일 | sha256 |
|---|---|
| `analysis/espf/ef_common.py` | `473f2dc104872b344a49a3f202a6303d8d52798482536a1ce259d37ea8e23311` |
| `analysis/espf/ref_tfam.py` | `196949074622bda588937ab757561c3e4453a0d3e56c1f6074ff8666f6e8e716` |
| `analysis/espf/ef_train.py` | `4a4a18f4ff005682574170590973f83a7ed3efbd4ba3063c730b0ba66f4f18ef` |
| `analysis/espf/collect.py` | `a7ccf2b726cd1f19e60ab4c708d3757ce51ff1766e5b417ab8976716250c0232` |
| `analysis/espf/compare.py` | `7333138a7625b1dc404b96dc2dbbf7a49896cc8c74391b268b464c88d2024c4d` |
| `analysis/espf/results/P_fits.csv` | `9c13240a6cfaffd9322483b3755937a86039a6dd12f1d7745cd52b2b8c165eac` |
| `analysis/espf/results/P_report.json` | `2f163468722107bd075ec05e6f12c0034f0bb578ac266e30d7cf210def1bbd11` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f0.parquet` | `f8eaa5e645ecf01f3268a4a248f2a7d39c95f5d601f49ace4917fe53c6c0d103` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f0.parquet` | `4f1cddfc6e3739a4da5f581bf840a1b4e43a7ec8c096ee7bd0babb8f19a0d419` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f1.parquet` | `0b89273c970edd1ce88ac7b5571c608bc90c5dd6547689c6d0ba1704fa2bafae` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f1.parquet` | `dcc726b504cbdc2c5ca452b0aba8378fa1ba9f263e59f025996f214ccaa23e22` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f2.parquet` | `1a767dbd31e5f5b28fdf29a7bcc01d8861b614246ce0d378f171bd2f1a7fc398` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f2.parquet` | `151d6ab1b773775b425b7bba448eae1814379234f8969faca893e386ccef12c9` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f3.parquet` | `006c8a29f5cbe6c882f55a85608e5214cfa0bc020966a778c511439204be8bc8` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f3.parquet` | `43361e18eb8382c767b18be2c2c0f28135feba8c443c6110c300f8bf18f0128f` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_train_f4.parquet` | `75a5bc9311ba478060711e0df0e9e90a90344afe4b6fb0dc9efa4068a7fdb79f` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/fam_test_f4.parquet` | `dbdfdede385730bfffa4c01d1acea59b432795ebac9de3fdd314dbdba9b8c91b` |
| `/gpfs/tmp_cpu2/yeseo1ee/abl3/P/families.parquet` | `57f4316cb3f048789e7d616d31ec5d5ae805adb414db03f5ca7ecabb56051939` |
| `/gpfs/tmp_cpu2/yeseo1ee/espb/P/X46.parquet` | `e9163ce9586e17be3ad937c7b4932fc2c9ea144e7419f5f5c7feec24b26c89b4` |
| `analysis/espb/results/P_inner_folds.csv` | `cf94c9c02b34615312bff7fb4928f994cd4f97e3416b45db8ccac718733255ee` |

## 8. 복사 기록 (2-2, 2-3)

| 원본 | 사본 | 원본 sha256 | 사본 sha256 | 바뀐 줄 |
|---|---|---|---|---|
| `analysis/espb/eb_common.py` | `analysis/espf/ef_common.py` | `51660eb1b322…` | `473f2dc10487…` | 242 |
| `analysis/espb/eb_train.py` | `analysis/espf/ef_train.py` | `8d13bdf846d3…` | `4a4a18f4ff00…` | 685 |
| `analysis/espb/prep.py` | `analysis/espf/prep.py` | `eedc98071c7f…` | `75959a0442fa…` | 281 |
| `analysis/espb/s0_start.py` | `analysis/espf/s0_start.py` | `aecea248657e…` | `a2f88f312be8…` | 232 |
| `analysis/espb/prereg.py` | `analysis/espf/prereg.py` | `63a920202980…` | `afa612afa3b1…` | 205 |
| `analysis/espb/collect.py` | `analysis/espf/collect.py` | `23f06897d90b…` | `a7ccf2b726cd…` | 372 |
| `analysis/abl3/compare.py` | `analysis/espf/compare.py` | `07cfe39e5a31…` | `7333138a7625…` | 587 |
| `analysis/abl3/figures.py` | `analysis/espf/figures.py` | `daf114ed6a8c…` | `9a507b8b1f14…` | 385 |
| `analysis/abl3/report.py` | `analysis/espf/report.py` | `f54a2a863b3a…` | `8926b19be765…` | 444 |
| `analysis/abl3/fake_units.py` | `analysis/espf/fake_units.py` | `cc62368e21fd…` | `7ce5f2e62966…` | 125 |
| `analysis/espb/jobs/env.sh` | `analysis/espf/jobs/env.sh` | `ccd70d036f13…` | `a4e53249070c…` | 21 |
| `analysis/espb/jobs/py.slurm` | `analysis/espf/jobs/py.slurm` | `9c4e9df67234…` | `b836d9865e6b…` | 7 |
| `analysis/espb/jobs/s0.slurm` | `analysis/espf/jobs/s0.slurm` | `434b47fa38c0…` | `e16788a245e7…` | 20 |

diff 전체: `results/COPY_DIFF.patch`. 결정·편차: `results/DECISIONS.md`.
