# IMP3 실행 보고 — GNN3 성능을 올릴 수 있는 세 가지 방법을 각각 시험

- 지시서 `docs/specs/IMP3.md` · 브랜치 `imp3` · 결과 commit `1d85b3cb` · push한 HEAD `1d85b3cb`
- scratch `/gpfs/tmp_cpu2/yeseo1ee/imp3` (unit, 추가 짝 표), 결과 `analysis/imp3/results/`, manifest `results/imp3.json`, 사전 등록 `results/PREREG_IMP3.md`
- 기준: GNN3R2 CV 예측(반응 8,594, 짝 8,344, test 짝 8,175), 같은 core 5-fold 분할, 같은 채점 코드(`gnn3.metrics`). 한 번에 하나씩만 바꾼 arm 세 개: AP(학습 짝), EQ(원자 층), LC(학습 core 수).

## 1. 단계별 판정

| 단계 | 판정 | 비고 |
|---|---|---|
| 1 시작 조건 | 통과 | 1-1 … 1-10 |
| P 짝·분할 표 | 통과 | P-1 … P-7; 묶음 332, 기대값 일치 True |
| G 사전 등록 | 통과 | commit 뒤 학습, 등록 sha256 57개 = 현재 파일 |
| R0 재현 검사 | pass | R0-2 max abs Δyhat 0.00e+00 kcal/mol, GPU NVIDIA GeForce RTX 3090 |
| AP 학습 | 통과 | unit 5/5, gate 모두 통과 |
| EQ 학습 | 중단 | 8절 참조 |
| LC 학습 | 통과 | unit 45/45, gate 모두 통과 |
| C 모으기 | 통과 | C-1 … C-3, unit 50개, arm ['AP', 'LC'] |
| E 평가·비교 | 통과 | E-0 (GNN3R2 metrics 재현, 최대 차 4.4e-16) |
| F 그림 | 통과 | 3개 × PDF·PNG·CSV |

## 2. 주 비교 (사전 등록, P_main · 위치 all)

| arm | 타깃 | MAE GNN3 | MAE arm | d = arm − GNN3 (95 % CI) | p | Holm p | 판정 |
|---|---|---|---|---|---|---|---|
| AP | strain | 0.813 | 0.770 | -0.044 [-0.059, -0.028] | 0.001 | 0.004 | 개선 |
| AP | inter | 0.638 | 0.636 | -0.002 [-0.018, +0.018] | 0.743 | 0.743 | 차이 없음 |
| AP | solv | 0.509 | 0.500 | -0.009 [-0.018, +0.002] | 0.097 | 0.194 | 차이 없음 |
| AP | barrier | 0.747 | 0.703 | -0.043 [-0.057, -0.029] | 0.001 | 0.004 | 개선 |

- **AP 판정: 채택 후보** (barrier가 개선이고 나머지 세 채널에 악화가 없으면 채택 후보).
- **EQ: 중단**(8절).

- n = 6,978 기준 짝, core 44개. core bootstrap 2000번, seed 20261019. Holm은 arm마다 타깃 4개. d < 0이면 arm이 낮다.

## 3. 학습 곡선 (사전 등록, P_main · 위치 all)

| 비율 | core 수 | 짝 수 | strain | inter | solv | barrier |
|---|---|---|---|---|---|---|
| 25 % | 10.6 | 1,796 | 1.099 [1.044, 1.137] | 0.764 [0.743, 0.774] | 0.592 [0.582, 0.602] | 1.007 [0.948, 1.052] |
| 50 % | 20.8 | 3,556 | 0.923 [0.885, 0.971] | 0.681 [0.667, 0.693] | 0.538 [0.536, 0.541] | 0.855 [0.827, 0.897] |
| 75 % | 31.0 | 5,133 | 0.849 [0.833, 0.861] | 0.652 [0.651, 0.654] | 0.521 [0.518, 0.526] | 0.777 [0.758, 0.790] |
| 100 % | 41.2 | 6,709 | 0.813 | 0.638 | 0.509 | 0.747 |

| 타깃 | β (log–log 기울기) | R² | d75 (반복 0, 1, 2; CI가 0을 안 포함하면 *) | 판정 | core 2배 외삽 MAE |
|---|---|---|---|---|---|
| strain | 0.225 | 0.990 | +0.020, +0.047*, +0.041* | 아직 내려가는 중 | 0.687 |
| inter | 0.134 | 0.975 | +0.013*, +0.014*, +0.016* | 아직 내려가는 중 | 0.575 |
| solv | 0.112 | 0.980 | +0.010, +0.017*, +0.009 | 평평 | 0.467 |
| barrier | 0.225 | 0.993 | +0.012, +0.035*, +0.043* | 아직 내려가는 중 | 0.631 |

- 25–75 %는 반복 3개의 평균 [최소, 최대]; 100 % = GNN3R2 CV. d75 = MAE(LC75_r) − MAE(GNN3), core bootstrap 95 % CI. 판정(barrier 기준): 반복 3개 중 2개 이상이 d75 > 0이고 CI가 0을 포함하지 않으면 "아직 내려가는 중". **외삽값은 외삽이며 측정값이 아니다.**

## 4. 보조 비교 (설명용)

**0 예측 대비 개선율** (P_main; 1 − MAE / MAE(0))

| 부분 | 타깃 | MAE(0) | GNN3 | AP |
|---|---|---|---|---|
| all | strain | 1.599 | 0.813 (49.1 %) | 0.770 (51.9 %) |
| all | inter | 1.215 | 0.638 (47.5 %) | 0.636 (47.7 %) |
| all | solv | 0.723 | 0.509 (29.7 %) | 0.500 (30.9 %) |
| all | barrier | 1.460 | 0.747 (48.8 %) | 0.703 (51.8 %) |
| para | strain | 0.638 | 0.387 (39.4 %) | 0.360 (43.5 %) |
| para | inter | 0.519 | 0.387 (25.5 %) | 0.388 (25.3 %) |
| para | solv | 0.424 | 0.314 (25.9 %) | 0.306 (27.8 %) |
| para | barrier | 0.670 | 0.360 (46.3 %) | 0.332 (50.4 %) |

**수축 기울기** (P_main, y에 대한 yhat의 OLS 기울기; 1이면 수축 없음)

| 타깃 | GNN3 | AP |
|---|---|---|
| strain | 0.710 | 0.727 |
| inter | 0.603 | 0.608 |
| solv | 0.465 | 0.488 |
| barrier | 0.694 | 0.720 |

**Pearson r · 부호 정확도** (P_main all; 부호는 |y| ≥ 1 kcal/mol 짝)

| 타깃 | GNN3 r / 부호 | AP r / 부호 |
|---|---|---|
| strain | 0.856 / 0.903 | 0.868 / 0.918 |
| inter | 0.778 / 0.936 | 0.784 / 0.928 |
| solv | 0.684 / 0.835 | 0.695 / 0.832 |
| barrier | 0.857 / 0.897 | 0.869 / 0.908 |

**계열 안 장벽 순위** (`M.ranking_table`, P_sens_ref)

| 범위 | 모델 | 계열 수 | top-1 (무작위) | top-3 (무작위) | Spearman 중앙값 |
|---|---|---|---|---|---|
| para | GNN3 | 100 | 0.670 (0.053) | 0.810 (0.160) | 0.904 |
| all | GNN3 | 398 | 0.530 (0.058) | 0.802 (0.174) | 0.802 |
| para | AP | 100 | 0.680 (0.053) | 0.800 (0.160) | 0.930 |
| all | AP | 398 | 0.543 (0.058) | 0.774 (0.174) | 0.825 |

**arm 대 GNN3, 집합·부분별** (설명용; Holm은 각 행 묶음의 타깃 4개 안에서, 방향은 주 비교와 같은 규칙으로 읽은 것이며 등록된 판정이 아니다)

| arm | 집합 | 부분 | 타깃 | n | MAE GNN3 | MAE arm | d (95 % CI) | Holm p | 방향 (설명용) |
|---|---|---|---|---|---|---|---|---|---|
| AP | test_all | all | strain | 8,175 | 0.854 | 0.805 | -0.048 [-0.065, -0.033] | 0.004 | 개선 |
| AP | test_all | all | inter | 8,175 | 0.641 | 0.635 | -0.006 [-0.021, +0.013] | 0.505 | 차이 없음 |
| AP | test_all | all | solv | 8,175 | 0.501 | 0.491 | -0.010 [-0.020, -0.000] | 0.082 | 차이 없음 |
| AP | test_all | all | barrier | 8,175 | 0.790 | 0.743 | -0.046 [-0.060, -0.032] | 0.004 | 개선 |
| AP | test_all | para | strain | 2,124 | 0.404 | 0.383 | -0.022 [-0.040, -0.007] | 0.021 | 개선 |
| AP | test_all | para | inter | 2,124 | 0.387 | 0.386 | -0.001 [-0.023, +0.025] | 0.916 | 차이 없음 |
| AP | test_all | para | solv | 2,124 | 0.309 | 0.299 | -0.009 [-0.033, +0.013] | 0.824 | 차이 없음 |
| AP | test_all | para | barrier | 2,124 | 0.374 | 0.351 | -0.024 [-0.042, -0.008] | 0.008 | 개선 |
| AP | P_main | p | strain | 1,839 | 0.387 | 0.360 | -0.026 [-0.046, -0.008] | 0.004 | 개선 |
| AP | P_main | p | inter | 1,839 | 0.387 | 0.388 | +0.001 [-0.021, +0.028] | 0.991 | 차이 없음 |
| AP | P_main | p | solv | 1,839 | 0.314 | 0.306 | -0.008 [-0.032, +0.014] | 0.982 | 차이 없음 |
| AP | P_main | p | barrier | 1,839 | 0.360 | 0.332 | -0.028 [-0.045, -0.012] | 0.006 | 개선 |
| AP | P_main | m | strain | 1,879 | 0.351 | 0.338 | -0.013 [-0.033, +0.002] | 0.38 | 차이 없음 |
| AP | P_main | m | inter | 1,879 | 0.425 | 0.431 | +0.007 [-0.012, +0.031] | 1 | 차이 없음 |
| AP | P_main | m | solv | 1,879 | 0.298 | 0.304 | +0.006 [-0.004, +0.020] | 0.789 | 차이 없음 |
| AP | P_main | m | barrier | 1,879 | 0.320 | 0.316 | -0.004 [-0.019, +0.008] | 1 | 차이 없음 |
| AP | P_main | o | strain | 1,708 | 0.921 | 0.860 | -0.061 [-0.090, -0.032] | 0.004 | 개선 |
| AP | P_main | o | inter | 1,708 | 0.810 | 0.812 | +0.002 [-0.021, +0.026] | 0.863 | 차이 없음 |
| AP | P_main | o | solv | 1,708 | 0.624 | 0.610 | -0.014 [-0.028, -0.001] | 0.056 | 차이 없음 |
| AP | P_main | o | barrier | 1,708 | 0.935 | 0.851 | -0.084 [-0.117, -0.055] | 0.004 | 개선 |
| AP | P_main | direct | strain | 1,552 | 1.761 | 1.679 | -0.082 [-0.134, -0.027] | 0.036 | 개선 |
| AP | P_main | direct | inter | 1,552 | 1.005 | 0.983 | -0.022 [-0.046, +0.006] | 0.108 | 차이 없음 |
| AP | P_main | direct | solv | 1,552 | 0.868 | 0.848 | -0.021 [-0.040, +0.000] | 0.104 | 차이 없음 |
| AP | P_main | direct | barrier | 1,552 | 1.515 | 1.449 | -0.065 [-0.110, -0.015] | 0.042 | 개선 |
| AP | P_main | R1 | strain | 4,860 | 0.772 | 0.726 | -0.046 [-0.066, -0.027] | 0.004 | 개선 |
| AP | P_main | R1 | inter | 4,860 | 0.532 | 0.518 | -0.014 [-0.026, -0.003] | 0.022 | 개선 |
| AP | P_main | R1 | solv | 4,860 | 0.400 | 0.385 | -0.015 [-0.025, -0.005] | 0.008 | 개선 |
| AP | P_main | R1 | barrier | 4,860 | 0.701 | 0.655 | -0.046 [-0.062, -0.031] | 0.004 | 개선 |
| AP | P_main | R2 | strain | 2,118 | 0.909 | 0.872 | -0.037 [-0.071, -0.002] | 0.123 | 차이 없음 |
| AP | P_main | R2 | inter | 2,118 | 0.881 | 0.905 | +0.024 [-0.019, +0.086] | 0.704 | 차이 없음 |
| AP | P_main | R2 | solv | 2,118 | 0.757 | 0.764 | +0.007 [-0.018, +0.035] | 0.704 | 차이 없음 |
| AP | P_main | R2 | barrier | 2,118 | 0.852 | 0.815 | -0.037 [-0.065, -0.008] | 0.056 | 차이 없음 |
| AP | test_all | anchor | strain | 1,197 | 1.088 | 1.012 | -0.075 [-0.133, -0.024] | 0.012 | 개선 |
| AP | test_all | anchor | inter | 1,197 | 0.656 | 0.632 | -0.024 [-0.062, +0.006] | 0.254 | 차이 없음 |
| AP | test_all | anchor | solv | 1,197 | 0.456 | 0.437 | -0.019 [-0.052, +0.008] | 0.254 | 차이 없음 |
| AP | test_all | anchor | barrier | 1,197 | 1.039 | 0.976 | -0.063 [-0.111, -0.021] | 0.012 | 개선 |

## 5. 계산 비용

| arm | 모델 | unit 수 | wall 합(h) | fit 합(h) | 고른 칸 | best_epoch | 가중치 4x64 | 가중치 4x128 | 가중치 6x64 | 가중치 6x128 | 초/epoch 4x64 | 초/epoch 4x128 | 초/epoch 6x64 | 초/epoch 6x128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AP | AP | 5 | 9.1 | 9.0 | {"4x64": 3, "6x128": 1, "4x128": 1} | [47, 17, 37, 39, 36] | 205,701 | 771,845 | 268,549 | 1,012,229 | 9.9 | 14.5 | 14.7 | 21.6 |
| LC | LC25_r0 | 5 | 0.8 | 0.8 | {"6x64": 2, "4x128": 2, "4x64": 1} | [37, 25, 32, 14, 31] | 205,701 | 771,845 | 268,549 | 1,012,229 | 1.0 | 1.4 | 1.4 | 2.1 |
| LC | LC25_r1 | 5 | 1.1 | 1.1 | {"4x128": 4, "6x128": 1} | [48, 33, 48, 32, 32] | 205,701 | 771,845 | 268,549 | 1,012,229 | 1.0 | 1.4 | 1.4 | 2.1 |
| LC | LC25_r2 | 5 | 1.2 | 1.1 | {"6x128": 3, "6x64": 2} | [50, 28, 66, 11, 26] | 205,701 | 771,845 | 268,549 | 1,012,229 | 1.0 | 1.4 | 1.4 | 2.1 |
| LC | LC50_r0 | 5 | 2.7 | 2.7 | {"6x64": 2, "4x64": 1, "6x128": 1, "4x128": 1} | [72, 53, 37, 29, 30] | 205,701 | 771,845 | 268,549 | 1,012,229 | 2.3 | 3.3 | 3.4 | 4.9 |
| LC | LC50_r1 | 5 | 2.5 | 2.5 | {"6x64": 3, "4x128": 2} | [38, 29, 41, 28, 57] | 205,701 | 771,845 | 268,549 | 1,012,229 | 2.3 | 3.3 | 3.3 | 4.8 |
| LC | LC50_r2 | 5 | 3.2 | 3.2 | {"6x128": 3, "4x128": 1, "6x64": 1} | [56, 57, 37, 31, 72] | 205,701 | 771,845 | 268,549 | 1,012,229 | 2.2 | 3.2 | 3.2 | 4.7 |
| LC | LC75_r0 | 5 | 6.2 | 6.1 | {"4x64": 2, "6x128": 2, "6x64": 1} | [71, 147, 40, 56, 36] | 205,701 | 771,845 | 268,549 | 1,012,229 | 3.3 | 4.7 | 4.8 | 7.0 |
| LC | LC75_r1 | 5 | 4.3 | 4.2 | {"4x128": 3, "6x64": 2} | [59, 51, 55, 46, 20] | 205,701 | 771,845 | 268,549 | 1,012,229 | 3.5 | 5.1 | 5.2 | 7.6 |
| LC | LC75_r2 | 5 | 5.8 | 5.8 | {"6x128": 2, "6x64": 1, "4x128": 1, "4x64": 1} | [79, 77, 61, 44, 80] | 205,701 | 771,845 | 268,549 | 1,012,229 | 3.4 | 4.9 | 5.0 | 7.3 |

- GPU: ['NVIDIA GeForce RTX 3090']. 초/epoch는 튜닝 fit(inner_train)의 평균, AP는 epoch당 step이 2배. unit별 값은 `results/C_units.csv`.

## 6. gate 값

| gate | 값 | 판정 |
|---|---|---|
| P-2 | 묶음 332 (기대 332); fold별 추가 짝 {'0': 144271, '1': 139262, '2': 146548, '3': 147643, '4': 133955} (기대 {0: 144271, 1: 139262, 2: 146548, 3: 147643, 4: 133955}) | 보고 (일치 True) |
| P-3 (AP-1) | max abs 차 1.9e-14 (≤ 1e-9) | 통과 |
| P-4 (AP-2) | test 반응 겹침 0, a = b 0 | 통과 |
| P-5 | 학습 core {'0': 42, '1': 42, '2': 40, '3': 43, '4': 39} | 통과 |
| P-6 · P-7 | split 45개 | 통과 |
| R0-1 | 고른 칸 {'n_layers': 6, 'width': 64}, best_epoch 18 (GNN3R2 {'n_layers': 6, 'width': 64}, 18) | 통과 |
| R0-2 | max abs Δyhat 0.00e+00, max abs Δsd 0.00e+00 (≤ 1e-6) | 통과 |
| R0-3 | MAE 차 {'barrier': 0.0, 'inter': 0.0, 'solv': 0.0, 'strain': 0.0} (≤ 0.005) | 통과 |
| R0 GPU | NVIDIA GeForce RTX 3090 (GNN3R2: NVIDIA GeForce RTX 3090) | 판정 pass |
| AP-3 (AP) | unit 5개  | 통과 |
| AP-4 (AP) | unit 5개 max abs Δsy 0.0e+00 | 통과 |
| AP-5 (AP) | unit 5개 M-1 최대 0.0e+00 kcal/mol | 통과 |
| LC-M1 (LC) | unit 45개 M-1 최대 0.0e+00 kcal/mol | 통과 |
| EQ-1 (학습 전, cpu) | max 변화 3.9e-15 kcal/mol, 반사 127개 반응 | 통과 |
| EQ-2 | 말단 원자 30° 회전: EQ r 변화 8.10e-03, GNN3 0.00e+00 (원자 2, H False) | 통과 |
| EQ GPU 결정론 | 2 epoch 재실행 max abs Δ 0.0e+00, bit-identical True, warn_only False | 통과 |
| E-0 | GNN3R2 metrics 재현 최대 차 4.4e-16 (≤ 1e-12) | 통과 |

## 7. 결정 요약 (`results/DECISIONS.md`)

| # | 상황 | 고른 것 |
|---|---|---|
| DEC-1 | S0 job 스크립트가 2-1절 표에 없다 | (a) `jobs/s0.slurm` (ESPB·GNN3R2의 s0 job과 같은 방식: origin/espb fetch, 디스크 여유 측정, reactot로 `s0_start.py`) |
| DEC-2 | EQ 층의 이웃 합을 결합 목록 + `index_add_`로 모으는데(7-2), CUDA `index_add_`는 기본적으로 비결정적이다 | (a) |
| DEC-3 | unit gate(R0-1…3, AP-3…5, EQ-1…4)의 기록 위치 | (b) `$IM/units/<이름>.gates.json`; R0는 `results/R0_check.json`, EQ 학습 전 검사는 `results/EQ_selftest.json`; `collect.py`가 `results/C_units.csv`·`C_report.json`에 모은다 |
| DEC-4 | PaiNN 원형에는 LayerNorm이 없고 GNN3 층에는 있다 (7-2) | (a) 지시서대로 스칼라에만 |
| DEC-5 | P-3 표본 seed "20261130"이 fold마다 같은 seed인지 한 생성기를 이어 쓰는지 불명확 | (a) |
| DEC-6 | 사전 등록 전 코드 검증 수단 | (a) |
| DEC-7 | AP 추가 짝 가운데 기존 학습 짝과 같은 (a, b) 조합이 있을 수 있다(anchor 반응이 a_q인 경우) | (a) 지시서 4-1에 제거 규칙이 없다; 개수만 `P_report.json`(P-4 `extra_equal_to_a_training_pair`)에 적는다 |
| DEC-8 | EQ 메시지의 방향: 결합 (i, j)마다 양방향 edge | (a) 인접 행렬이 대칭이므로 (i, j)·(j, i) 둘 다 edge |
| DEC-9 | 보조 비교의 "anchor 짝" 집합 | (a) |
| DEC-10 | 9-2절 표 3종(E_metrics, E_rank, E_breakdown)에 cause 표가 없다 | (a) |
| DEC-11 | AP·EQ·LC 배열의 fold 지정 | — |
| DEC-12 | R0 job의 `--selftest`와 `CTRL`을 한 job에서 ':::'로 잇는다 | selftest가 실패하면 CTRL과 뒤 array가 모두 멈춘다 |
| DEC-13 | C·E·F·R 코드(collect, compare, figures, report)는 학습이 끝나야 처음 돈다 | (a) `fake_units.py`가 GNN3R2 CV 예측 + seed 잡음으로 가짜 unit을 `$IM/smoke/fake_units`에 만들고, `IMP3_UNITS`·`IMP3_RESULTS` 환경 변수로 입력·출력을 `$IM/smoke/`로 돌려 네 스크립트를 돌린다. 가짜 결과는 어디에도 쓰지 않는다 |
| DEC-14 | `im_common.RES`를 둘로 나눈다 | `RES_FIXED` = 학습 전에 만드는 commit 입력(S0, P, lc_splits, 사전 등록, R0, EQ selftest), `RES` = C/E/F/R 출력(`IMP3_RESULTS`로만 바꿀 수 있음, 기본은 같은 폴더) |
| DEC-15 | `gnn3.data.PairDataset`이 라벨 파일을 `B_label_report.json`의 **절대 경로**(gnn3r2 worktree)로 찾아 이 worktree에서는 항상 실패한다(smoke job 1104650) | (a) |
| DEC-16 | 사전 등록 전 코드 검토(검토자 6 + 반박자 2/건)에서 확인된 결함 | 고쳤다: (R-1) Phase P의 arm gate(P-3/4 → AP, P-5~7 → LC) 실패가 전체를 막았다 → `prep.py`는 P-1만 차단 gate로 두고 `arms_stopped`를 적으며 exit 0, `prereg.py write`는 P-1만 요구, `train_unit.py`는 중단된 arm을 거부(exit 3); (R-2) fit 캐시가 코드 버전과 고른 칸을 몰랐다 → 지문에 `im_training.py`(EQ는 `eq_model.py`도)의 sha256을 넣고, final fit 기록에 cell을 적어 지금 고른 (cell, best_epoch)와 비교, 다르면 TrainingError; (R-3) 원본 함수(seed_everything, identity_penalty_loss, swap_pair_order, iterate_training_batches, check_antisymmetry, check_no_leak, predictions_kcal)를 복사 대신 `gnn3.training`에서 import(3-3 마지막 줄); (R-4) TrainingError가 traceback으로 끝나 gate 파일이 없었다 → `<unit>.gates.json`에 ok false로 적고 exit 3; (R-5) EQ selftest의 EQ-1·EQ-2를 CPU float64로(7-3), GPU 2-epoch fit은 결정론 확인용으로 별도; (R-6) `CUBLAS_WORKSPACE_CONFIG`는 `--arm EQ`/`--arm=EQ`에만 두고 다른 arm은 상속값을 지움; warn_only 모드는 경고를 보이게 하고 `environment()`에 기록; (R-7) `P_report.json`(timestamp 포함)은 등록 sha256에서 빼고 내용 파일만 등록, `prep.current()`는 입력 sha256도 확인; (R-8) `compare.py`: P_main para 묶음 중복 제거, 학습 곡선 점의 비율 라벨을 반복문에서 모음, 비용 표를 (arm, model) 한 줄 + 칸별 열로; (R-9) `report.py`: C/E가 없는 중단 경로에서도 1·6·8절을 쓰고, 보조 표의 판정 열을 "방향(설명용)"으로, arm 행의 비고를 조건에 맞게; (R-10) fig2의 외삽 구간을 점선·빈 원·"extrapolation, not measured"로 구분; (R-11) `submit_train.sh`에 squeue 칸 수 검사, 로그인 노드 mkdir 제거; `run.slurm`의 추가 주석 줄 제거; `--units` 이름 검증 |
| DEC-17 | 사전 등록 뒤 코드를 고쳐 다시 등록할 때 끝난 unit의 처리 | 지문에 코드 sha256이 들어가므로 캐시된 fit은 스스로 거부된다(TrainingError). 영향을 받는 unit은 `train_unit.py --replace-stale`로 다시 낸다: 지문이 다른 unit 파일(`<이름>.json`·`.parquet`·`__seed*.pt`·`.gates.json`·fit 캐시 폴더)을 `$IM/units/stale/<이름>__<시각>/`으로 옮기고 다시 학습한다(지문이 같으면 캐시 그대로) |
| DEC-18 | 2026-11-30 22:38·22:46: EQ fold 0·1의 튜닝 칸 4×128이 epoch 25·36에서 loss가 무한대로 발산(`training loss not finite`). 4×64 칸은 정상(val 0.332·0.406, EQ-1 통과). PaiNN식 벡터 경로에 정규화가 없어(7-2, DEC-4) 넓은 모델이 공통 규칙(lr 1e-3)에서 불안정하다. 원래 코드는 비유한 loss를 TrainingError로 STOP | (a) |
| DEC-19 | DEC-18의 코드 수정은 AP 1–4가 돌고 EQ 3–4·LC 0–4가 대기 중일 때 했다. 그 뒤 시작한 EQ 3·LC 0–4 task는 사전 등록 gate(`im_training.py`·`train_unit.py` sha256 불일치)에서 exit 3으로 멈췄고, collect·compare·report는 의존성 무효로 지워졌다 | gate가 의도대로 등록되지 않은 코드의 학습을 막은 것이므로 결과 손실은 없다(시작도 안 한 unit). 수리 사슬 `jobs/submit_repair.sh`: R0′(selftest ::: CTRL `--replace-stale`) → EQ′·LC′ array(`--replace-stale`, afterok R0′) → collect(afterok AP 1105250 : EQ′ : LC′) → compare → figures ::: report. 교훈: 등록 파일을 고칠 때는 대기 중인 array task가 gate에서 죽는다 — 수정 전에 대기 task를 비우거나(이번처럼) 수리 사슬에서 다시 낸다 |
| DEC-20 | 2026-12-01 00:41 (job 1105864_2 = 수리 사슬 EQ′ fold 2): 튜닝 칸 4×128·6×128이 발산해 제외되고 6×64(val 0.4178, epoch 47)가 뽑혔는데, **최종 fit(seed 20261019)이 epoch 10에서 발산**했다(`training loss not finite`). DEC-18 규칙: "최종 fit이 발산하면 unit 실패(EQ 중단)" | (a) |

## 8. 중단한 arm

- EQ: collect에서 제외(`--arms AP,LC`). unit gate 실패: EQ__f2 (DivergenceError: training loss not finite at epoch 10 (cell {'n_layers': 6, 'width': 64})); EQ__f4 (DivergenceError: training loss not finite at epoch 62 (cell {'n_layers': 4, 'width': 128})). 사유는 DECISIONS.md(DEC-18, DEC-20).

## 9. 그림 (`results/figures/`)

- `fig1_arms` — 타깃 4개 × (GNN3, AP, EQ)의 P_main MAE 막대, core bootstrap 95 % CI, 값 라벨, arm별 d와 Holm p
- `fig2_learning_curve` — 타깃 4개 small multiples: 학습 core 수(log) 대 P_main MAE(log), 반복별 점, 평균선, log–log 직선, 100 % 점(GNN3R2), core 2배 외삽(빈 원, 측정값 아님), 0 예측 점선
- `fig3_parity` — P_main barrier ΔΔ: DFT 대 예측, 패널 GNN3 / AP / EQ, y = x선, ±1 kcal/mol 띠, MAE와 r

