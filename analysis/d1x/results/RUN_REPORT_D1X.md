# RUN_REPORT_D1X — 내부(양쪽 동시 치환) 반응 무작위 표본의 D1 방식 라벨

생성 2026-12-19 07:28:16 · 지시서 `docs/specs/D1X.md` · 브랜치 `d1x`

## 1. 실행 요약

| 항목 | 값 |
|---|---|
| commit (보고서 작성 시 HEAD) | `6590e7c8fe65` |
| push한 HEAD | (push 뒤 다시 적음) |
| $XRUN 수정 | 경로만 5개 파일 + 새 파일 (results/RUN_TREE_DIFF.patch); 고정 블록 바이트 동일 True |
| 기간 | 첫 worker 제출 2026-12-03T19:21:54+09:00 – 보고서 2026-12-19 07:28:16 |
| 제출 행 | 350 (첫 제출 350, 보충 0) |
| SLURM worker 잡 | 171개 |
| 사용 코어시간 (행별 timing.tsv + sp_coreh 합) | 17,779 |

## 2. 내부 목록 (Phase N)

| 항목 | 값 |
|---|---|
| cell | 128,000 (지시서 128,000) |
| 행 | 473,600 |
| N-1 D1 재현 | 3,220/3,220 cell, 5,705/5,705행 |
| N-2 / N-3 / N-4 | 통과 / 통과 / 통과 |
| N-5 입체 확인 단위 시험 | 통과 (400행, 157묶음) |

쌍극자별 내부 행 수

| 쌍극자 | 행 | cell |
|---|---|---|
| nitrile oxide | 64,000 | 25,600 |
| azide | 64,000 | 25,600 |
| azomethine ylide | 115,200 | 25,600 |
| nitrone | 115,200 | 25,600 |
| carbonyl ylide | 115,200 | 25,600 |

## 3. 표본 (Phase S·T)

| 쌍극자 | N_d | n_d | t_d | 상한 | 보충 회차 | 누적 제출 | ok | 부족분 |
|---|---|---|---|---|---|---|---|---|
| nitrile oxide | 64,000 | 48 | 41 | 103 | 0 | 48 | 48 | 0 |
| azide | 64,000 | 47 | 40 | 100 | 0 | 47 | 45 | 0 |
| azomethine ylide | 115,200 | 85 | 73 | 183 | 0 | 85 | 59 | 14 |
| nitrone | 115,200 | 85 | 73 | 183 | 0 | 85 | 74 | 0 |
| carbonyl ylide | 115,200 | 85 | 73 | 183 | 0 | 85 | 43 | 30 |

**D-33: 보충 생략.** 사용자 결정(2026-12-17)으로 Phase T(5-3 보충)를 하지 않았다. 표본은 첫 제출 350행뿐이다. 아래 k_d는 5-3 규칙이었다면 냈을 보충 행 수다 (`analysis/d1x/surrogate/results/T_skipped.csv`).

| 쌍극자 | n_d | 끝남 | ok_d | t_d | ok 비율 | 부족분 | k_d (내지 않음) |
|---|---|---|---|---|---|---|---|
| nitrile oxide | 48 | 48 | 48 | 41 | 1.0 | 0 | 0 |
| azide | 47 | 47 | 45 | 40 | 0.9574 | 0 | 0 |
| azomethine ylide | 85 | 85 | 59 | 73 | 0.6941 | 14 | 21 |
| nitrone | 85 | 85 | 74 | 73 | 0.8706 | 0 | 0 |
| carbonyl ylide | 85 | 85 | 43 | 73 | 0.5059 | 30 | 60 |

## 4. 분류

| 분류 | 건수 |
|---|---|
| ok | 269 |
| no_ts | 53 |
| gate_ts | 2 |
| stereo_mismatch | 17 |
| ref_fail | 0 |
| gate_label | 0 |
| engine_abnormal | 0 |
| infra_fail | 4 |
| pipeline | 5 |
| (진행 중·대기) | 0 |

쌍극자별 ok 비율 (D1 같은 20개 core와 나란히)

| 쌍극자 | 끝남 | ok | ok 비율 | D1 (같은 core) |
|---|---|---|---|---|
| nitrile oxide | 48 | 48 | 1.00 | 0.99 |
| azide | 47 | 45 | 0.96 | 0.97 |
| azomethine ylide | 85 | 59 | 0.69 | 0.79 |
| nitrone | 85 | 74 | 0.87 | 0.99 |
| carbonyl ylide | 85 | 43 | 0.51 | 0.51 |

골격별

| 골격 | ok | 끝남 |
|---|---|---|
| A | 44 | 66 |
| B | 151 | 165 |
| C | 36 | 39 |
| D | 38 | 80 |

부착 (R1/R2)별

| 부착 (R1/R2) | ok | 끝남 |
|---|---|---|
| direct/direct | 21 | 27 |
| direct/m | 21 | 27 |
| direct/o | 25 | 29 |
| direct/p | 14 | 20 |
| m/direct | 14 | 17 |
| m/m | 12 | 16 |
| m/o | 15 | 19 |
| m/p | 14 | 19 |
| o/direct | 12 | 19 |
| o/m | 22 | 26 |
| o/o | 23 | 30 |
| o/p | 6 | 9 |
| p/direct | 19 | 24 |
| p/m | 12 | 16 |
| p/o | 18 | 24 |
| p/p | 21 | 28 |

## 5. 게이트 잔차 (ok 행, |값| kcal/mol)

| 항목 | 중앙값 | 최대 |
|---|---|---|
| identity_residual_kcal | 1.78e-15 | 2.14e-10 |
| bond_reference_residual_kcal | 1.63e-08 | 3.14e-08 |
| eda_sum_minus_bond_kcal | 1.84e-03 | 3.25e-02 |
| channel_closure_residual_kcal | 1.84e-03 | 3.25e-02 |

- 라벨 게이트 탈락: 0건

## 6. 기준 구조 (Phase R)

| 항목 | 값 |
|---|---|
| 조각 중 D1 cr2 key와 일치 | 538/538 (100.0%) |
| 조각 1 (쌍극자) D1 / own | 269 / 0 |
| 조각 2 (쌍극자친화체) D1 / own | 269 / 0 |
| 두 조각 모두 D1 key | 269 |
| R-5 이 run 기준 − D1 E_min (kcal/mol) | {"n": 538, "p50": 0.02979891419200719, "p90": 0.24510353473132457, "p99": 3.205500399861117, "max": 5.535145888812478, "mean": 0.15745000877441226} |
| R-5 0.5 kcal/mol 넘게 낮은 행 | 1 |
| R-G1 / R-G2 | 통과 / 통과 |

## 7. 평가용·학습용 분할

**평가용(eval) 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다.**

| 쌍극자 | core | eval | train |
|---|---|---|---|
| azide | azide/A | 4 | 3 |
| azide | azide/B | 12 | 14 |
| azide | azide/C | 1 | 3 |
| azide | azide/D | 6 | 2 |
| azomethine ylide | azomethine ylide/A | 4 | 5 |
| azomethine ylide | azomethine ylide/B | 20 | 18 |
| azomethine ylide | azomethine ylide/C | 3 | 3 |
| azomethine ylide | azomethine ylide/D | 3 | 3 |
| carbonyl ylide | carbonyl ylide/A | 3 | 2 |
| carbonyl ylide | carbonyl ylide/B | 16 | 15 |
| carbonyl ylide | carbonyl ylide/C | 2 | 3 |
| carbonyl ylide | carbonyl ylide/D | 1 | 1 |
| nitrile oxide | nitrile oxide/A | 3 | 1 |
| nitrile oxide | nitrile oxide/B | 14 | 13 |
| nitrile oxide | nitrile oxide/C | 6 | 2 |
| nitrile oxide | nitrile oxide/D | 1 | 8 |
| nitrone | nitrone/A | 10 | 9 |
| nitrone | nitrone/B | 11 | 18 |
| nitrone | nitrone/C | 7 | 6 |
| nitrone | nitrone/D | 9 | 4 |

## 8. 순환 꼭짓점 (HH, XH, HY가 D1 cr2 ok로 있는 비율, cell 단위)

| 범위 | 네 꼭짓점 모두 |
|---|---|
| 전체 | 85.9% |
| eval | 85.3% |
| train | 86.5% |

- 빠진 꼭짓점 행 수: {'HH': 30, 'XH': 7, 'HY': 21}

## 9. 재실행·중간 점검

- §9.3 1회 재실행: 9건 (`$XRUN/RETRIES.md`)
- 중간 점검 1 (끝난 50행, 문턱 50): 해당 없음
- 중간 점검 2 (끝난 150행, 문턱 150): 해당 없음
- 중간 점검 3 (끝난 250행, 문턱 250): 해당 없음
- K-1 재현: 통과; K-2 smoke: 통과

## 10. 한계

- 실패는 무작위가 아닐 수 있다: ok 비율이 쌍극자·골격·치환기 조합에 따라 다르면(4절) ok 행은 내부 전체를 고르게 대표하지 않는다.
- 목표에 못 미친 쌍극자: azomethine ylide 14행 부족, carbonyl ylide 30행 부족.
- D1이 거울상 쌍 중 어느 쪽을 `product_smiles`로 적었는지는 DECISIONS D-18의 규칙으로 정했다. 에너지는 거울상끼리 같다.

## 예시 반응 구조식

![TX002286](figures/struct_TX002286.png)

`TX002286` nitrile oxide · OMe/Br · barrier -1.11 kcal/mol

![TX064563](figures/struct_TX064563.png)

`TX064563` azide · CF3/Bn · barrier 16.60 kcal/mol

![TX130634](figures/struct_TX130634.png)

`TX130634` azomethine ylide · F/Ts · barrier -28.24 kcal/mol

