# INTERIM_1

생성 2026-10-06 18:56:53

대상 11596행 · 끝남 301 · ok 235 (끝난 것의 78.1%) · 진행 중 5623 · 대기 5672

## 분류

| 분류 | 건수 |
|---|---|
| ok | 235 |
| no_ts | 20 |
| gate_ts | 0 |
| stereo_mismatch | 10 |
| ref_fail | 0 |
| gate_label | 0 |
| engine_abnormal | 0 |
| infra_fail | 0 |
| pipeline | 36 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 8.882e-16 | 7.134e-11 | 227 |
| bond_reference_residual_kcal | 1.566e-08 | 3.079e-08 | 227 |
| eda_sum_minus_bond_kcal | 1.222e-03 | 1.919e-02 | 227 |
| channel_closure_residual_kcal | 1.222e-03 | 1.919e-02 | 227 |

## 플래그

- flag_async: 6
- d2_below_min: 2

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 23 | 2096 |
| azomethine ylide | 67 | 2334 |
| carbonyl ylide | 55 | 2334 |
| nitrile oxide | 24 | 2096 |
| nitrone | 66 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 7 | 1045 |
| Ap | 15 | 808 |
| AppE | 21 | 645 |
| AppZ | 17 | 645 |
| B | 84 | 2570 |
| Bp | 65 | 1290 |
| C | 1 | 1045 |
| Cp | 1 | 405 |
| D | 8 | 1045 |
| Dp | 12 | 808 |
| DppC | 1 | 645 |
| DppT | 3 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 208 | 2956 |
| 2 | 13 | 2880 |
| 3 | 3 | 2880 |
| 4 | 11 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 19건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 4건: autodE exception: ValueError: RMSD must be computed between **
