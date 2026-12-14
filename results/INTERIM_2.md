# INTERIM_2

생성 2026-10-07 04:21:10

대상 11596행 · 끝남 2348 · ok 2116 (끝난 것의 90.1%) · 진행 중 5576 · 대기 3672

## 분류

| 분류 | 건수 |
|---|---|
| ok | 2116 |
| no_ts | 93 |
| gate_ts | 1 |
| stereo_mismatch | 60 |
| ref_fail | 0 |
| gate_label | 0 |
| engine_abnormal | 0 |
| infra_fail | 0 |
| pipeline | 78 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 8.882e-16 | 2.497e-10 | 2108 |
| bond_reference_residual_kcal | 1.568e-08 | 3.143e-08 | 2108 |
| eda_sum_minus_bond_kcal | 1.723e-03 | 8.560e-02 | 2108 |
| channel_closure_residual_kcal | 1.723e-03 | 8.560e-02 | 2108 |

## 플래그

- flag_async: 37
- d2_below_min: 16
- audit_flags: 4

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 250 | 2096 |
| azomethine ylide | 527 | 2334 |
| carbonyl ylide | 404 | 2334 |
| nitrile oxide | 339 | 2096 |
| nitrone | 596 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 147 | 1045 |
| Ap | 197 | 808 |
| AppE | 183 | 645 |
| AppZ | 156 | 645 |
| B | 768 | 2570 |
| Bp | 330 | 1290 |
| C | 56 | 1045 |
| Cp | 49 | 405 |
| D | 129 | 1045 |
| Dp | 65 | 808 |
| DppC | 13 | 645 |
| DppT | 23 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 897 | 2956 |
| 2 | 492 | 2880 |
| 3 | 407 | 2880 |
| 4 | 320 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 37건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 9건: cannot match reactant geometries to the mapped SMILES**
- **같은 사유 pipeline 실패 14건: autodE exception: ValueError: RMSD must be computed between **
