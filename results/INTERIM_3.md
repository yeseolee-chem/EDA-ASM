# INTERIM_3

생성 2026-10-07 09:10:57

대상 11596행 · 끝남 4344 · ok 3975 (끝난 것의 91.5%) · 진행 중 5580 · 대기 1672

## 분류

| 분류 | 건수 |
|---|---|
| ok | 3975 |
| no_ts | 154 |
| gate_ts | 5 |
| stereo_mismatch | 108 |
| ref_fail | 0 |
| gate_label | 1 |
| engine_abnormal | 0 |
| infra_fail | 0 |
| pipeline | 101 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 9.992e-16 | 2.675e-10 | 3967 |
| bond_reference_residual_kcal | 1.569e-08 | 3.198e-08 | 3967 |
| eda_sum_minus_bond_kcal | 1.774e-03 | 9.806e-02 | 3967 |
| channel_closure_residual_kcal | 1.774e-03 | 9.806e-02 | 3967 |

## 라벨 게이트 탈락 (독립 검사 포함)

- T11092: status=eda_sum_mismatch failed_gates=[] audit=[] uniformity=[]

## 플래그

- flag_async: 71
- d2_below_min: 26
- audit_flags: 4

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 555 | 2096 |
| azomethine ylide | 930 | 2334 |
| carbonyl ylide | 665 | 2334 |
| nitrile oxide | 698 | 2096 |
| nitrone | 1127 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 338 | 1045 |
| Ap | 347 | 808 |
| AppE | 325 | 645 |
| AppZ | 309 | 645 |
| B | 1304 | 2570 |
| Bp | 634 | 1290 |
| C | 180 | 1045 |
| Cp | 110 | 405 |
| D | 258 | 1045 |
| Dp | 113 | 808 |
| DppC | 25 | 645 |
| DppT | 32 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 1379 | 2956 |
| 2 | 983 | 2880 |
| 3 | 903 | 2880 |
| 4 | 710 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 49건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 4건: autodE exception: CouldNotGetProperty: Could not get energy**
- **같은 사유 pipeline 실패 11건: cannot match reactant geometries to the mapped SMILES**
- **같은 사유 pipeline 실패 3건: ValueError: No matching found**
- **같은 사유 pipeline 실패 15건: autodE exception: ValueError: RMSD must be computed between **
