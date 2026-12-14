# INTERIM_5

생성 2026-10-07 23:24:50

대상 11596행 · 끝남 8828 · ok 8045 (끝난 것의 91.1%) · 진행 중 1870 · 대기 898

## 분류

| 분류 | 건수 |
|---|---|
| ok | 8045 |
| no_ts | 349 |
| gate_ts | 42 |
| stereo_mismatch | 250 |
| ref_fail | 1 |
| gate_label | 1 |
| engine_abnormal | 1 |
| infra_fail | 2 |
| pipeline | 137 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 1.332e-15 | 2.854e-10 | 8037 |
| bond_reference_residual_kcal | 1.569e-08 | 3.199e-08 | 8037 |
| eda_sum_minus_bond_kcal | 1.930e-03 | 9.806e-02 | 8037 |
| channel_closure_residual_kcal | 1.930e-03 | 9.806e-02 | 8037 |

## 라벨 게이트 탈락 (독립 검사 포함)

- T11092: status=eda_sum_mismatch failed_gates=[] audit=[] uniformity=[]

## 플래그

- flag_async: 161
- d2_below_min: 50
- audit_flags: 5

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 1589 | 2096 |
| azomethine ylide | 1507 | 2334 |
| carbonyl ylide | 1127 | 2334 |
| nitrile oxide | 1679 | 2096 |
| nitrone | 2143 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 838 | 1045 |
| Ap | 731 | 808 |
| AppE | 580 | 645 |
| AppZ | 540 | 645 |
| B | 2049 | 2570 |
| Bp | 1085 | 1290 |
| C | 847 | 1045 |
| Cp | 348 | 405 |
| D | 500 | 1045 |
| Dp | 381 | 808 |
| DppC | 69 | 645 |
| DppT | 77 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 2203 | 2956 |
| 2 | 1961 | 2880 |
| 3 | 1978 | 2880 |
| 4 | 1903 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 59건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 10건: autodE exception: CouldNotGetProperty: Could not get energy**
- **같은 사유 pipeline 실패 15건: cannot match reactant geometries to the mapped SMILES**
- **같은 사유 pipeline 실패 22건: autodE exception: ValueError: RMSD must be computed between **
- **같은 사유 pipeline 실패 7건: ValueError: No matching found**
