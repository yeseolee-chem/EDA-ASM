# INTERIM_4

생성 2026-10-07 19:48:35

대상 11596행 · 끝남 8116 · ok 7424 (끝난 것의 91.5%) · 진행 중 2562 · 대기 918

## 분류

| 분류 | 건수 |
|---|---|
| ok | 7424 |
| no_ts | 303 |
| gate_ts | 29 |
| stereo_mismatch | 224 |
| ref_fail | 1 |
| gate_label | 1 |
| engine_abnormal | 1 |
| infra_fail | 2 |
| pipeline | 131 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 1.332e-15 | 2.854e-10 | 7416 |
| bond_reference_residual_kcal | 1.568e-08 | 3.199e-08 | 7416 |
| eda_sum_minus_bond_kcal | 1.917e-03 | 9.806e-02 | 7416 |
| channel_closure_residual_kcal | 1.917e-03 | 9.806e-02 | 7416 |

## 라벨 게이트 탈락 (독립 검사 포함)

- T11092: status=eda_sum_mismatch failed_gates=[] audit=[] uniformity=[]

## 플래그

- flag_async: 138
- d2_below_min: 44
- audit_flags: 4

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 1438 | 2096 |
| azomethine ylide | 1402 | 2334 |
| carbonyl ylide | 1053 | 2334 |
| nitrile oxide | 1528 | 2096 |
| nitrone | 2003 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 800 | 1045 |
| Ap | 697 | 808 |
| AppE | 562 | 645 |
| AppZ | 529 | 645 |
| B | 1907 | 2570 |
| Bp | 993 | 1290 |
| C | 771 | 1045 |
| Cp | 312 | 405 |
| D | 445 | 1045 |
| Dp | 283 | 808 |
| DppC | 58 | 645 |
| DppT | 67 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 2135 | 2956 |
| 2 | 1765 | 2880 |
| 3 | 1815 | 2880 |
| 4 | 1709 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 59건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 8건: autodE exception: CouldNotGetProperty: Could not get energy**
- **같은 사유 pipeline 실패 14건: cannot match reactant geometries to the mapped SMILES**
- **같은 사유 pipeline 실패 21건: autodE exception: ValueError: RMSD must be computed between **
- **같은 사유 pipeline 실패 6건: ValueError: No matching found**
