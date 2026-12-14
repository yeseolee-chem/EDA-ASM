# INTERIM_6

생성 2026-10-09 08:44:31

대상 11596행 · 끝남 10318 · ok 9232 (끝난 것의 89.5%) · 진행 중 643 · 대기 635

## 분류

| 분류 | 건수 |
|---|---|
| ok | 9232 |
| no_ts | 533 |
| gate_ts | 68 |
| stereo_mismatch | 314 |
| ref_fail | 1 |
| gate_label | 2 |
| engine_abnormal | 5 |
| infra_fail | 8 |
| pipeline | 155 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 1.332e-15 | 2.854e-10 | 9224 |
| bond_reference_residual_kcal | 1.569e-08 | 3.199e-08 | 9224 |
| eda_sum_minus_bond_kcal | 1.984e-03 | 9.806e-02 | 9224 |
| channel_closure_residual_kcal | 1.984e-03 | 9.806e-02 | 9224 |

## 라벨 게이트 탈락 (독립 검사 포함)

- T07934: status=eda_sum_mismatch failed_gates=[] audit=[] uniformity=[]
- T11092: status=eda_sum_mismatch failed_gates=[] audit=[] uniformity=[]

## 플래그

- flag_async: 194
- d2_below_min: 84
- audit_flags: 13
- d1_below_min: 1

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| azide | 1884 | 2096 |
| azomethine ylide | 1738 | 2334 |
| carbonyl ylide | 1281 | 2334 |
| nitrile oxide | 1913 | 2096 |
| nitrone | 2416 | 2736 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 882 | 1045 |
| Ap | 788 | 808 |
| AppE | 620 | 645 |
| AppZ | 586 | 645 |
| B | 2346 | 2570 |
| Bp | 1209 | 1290 |
| C | 916 | 1045 |
| Cp | 392 | 405 |
| D | 717 | 1045 |
| Dp | 572 | 808 |
| DppC | 97 | 645 |
| DppT | 107 | 645 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 2319 | 2956 |
| 2 | 2334 | 2880 |
| 3 | 2318 | 2880 |
| 4 | 2261 | 2880 |

## STOP 점검 (§9.4)

- **같은 사유 pipeline 실패 24건: autodE exception: ValueError: RMSD must be computed between **
- **같은 사유 pipeline 실패 64건: autodE exception: NoConformers:**
- **같은 사유 pipeline 실패 13건: autodE exception: CouldNotGetProperty: Could not get energy**
- **같은 사유 pipeline 실패 18건: cannot match reactant geometries to the mapped SMILES**
- **같은 사유 pipeline 실패 7건: ValueError: No matching found**
- **같은 사유 pipeline 실패 4건: AtomValenceException: Explicit valence for atom # 0 C, 5, is**
