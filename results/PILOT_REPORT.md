# PILOT_REPORT

생성 2026-10-05 10:27:57

대상 12행 · 끝남 11 · ok 10 (끝난 것의 90.9%) · 진행 중 1 · 대기 0

## 분류

| 분류 | 건수 |
|---|---|
| ok | 10 |
| no_ts | 1 |
| gate_ts | 0 |
| stereo_mismatch | 0 |
| ref_fail | 0 |
| gate_label | 0 |
| engine_abnormal | 0 |
| infra_fail | 0 |
| pipeline | 0 |

## 게이트 잔차 (|값|, kcal/mol)

| 항목 | 중앙값 | 최대 | n |
|---|---|---|---|
| identity_residual_kcal | 1.776e-15 | 1.784e-11 | 10 |
| bond_reference_residual_kcal | 2.007e-08 | 3.073e-08 | 10 |
| eda_sum_minus_bond_kcal | 1.276e-03 | 3.213e-03 | 10 |
| channel_closure_residual_kcal | 1.276e-03 | 3.213e-03 | 10 |

## dipole별 ok

| dipole | ok | 전체 |
|---|---|---|
| D0 대조 | 2 | 2 |
| azide | 2 | 2 |
| azomethine ylide | 2 | 2 |
| carbonyl ylide | 0 | 2 |
| nitrile oxide | 1 | 1 |
| nitrone | 3 | 3 |

## 골격별 ok

| 골격 | ok | 전체 |
|---|---|---|
| A | 2 | 2 |
| AppE | 1 | 1 |
| AppZ | 1 | 1 |
| B | 2 | 2 |
| Bp | 1 | 1 |
| C | 1 | 1 |
| D0 대조 | 2 | 2 |
| DppC | 0 | 1 |
| DppT | 0 | 1 |

## 부착 단계별 ok

| 부착 단계 | ok | 전체 |
|---|---|---|
| 1 | 7 | 9 |
| 4 | 1 | 1 |
| D0 대조 | 2 | 2 |

## 12건 최종 분류 (SPEC_D1_FIX1 §7)

| 행 | 종류 | dipole | 골격 | 단계 | 분류 | 사유 | 비고 |
|---|---|---|---|---|---|---|---|
| C0020 | D0_replay | D0 대조 | D0 대조 | D0 대조 | ok |  | §4.2 에서 EDA 8코어로 다시 계산 |
| C0105 | D0_replay | D0 대조 | D0 대조 | D0 대조 | ok |  | §4.2 에서 EDA 8코어로 다시 계산 |
| T00019 | D1 | nitrile oxide | A | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T00836 | D1 | azide | Bp | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T00879 | D1 | azide | C | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T01165 | D1 | azomethine ylide | AppE | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T01206 | D1 | azomethine ylide | AppZ | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T01914 | D1 | nitrone | B | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T01916 | D1 | nitrone | B | 1 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T02894 | D1 | carbonyl ylide | DppC | 1 | no_ts | autodE found no transition state | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |
| T02935 | D1 | carbonyl ylide | DppT | 1 | running | 마지막 완료: 없음 | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) · 파일럿 잡에서 끝까지 둔다 — 끝나면 갱신 |
| T10385 | D1 | nitrone | A | 4 | ok |  | 반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2) |

## P1–P7 판정

| 판정 | 결과 | 근거 |
|---|---|---|
| P1 S0 | 대기 | 파일럿 전에는 이 서버에서 돌지 않았다 (UBAI 2026-09-29 PASS 만 있었다, ENV_REPORT.md §3). FIX1 §6 재실행: S0_REPORT.md `없음` |
| P2 D0 대조 (9타깃 ≤ 0.1) | PASS | 1코어 EDA 라벨 vs labels_all (results/P2.json) |
| P2b D0 대조 EDA 8코어 (FIX1 §4.2) | 대기 | results/D0_RECHECK.md (1코어 대비 ≤ 0.01, labels_all 대비 ≤ 0.1, 게이트·%pal 8·출력 7개) |
| P3 pipeline 0 · infra_fail 0 | PASS | 끝난 행 기준 pipeline 0, infra 0 |
| P4 D1 ok ≥ 7/10 | PASS | D1 ok 8, 진행 중 1 |
| P5 라벨 게이트 | PASS | 라벨 10건, gate_label 0건 (독립 검사 포함) |
| P6 입체 · 형제 쌍 | PASS / PASS | 서로 다름 (RMSD 1.096 Å, 형성 결합 차 0.084 Å) |
| P7 비용 | 사용자 결정 | **1단계까지만 진행 (SPEC_D1_FIX1 §8)** — 비용이 원 spec §11 예상의 약 8–12배 |

## 비용 (SPEC_D1_FIX1 §1 — 사용자 쪽 재계산, 점유 코어시간, sp 는 단계 사이 시간 간격)

| job | 원자 수 | ts | ref | sp | 합 |
|---|---|---|---|---|---|
| T00879 | 14 | 18.2 | 1.7 | 6.8 | 26.8 |
| T00019 | 22 | – | – | – | 41.1 |
| T01165 | 24 | 21.6 | 8.8 | 15.5 | 45.9 |
| T01206 | 24 | 23.3 | 8.6 | 15.4 | 47.4 |
| T10385 | 29 | 42.7 | 2.8 | 25.7 | 71.3 |
| T01916 | 36 | 70.6 | 15.1 | 50.3 | 136.1 |
| T01914 | 36 | 56.0 | 14.2 | 47.1 | 125.0 |
| T00836 | 37 | 85.1 | 5.8 | 50.9 | 141.8 |
| T02894 | – | 160.3 | – | – | 160.3 |

- 성공 7건 맞춤: 행당 ≈ 0.18 × (원자 수)^1.8 코어시간 (7점 맞춤, ±50%). T01914 의 ts 에는 1코어 실행 약 8 코어시간이 더 있다.
- 같은 크기에서 UBAI 보다 8–12배 느리다 — results/HW_REPORT.md (FIX1 §10) 에서 원인을 본다 (설정은 바꾸지 않는다).

## EDA 8코어 재계산 (SPEC_D1_FIX1 §4.2)

- 대기 (main_submit.sh d0check → d0_recheck.py)

## 지난 일 기록 요약 (SPEC_D1_FIX1 §3 — 자세한 것은 RETRIES.md "지난 일 기록")

- 10/4 08:57 KST 1코어 실행: 잡 24036745 (node5778, 12건 × 1코어). pilot.pbs 의 MPI_OK=0 분기 — mpi_solve → afterany → pilot 체인에서 mpi_solve 1차판이 먼저 죽었다. 그때 만든 반응물(7행은 생성물까지) 최적화를 8코어 재실행이 이어 썼다. 이제 1코어 분기는 없고 코어 수 검사가 막는다.
- .envfix_ts (matplotlib 없음, node5778) · .envfix2_ts (Fortran 없는 OpenMPI 의 MPI_ERR_ARG, node0934 — 노드 문제 아님): 원 spec 에 없는 표식, assistant 가 손으로 붙였다.
- T00019 Hessian: 수동 실행이 아니라 1코어 재실행 잡 24038078 (node4487) 이 돌린 것. 이 잡이 d1A 와 같은 5행을 약 4시간 동시에 돌렸다 (T10385 의 Hessian 파일이 덮어써짐, TS 는 영향 없음). 이제 작업 풀 밖에서는 돌리지 않는다.
- timing.tsv: 죽은 시도와 sp 행이 없었다 → attempts.tsv (단계 시작 기록) · sp 도 run_stage 로.

## 파일럿 행의 처리 (SPEC_D1_FIX1 §2)

- 끝난 D1 파일럿 행(ok 8건, no_ts 1건, T02935 는 끝나는 대로)은 그대로 채택하고 다시 계산하지 않는다 (행당 autodE 1회).
- d1_status.csv 의 pilot_v1 열이 참: "반응물(일부는 생성물) 최적화가 1코어 실행분, EDA 1코어 (FIX1 §2)"

## P6 형제 쌍

- 서로 다름 (RMSD 1.096 Å, 형성 결합 차 0.084 Å)

## STOP 점검 (§9.4)

- 해당 없음
