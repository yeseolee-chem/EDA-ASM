# REPORT_D1XG2 — D1X 안쪽칸 ok 행의 G2(xTB) 구조와 토큰

작성 2026-12-17 14:49:07 · 지시서 `docs/specs/D1XG2.md` · 브랜치 `d1x` · 경로 X-1(D1-G2R 라벨 없는 경로)

## 1. 실행 요약

| 항목 | 값 |
|---|---|
| 시작 commit | `34ef1a9b` |
| W-1 commit | `ac879dda` |
| 보고서 작성 시 HEAD | `ac879dda` |
| push한 HEAD | (push 뒤 다시 적음) |
| 기간 | 2026-12-17 08:20 (Phase 0) – 2026-12-17 14:49 |
| G2 코어시간 (267행, g2_deploy 기록) | 245.6 (평균 0.92, 중앙값 0.679) |
| F / T 코어시간 | 234행에 1분 미만(32코어, F 41 s, T 22 s) |
| TS template | `$G2R/ts_templates` 0개 복사 → 끝 279개 (X-5) |
| pairgnn-share | `$XG/pairgnn-share` = GitHub clone, 84e9ce4 checkout (클러스터 사본은 9af924b만 있음; upstream_data 동일) |

잡: L 1148983 (rerun 1149280); F1_prep 1148987; S 1149030; S_check 1149272 (STOP: checker bug) -> 1149281; G 1149310-1149315 (6 x 64 cores, 16 x 4; first try 1149273-74 / 1149282-86 cancelled before start); G_report 1149623; M 1149624; F1 1149031; F1_compare 1149073 / 1149111; F2 1149715

## 2. 지시서와 다르게 한 것 (모두 추천 옵션)

| # | 결정 | 이유 |
|---|---|---|
| X-1 | G2와 토큰을 D1G2 라벨 경로 대신 D1-G2R 라벨 없는(lf) 경로로 만든다: `analysis/deploy/g2_deploy.py`(autodE 1.4.5, XTB2 ALPB(water), `finalize_lf`) → `m_x.py`(= `meta_lf`) → `feat_lf` / `tokens_lf`. | 모델(pairgnn-share 84e9ce4)의 `T_manifest.csv`가 D1-G2R lf 토큰 목록과 바이트 동일(sha256 f424d12d…, 8,617행 전부 같음)하고, D1G2 라벨 경로 토큰(`analysis/d1_g2/results/F_tokens_manifest.csv`)과는 다르다. 또 `$G2`(/gpfs/tmp_cpu2/yeseo1ee/d1_g2)는 2026-11-13 D1-G2R Phase D에서 지워져 지시서의 template·F-1 입력이 없다. lf 경로는 D1X DFT 라벨 파일을 전혀 열지 않는다. 그래서 L-3~L-5(DFT 구조 복사, 에너지를 가린 라벨, 라벨 A_idx)는 필요 없어 하지 않았다. |
| X-2 | `$XG/inputs/d1x_g2_manifest.csv` = 대상 행의 `d1x_manifest.csv`를 그대로 쓰되 `kind`만 D1X → D1. | `g2_deploy.check_manifest`가 kind D1만 받는다. D1 pilot 코드는 kind로 D0 행만 가른다. 나머지 열이 같은지 l_x.py가 확인했다. |
| X-3 | F / T는 D1-G2R D-5 허용오차(GATE_E_EH 1e-4, TOL_DIP_AU 1e-2)로: `site_g2r`, `f_preflight`를 analysis/d1x/g2로 복사(경로 하나만 수정). | 모델 토큰이 이 허용오차로 만들어졌다. 모든 F/T 잡 시작 때 세 인터프리터에서 값을 확인했다(results/F_tol). |
| X-4 | F-1 통과 = sha256 같음, 또는 모든 배열이 같음(정수 정확히, 실수 ≤ 1e-6, D1-G2R T-R 허용치). | 5행 중 4행은 sha256까지 같고 1행(1001667)은 glob 한 값이 6.3e-10 달라 파일 sha256이 다르다. |
| X-5 | TS template은 `$G2R/ts_templates`(0개 파일)를 복사해 빈 상태로 시작. | D1G2가 쌓은 template은 `$G2`와 함께 지워졌다. autodE가 실행 중 template을 쌓아 끝에 279개가 됐다. D1G2 상태와는 다르다. |
| X-6 | F-1 실행의 `T_lf_check` elements / d_in STOP은 해당 없음으로 둔다. | T_report의 원소 목록은 그 실행에 나온 원소로 만들어진다(5행 = H, C, N, O). 토큰 npz는 원자번호 Z만 담고, 9원소 one-hot은 학습 때 고정 목록으로 만든다. D1X 234행 실행(F-2)에서는 9원소, d_in 29로 통과했다. |
| X-7 | G는 64코어 잡 6개(16반응 × 4코어). | 사용자 지시 '최대 계산 노드 사용'. cpu2 QOS `cpu2_limit`가 잡당 노드 64코어로 막아 120코어 잡(1149282–86)은 QOSMaxCpuPerNode로 시작할 수 없어 취소하고 다시 냈다. |
| X-8 | 대상 = Phase L 재실행 시점(12-17 11:21)의 ok 267행. | 사용자 지시 '끝난 것 포함'. 그때 D1X는 346/350행이 끝났고 4행이 계산 중이었다. 남은 행은 이 지시서 범위 밖이며, 끝나면 같은 명령(L → g2_deploy pool → m_x → F/T)으로 이어 붙일 수 있다(모두 이미 끝난 행은 건너뜀). |

## 3. 대상

| class (D1X 350행, 12-17 11:21) | 행 |
|---|---|
| ok | 267 |
| no_ts | 52 |
| stereo_mismatch | 17 |
| infra_fail | 4 |
| pipeline | 4 |
| running | 4 |
| gate_ts | 2 |

| 쌍극자 | 제출 | 끝남 | ok = 대상 |
|---|---|---|---|
| nitrile oxide | 48 | 48 | 48 |
| azide | 47 | 47 | 45 |
| azomethine ylide | 85 | 85 | 59 |
| nitrone | 85 | 84 | 73 |
| carbonyl ylide | 85 | 82 | 42 |

대상 267행 (`results/targets_g2.csv`, 쌍극자별 π_d 순서). 라벨 값은 읽지 않았다(`label_values_read: false`).

## 4. G2

| 쌍극자 | 대상 | ok | 실패 | ok 비율 | D1G2 ok 비율 |
|---|---|---|---|---|---|
| nitrile oxide | 48 | 44 | 4 | 0.917 | 0.912 |
| azide | 45 | 43 | 2 | 0.956 | 0.97 |
| azomethine ylide | 59 | 45 | 14 | 0.763 | 0.871 |
| nitrone | 73 | 65 | 8 | 0.89 | 0.974 |
| carbonyl ylide | 42 | 37 | 5 | 0.881 | 0.897 |

D1G2 비율은 라벨 순서 맞춤(remap, `.fail_order`)이 있는 D1G2 finalize 기준이다. X-1의 `finalize_lf`는 맞춤이 없어 remapped는 모두 False이고 순서 실패가 없다. 골격별:

| 쌍극자/골격 | 대상 | ok | 실패 |
|---|---|---|---|
| nitrile oxide/A | 4 | 4 | 0 |
| nitrile oxide/B | 27 | 25 | 2 |
| nitrile oxide/C | 8 | 8 | 0 |
| nitrile oxide/D | 9 | 7 | 2 |
| azide/A | 7 | 7 | 0 |
| azide/B | 26 | 25 | 1 |
| azide/C | 4 | 4 | 0 |
| azide/D | 8 | 7 | 1 |
| azomethine ylide/A | 9 | 5 | 4 |
| azomethine ylide/B | 38 | 33 | 5 |
| azomethine ylide/C | 6 | 6 | 0 |
| azomethine ylide/D | 6 | 1 | 5 |
| nitrone/A | 19 | 18 | 1 |
| nitrone/B | 28 | 28 | 0 |
| nitrone/C | 13 | 13 | 0 |
| nitrone/D | 13 | 6 | 7 |
| carbonyl ylide/A | 5 | 2 | 3 |
| carbonyl ylide/B | 30 | 30 | 0 |
| carbonyl ylide/C | 5 | 5 | 0 |
| carbonyl ylide/D | 2 | 0 | 2 |

실패 이유:

| 이유 | 행 |
|---|---|
| ts_autodE found no transition state | 20 |
| stereo_stereo_mismatch | 9 |
| ts_autodE exception | 4 |

smoke(5행, 쌍극자별 첫 행): ok 4, 실패 1(TX186453 TS 못 찾음). ORCA 입력 686개 모두 `XTB2 ALPB(water)`, xtb scan 입력 2개는 DFT 단어 없음. G2 ts.xyz 원소 순서 = D1X DFT ts.xyz 원소 순서(ok 4행, 참고).

## 5. 토큰

**F-1 재현 검사 (D1 5행, X-4)**

| rxn_id | sha256 = pairgnn-share | 배열 최대 차 |
|---|---|---|
| 1000001 | True | 0 |
| 1000537 | True | 0 |
| 1001073 | True | 0 |
| 1001667 | False | 6.286802189947593e-10 |
| 1002374 | True | 0 |

판정: 통과 (sha256 전부 같음 False, 1e-6 이내 True). tokcheck의 `T_lf_check` elements/d_in STOP은 X-6.

**F-2 D1X 토큰**

| 쌍극자 | 대상 | G2 ok | X182 | Q use | 토큰 |
|---|---|---|---|---|---|
| nitrile oxide | 48 | 44 | 44 | 44 | 44 |
| azide | 45 | 43 | 43 | 43 | 43 |
| azomethine ylide | 59 | 45 | 45 | 45 | 45 |
| nitrone | 73 | 65 | 65 | 65 | 65 |
| carbonyl ylide | 42 | 37 | 37 | 37 | 37 |

합계: 대상 267, G2 ok 234, X182 234, Q use 234 (Q-a 실패 0), 토큰 234. 탈락 단계: {'G2': 33}. T_lf_check: {'elements': True, 'bin_cols': True, 'num_cols': True, 'ext_used': True, 'd_in': True, 'glob_cols': True, 'token_version': True, 'x182_sha256': True, 'gate_Ta': True}.
label-free 기록(M): 234건, 문제 0, 전하 ≠ 0 0, 14개 DFT 키 NaN 왕복 True.
`T_report.pairs_missing_atoms`는 D1PAIR 쌍 목록 기준이라 D1X에서는 전부 누락으로 나온다(게이트 아님).

## 6. 산출물 (commit하지 않음)

| 파일 | 경로 | sha256 / 개수 |
|---|---|---|
| X182_d1x_g2.parquet | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/X182_d1x_g2.parquet | a6304db2904fff999d687d09c489756b23b10c511cd17b1dae9767ee6f88afc4 |
| labels_lf.json | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/labels_lf.json | 22186fa9fed57a29c8c38e6824fe0393e656d9c02c7e8d2ff56e285b3549993d |
| input_meta_lf.csv | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/input_meta_lf.csv | f8ecf330be2fa6a63d196cba7b14d3d953b89eb13453bbd9a1ddb367c337892e |
| d1x_g2_manifest.csv | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/inputs/d1x_g2_manifest.csv | 3b0d36291120b5422df4d64933ade0980bd671f8b028c383cb8dbf3b95b7d8f3 |
| xtb_features_g1_lf.parquet | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/F/xtb/xtb_features_g1_lf.parquet | 43baf00f5399e871655bc9071647c4cd0de24b596e3ce5570ad492b97facf13f |
| xtb_features_ext_g1_lf.parquet | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/F/xtb/xtb_features_ext_g1_lf.parquet | 466c89f16d986d8cd75570a49acb949bf2893e3d58ff5921390c044fc4946d57 |
| tokens | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/fu2/tokens | 234개, 목록 15ea76d9cb1bd45322b2231a48933b6b8123c0810b544aa045c2eac435fd37c6 |
| g2lf_final | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/g2lf_final | done 234 fail 33 |
| jobs | /gpfs/tmp_cpu2/yeseo1ee/d1x/g2/jobs | done  fail  |

## 7. 남은 것

- D1X에서 12-17 11:21에 아직 계산 중이던 4행과 실패한 행들은 이 지시서 범위 밖이다. 끝난 ok 행은 같은 명령으로 이어 붙일 수 있다(X-8).
- G2 실패 33행은 토큰이 없다(이유는 4절).
- 학습·분할·평가는 하지 않았다(지시서 범위 밖).

