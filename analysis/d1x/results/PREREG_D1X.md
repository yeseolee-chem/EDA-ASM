# PREREG_D1X — D1X 사전 등록 (제출 전 commit)

작성 2026-12-03T19:00:40+0900 · HEAD(등록 직전) `261544d098da3f74b1a9dbe6a31f5aed5a5e6737` · 지시서 `docs/specs/D1X.md` 4절

## 1. 표본 규칙 (5절)

- seed `20261203`. 쌍극자 d마다 내부 행을 job_id 순으로 놓고 `numpy.random.default_rng([20261203, d_index]).permutation`으로 순서 π_d (d_index: nitrile oxide 0, azide 1, azomethine ylide 2, nitrone 3, carbonyl ylide 4).
- 첫 제출 n_d와 목표 t_d는 350·N_d/N, 300·N_d/N을 최대 잉여법으로 정수화(동률은 d_index 순). 상한 cap_d = ⌈2.5·t_d⌉.
- 보충: 제출한 행이 모두 끝나면 ok_d < t_d인 쌍극자에 π_d의 다음 k_d = ⌈(t_d − ok_d)/max(ok_d/끝난 수, 0.3)⌉행. 누적이 cap_d에 닿으면 멈추고 부족분을 보고. 순서를 건너뛰거나 상한을 늘리지 않는다. 목표를 넘긴 ok 행도 남긴다.

| 쌍극자 | N_d (내부 행) | n_d (첫 제출) | t_d (목표 ok) | cap_d (상한) |
|---|---|---|---|---|
| nitrile oxide | 64,000 | 48 | 41 | 103 |
| azide | 64,000 | 47 | 40 | 100 |
| azomethine ylide | 115,200 | 85 | 73 | 183 |
| nitrone | 115,200 | 85 | 73 | 183 |
| carbonyl ylide | 115,200 | 85 | 73 | 183 |
| 합 | 473,600 | 350 | 300 | 752 |

- 작업 목록: D1과 같은 8열, priority = π_d 순서 번호, 파일 순서 (순서 번호, d_index), pred_h = D1 `make_tasks_all.pred_h`. K-2 행 = `TX053724` (nitrile oxide π 1번, M에서 다시 계산하지 않음).

## 2. 평가용·학습용 분할 (9-3절)

- 쌍극자마다 ok 행을 π_d 순서 번호 순으로 놓고 번갈아 배정한다: 1번째 eval, 2번째 train, 3번째 eval, ….
- 라벨 값을 보지 않는다. **평가용 행은 앞으로 학습·튜닝·모델 선택에 쓰지 않는다.**

## 3. 기준 구조 규칙 (8절, DECISIONS D-10)

- R-1: 조각 1·2의 분자 key = D1LADDER `refs_q.molecule_keys`(D4), reactot RDKit 2026.03.2.
- R-2: key가 D1 cr2에 있으면 `e_frag{k}_rel_eh` = cr2 행들 중 그 key의 최솟값(Phase V 이후), d1·d2·barrier·잔차는 `refs_q.assemble`(stage3_parse.parse_one_rxn)로 다시 조립, 기준 xyz = cr2가 쓴 구조(geometries/<job>/ 또는 cr2_V_refs/).
- R-3: 없으면 이 run의 기준 구조(src = own). R-4: cr 필드. R-5: 이 run 기준 − E_min 분포, 0.5 kcal/mol 넘게 낮은 행은 목록만(그 행도 E_min 사용).
- 게이트: R-G1 |identity 잔차| ≤ 1e-6, G3 잔차 변화 ≤ 1e-9; R-G2 쓰인 key마다 cr2 값의 퍼짐 ≤ 0.05 kcal/mol.

## 4. 중간 점검 (7-3절, DECISIONS D-12)

- 끝난 행 50, 150, 250, …에서 D1 `aggregate_run.py --interim` (worker 환경 INTERIM_FIRST=50, INTERIM_EVERY=100; D1의 10행 초기 점검은 그대로 둠).
- STOP(= `$XS/queue/STOP`): 같은 사유 pipeline ≥ 3건, 라벨 게이트 탈락 > 2 %, 1회 재실행 뒤 infra_fail > 5 %, 입체 행 중 stereo_mismatch > 15 %.
- ok 비율은 STOP 사유가 아니다. D1 같은 20 core 비율(azide 0.97, azomethine ylide 0.79, carbonyl ylide 0.51, nitrile oxide 0.99, nitrone 0.99)과 나란히 보고한다.

## 5. D1과 같게 유지하는 것 (0-3절)

- TS 탐색: autodE 1.4.5(e7e71b33), 반응당 1회, IRC 없음, B3LYP-D3(BJ)/def2-SVP RIJCOSX SMD(water), xTB conformer (SPEC_D1_RUN §6.1)
- 입체 확인: stereo_check.py (§6.2)
- 기준 구조: make_reference.py (§6.3), 그 뒤 D1LADDER cr2 규칙으로 통일 (Phase R)
- 입력과 단일점: build_sp_inputs.py, ORCA 6.1.1 B3LYP-D3(BJ)/def2-TZVP SMD(water), 입력 5개·출력 7개, EDA %pal 8 (§6.4–6.5, FIX1)
- 라벨과 게이트: assemble.py → stage3_parse.parse_one_rxn, G1–G3 + 보조 게이트, 독립 검사 verify_job.py (§7)
- 인프라 재실행: 1회 규칙 (§9.3, run_task.sh)
- 원소 표: Si 추가판 (D1 import 경로 $B/home01/d1_env/EDA-ASM)
- 작업 풀: nurion/worker.pbs → worker_pool.sh → run_task.sh, 반응당 8코어, worker 48 GB, 48 h, SPEED=4 (D1 UBAI 값)

## 6. 등록 전 게이트

- N-1: 3,220/3,220 cell, 5,705/5,705행
- N-2–N-4: N-2 통과, N-3 통과, N-4 통과
- N-5: 통과 (400행, 157묶음)

## 7. sha256

`prereg_d1x.json`의 `sha256.code`(저장소 코드)와 `sha256.files`(내부 목록, 계획 파일, `$XRUN` 파일, D1 import 경로 코드). `sample.py install/topup/check`와 `jobs/submit.sh`는 이 값과 HEAD를 확인하고 다르면 exit 3. `d1x_tasks.csv`는 보충(T_topup.json)으로만 늘어난다.
