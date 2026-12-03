# D1X — 결정 기록 (DECISIONS)

사용자 지시(2026-12-03): "claude.md 준수, 최대병렬 유지. 모든 분기는 추천옵션으로 진행".
지시서(`docs/specs/D1X.md`)대로 할 수 없거나 지시서가 정하지 않은 곳마다 추천 선택지를 택하고 여기에 적는다.
근거 파일은 읽기 전용으로만 열었다. `$B = /gpfs/tmp_cpu2/yeseo1ee/d1`, `$D1RUN = $B/d1_run`.

## 시작 조건(1절)

| # | 상황 | 결정 |
|---|---|---|
| D-1 | 1-3: `SPEC_D1_FIX1.md`가 `$D1RUN`, 저장소, 모든 브랜치 어디에도 없다(`git log --all -- '*FIX1*'` 빈 결과). | 남아 있는 요약 `$B/notes/claude_memory/d1-fix1-spec.md`와 `$D1RUN/fix1_checks.py`를 FIX1의 대체 근거로 기록하고 1-3을 "대체 근거로 통과"로 판정한다. |
| D-2 | 2-2 표의 `worker.sh`는 D1 본계산에 쓰이지 않았다. 실제 사슬은 `nurion/worker.pbs → worker_pool.sh → run_task.sh`(`worker.sh:19-21` 스스로 "spec-only equivalent"라고 적음). `worker.sh`는 UBAI에서 pyyaml 없는 python3, env.sh 미적용(OpenMPI 경로) 문제로 깨진다. | 2-2 표의 "worker.sh" 줄을 D1이 실제로 쓴 집합 `nurion/env.sh`, `nurion/worker.pbs`, `worker_pool.sh`, `ubai/bin/{qsub,qstat,lfs}`로 읽는다. 이 파일들에서는 경로 변수만 바꾼다. 그 밖에 필요한 것: `$X/d1_autode_pilot` 심볼릭 링크(`stereo_check.py:115`가 `HERE.parent`에서 import), 원장 `$X/home01/d1_ledger`, D1의 `RETRIES.md`를 비운 새 파일, `.gbw`를 지우지 않는 `PACK` 감싸개(verify만 실행; 7-1 "`.gbw`를 지우지 않는다"). 모두 `RUN_TREE_DIFF.patch`에 남긴다. |
| D-3 | 3-4의 `job_id = X000001…`은 D1 작업 풀을 고치지 않고는 돌지 않는다. `worker_pool.sh:177, :448`과 `aggregate_run.py:173, :189`가 `T*` 이름만 센다. | `job_id = TX000001…`. 모든 `T*` glob에 맞고, D1 `T00001–T11596`과 겹칠 수 없으며, 실행 트리 코드를 바꾸지 않는다(11절 "2-2 표 밖 수정" STOP을 피함). |
| D-4 | 1-5: `origin/abl3`(이 worktree)에는 Si 원소 표도 `D1_build/`도 없다. D1이 import한 판은 `$B/home01/d1_env/EDA-ASM`(HEAD `3d5284f6` + Si 3파일 수정)이다. `_common.py`에는 `COV "Si": 1.11`만 있고 `Z` 표가 없다. | D1X 코드는 fragmenter, `stereo_utils`, `stage3_parse`를 D1 import 경로에서 import한다(N-3 포함; SiMe3가 치환기에 있다). 1-5는 파일별로 판정한다: 두 fragmenter는 `"Si": 1.11`과 `"Si": 14` 둘 다, `_common.py`는 `"Si": 1.11`만 요구한다. |
| D-5 | 1-4: `ENV_REPORT.md`는 Nurion 기록이라 RDKit 판이 없다. | UBAI 기준 `$D1RUN/S0_REPORT.md`(rdkit 2024.03.2, numpy 2.0.2, python 3.9.5)와 비교한다. |
| D-6 | 1-7: 배정 자원. `sacctmgr show assoc`에 GrpTRESMins·MaxTRESMins가 비어 있다(한도 없음, MaxJobs 10, MaxSubmit 20). 지시서 12절의 9만 코어시간은 Nurion KNL 기준이다. UBAI 실측은 행당 약 11–20 코어시간이다. | 1-7 통과(한도 없음)로 기록하고, 실제 사용량은 `sacct`로 보고서에 적는다. |
| D-7 | 1-8 "scratch 여유 300 GB 이상"은 불가능하다. 300 GB 사용자 쿼터 하나가 `/home1`과 `/gpfs/tmp_cpu2`를 함께 덮는다(현재 약 198 GB 사용). | 필요량 추정(행 최대 약 750 × 64 MB ≈ 48 GB)에 여유를 더한 **60 GB 이상 여유**로 판정한다. 측정은 계산 노드 작업 안의 `du`로 한다. |

## Phase N

| # | 상황 | 결정 |
|---|---|---|
| D-8 | N-1의 "정규화한 `product_smiles`"와 "`mapped_smiles`의 원자 대응 그래프"의 정의가 없다. | `product_smiles`는 거울상을 합친 key(min(정규 SMILES, 거울상 정규 SMILES))로 비교한다(부록 B "거울상은 하나로 합친다"). 원자 대응은 형성 결합 두 개(map 번호 쌍)를 두 반응물의 자기동형(automorphism)까지 같게 본다. |
| D-9 | `interior_manifest.csv`(약 47만 행)는 git에 넣기에 크다. `$XRUN`의 매니페스트가 내부 전체를 담으면 `aggregate --final`이 제출하지 않은 행을 모두 pending으로 센다. | `results/interior_manifest.csv.gz`(gzip, mtime 0)로 commit하고 원본 csv의 sha256을 `N_report.json`에 적는다. `$XRUN/d1x_manifest.csv`는 쌍극자별 순서 π_d의 앞 ⌈2.5·t_d⌉행(제출 상한)만 담고, Phase G에 sha256을 등록한다. |
| D-10 | (R-G2, 아래 R 절에 이어서) | — |
| D-11 | N-5: `tests/test_stereo_check.py:63`이 `kind=="D1"`만 남기므로 D1X 행으로는 빈 집합이 되어 `:88`의 `.iloc[0]`에서 죽는다. `--n`은 반응 수가 아니라 (cell, regio) 묶음 수다. 마지막에 입체 중심이 없는 행 하나가 필요하다. | 내부 형제 행을 `kind=D1`로 바꾼 임시 사본 매니페스트로 돌린다. 형제 반응이 400개 이상 되도록 묶음을 무작위(seed 20261203)로 고르고, 입체 없는 내부 행 하나를 덧붙인다. 원본 테스트 파일은 고치지 않는다. |
| D-17 | 3-2: D1 매니페스트를 만든 코드가 `$D1RUN`, 저장소의 어느 브랜치, 원장 백업 어디에도 없다. | 3-2의 둘째 경우: 부록 B 규칙으로 `enumerate_interior.py`를 새로 쓰고 N-1을 통과해야만 내부 목록을 쓴다. 규칙: 반응물 문자열은 D1 그대로, 원자 번호 = 쌍극자 문자열 순서 다음 쌍극자친화체 순서; r1 = 음이온 말단이 쌍극자친화체 문자열에서 먼저 나오는 반응 원자와 결합; 새 고리가 속한 고리계의 탄소 입체 중심을 하나씩 뒤집음; 노보넨은 3D 한 구조에서 골격(다리목 2 + 접합 2) 배치를 읽고 다리목은 고정, 접합 쌍만 함께 뒤집음(exo↔endo); 거울상 합침; 두 방향의 거울상 합친 집합이 같으면 regio 하나. |
| D-18 | 거울상 한 쌍 중 어느 쪽을 `product_smiles`로 적을지(대표)는 부록 B가 정하지 않았다. 에너지는 거울상끼리 같다. 고정 규칙(사전순 최소·최대, CIP, EnumerateStereoisomers 순서 등)은 D1 저장값과 약 50 %만 맞았다(`explore_summary.json` rule_rows_match). | 3D 규칙을 쓴다: 원자 번호를 붙인 입체 없는 생성물의 정규 SMILES 원자 순서로 `AllChem.EmbedMolecule(randomSeed=7)` → 3D에서 읽은 배치가 기준, 각 입체 요소(노보넨은 접합 쌍 하나, 다리목은 고정)를 itertools.product 순서로 뒤집어 거울상 묶음마다 처음 만난 배치가 대표. 이 규칙은 D1 저장값을 노보넨 외 1,447/1,520 cell, 노보넨 785/805 cell에서 재현했다(`probe3d2.json`; seed 7 이외 seed·원자 순서는 50 % 안팎). 나머지는 재현할 수 없어(만든 환경 차이로 추정) N-1은 D-8대로 거울상 합친 생성물로 비교한다. 3D 규칙이 실패하는 묶음은 사전순 최소로 대신한다(`N_report.json` representative_rule에 개수). stereo_index는 D1과 같이 (face, 저장 SMILES) 순서. |
| D-19 | 노보넨 골격의 exo/endo와 고리 접합: 첫 시도(C7 쪽 내적)는 기하에 따라 부호가 흔들렸고(2,566행 중 1,458행 일치), 무작위 3D 구조가 trans 접합(고리화 첨가로 생길 수 없음)을 줄 때가 있었다(2 cell). | exo = 접합에 붙은 쌍극자 원자 두 개가 (다리목 2 + 접합 2) 평면에서 C7과 같은 쪽. 골격 배치는 (1) 그 배치로 다시 임베딩되고 (2) 두 원자가 평면의 같은 쪽(cis, Huisgen suprafacial)일 때만 쓴다. 결과 2,570/2,570행 일치. |

## 실행 트리·용량

| # | 상황 | 결정 |
|---|---|---|
| D-20 | lfs shim(`ubai/bin/lfs`)은 "로그인 노드에서 읽은 쿼터 + d1 트리 증가분"으로 용량을 본다. 로그인 노드에서는 sbatch·git만 쓴다(사용자 규칙). | 기준(`$XRUN/ubai/quota_base.txt`)을 계산 노드 작업이 두 사용자 트리(/gpfs/home1/yeseo1ee, /gpfs/tmp_cpu2/yeseo1ee)의 블록 수로 만든다(`src=find_blocks_job_<id>`). 한도·비율은 D1과 같다(300 GiB soft, 새 claim은 0.9333). |
| D-21 | 표본 파일을 G 전에 만들어야 등록할 수 있는데, 지시서는 `sample.py`가 등록 확인 뒤에만 돌게 한다. | `sample.py plan`(계산만, `$XWORK/S/`)은 등록 전에, `install`·`topup`·`check`(실행 트리와 큐에 쓰는 것)는 등록 확인(exit 3) 뒤에만 돈다. |
| D-22 | 작업 목록의 행 순서. D1은 pred_h 큰 것부터(LPT)였다. | 지시서 5-2 "우선순위 = 순서 번호": priority = π_d 순서 번호, 파일 순서 (순서 번호, d_index). pred_h는 D1 식 그대로 넣어 worker의 시간 거름에 쓴다. |
| D-23 | FIX1 §8의 10행 초기 점검(`INTERIM_EARLY=10`). | D1과 같게 둔다(코어 수·기록 점검; 어긋나면 D1 코드가 `$Q/STOP`). |

## Phase K·S·M·T

| # | 상황 | 결정 |
|---|---|---|
| D-12 | 7-3 중간 점검: D1 `aggregate_run --interim`은 `STOP_PENDING`을 쓰고 ok 비율 70 % 규칙을 가진다. 아조메틴 일라이드 Br/Cl 예외는 `HERE/d1_manifest.csv`만 읽는다. | 중간 점검 시점은 env(`INTERIM_FIRST=50`, `INTERIM_EVERY=100`)로 맞춘다(초기 10행 점검은 D-23). 판정은 지시서 7-3의 네 조건만 쓴다(ok 비율은 STOP 사유가 아님). `aggregate_run.py`의 매니페스트 경로는 2-2 표가 허용한 입력 경로 변경으로 `d1x_manifest.csv`를 가리키게 한다. STOP 조건에 닿으면 `$XS/queue/STOP`을 만들고 보고한다. |
| D-13 | 이어 가기: D1 relay(`ubai/relay.slurm`)는 `.ubai_migrated`, `rows190`에 묶여 재사용할 수 없다. 한도는 실행 10, 대기 포함 20(배열 원소 단위). | worker 10개(각 8코어, 48 GB, 48 h, `SPEED=4`)를 `sbatch`로 직접 제출하고, `afterany` 후속 worker를 9개까지 걸어 대기 슬롯 하나를 상태 점검 작업용으로 남긴다. 벽시계에 잘린 행은 다음 worker가 죽은 owner 인계(`worker_pool.sh:298-314`)로 이어 간다. `$Q/max_inflight`, `$Q/n_heavy.tsv`, `pred_h`(D1 `make_tasks_all.pred_h`)를 쓴다. 메모리는 D1 본계산과 같은 48 GB(지시서 표의 32 GB는 `worker.sh` 머리부이고, EDA maxcore만 8×3500 MB). |
| D-14 | K-2 행이 표본에 들어가는가. | 쌍극자 하나의 π 순위 1행을 같은 job_id로 돌린다. 사슬이 끝나면 그 결과를 M에서 그대로 쓴다(다시 계산하지 않음). |
| D-15 | K-1 씨앗 파일: `inputs`는 `.done_ref`, `ref_result.json`을, `label`은 `ts_result.json`, `ref_result.json`을 요구한다. `geometries.tar.gz`에는 xyz 4개뿐이다. | Nurion에서 수확된 ok 행(R1 계열 1, R2 계열 1)을 `harvested.tsv`에서 고르고, xyz는 `geometries/<job>/`, json과 `.done_ts/.done_stereo/.done_ref`는 원장 summary tar에서 가져온다. 단계는 `inputs;sp;label`, 매니페스트는 `d1_manifest.csv`. K-1은 방법을 바꾸지 않으므로 G 전에 돌려도 된다. |
| D-16 | 내부 행의 `attach`, `stage`, `varied_group`, `series`, `panel` 값. | `attach = "<R1 부착>/<R2 부착>"`, `stage` = 둘 중 큰 부착 단계, `varied_group = "<X_R1>/<X_R2>"`, `series = panel = R1R2`. 행 순서는 (core = 지시서 3-1 순서, R1·R2 = D1 순서(부착 단계, 표지 바이트 순), regio, face(exo 먼저), stereo_index). |

## Phase R

| # | 상황 | 결정 |
|---|---|---|
| D-10 | R-G2 "같은 key의 D1 cr2 `e_frag{k}_rel_eh`가 1e-9 Eh까지 같다"는 성립하지 않는다. D1LADDER Phase Q는 E_min보다 0.05 kcal/mol 넘게 높은 행만 바꿨다(`refs_q.py` `THR_REPLACE`). 또 `Q_keys.parquet`의 E_min은 Phase V(20개 key 낮춤) 이전 값이다. V가 정한 key는 `src_job`이 없다. | E_min = cr2 행 중 그 key의 최솟값(`/gpfs/tmp_cpu2/yeseo1ee/d1_ladder/refs_cr2.parquet`, V 이후). R-G2는 "key마다 cr2 값의 퍼짐 ≤ 0.05 kcal/mol"로 판정한다. V가 정한 key의 출처는 `D1cr2:V:<Vid>_<cid>`, 기준 xyz는 `cr2_V_refs/` 파일. key는 cr2 key를 만든 것과 같은 RDKit(reactot, 2026.03.2)으로 만든다. |
