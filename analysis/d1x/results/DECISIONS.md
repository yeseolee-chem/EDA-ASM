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

| D-25 | 사용자 결정(2026-12-04): "UBAI에서 최대한도로 돌아가고 있는데 몇 개만 빼내서 돌리고 싶음". 다른 Claude 세션(eda-asm-prediction-85)이 R4 서버(172.16.200.52, Slurm, 32 CPU·128 GB·8 h)에서 일부 행을 돌린다. | UBAI에서 아직 시작하지 않은 행 약 40개(pred_h ≤ 18, d1x_tasks.csv 순서 맨 뒤)만 옮긴다. 진행 중인 행과 UBAI worker는 건드리지 않는다. 옮긴 행마다 `$Q/parked/<TX>`를 두어 D1X 풀이 새로 잡거나 넘겨받지 않게 하고, 목록은 `$X/r4/r4_rows.txt`에 남긴다. R4 환경: ORCA 6.1.1(파일 3,031개 sha256 동일), python 3.9.5와 같은 26개 패키지, autodE 1.4.5 같은 트리(확장 3개는 gcc 11.4로 다시 빌드), xtb 6.7.1과 OpenMPI 4.1.8f는 UBAI 것 복사. R4 전용 env 설정은 `OMPI_MCA_plm=^slurm`, `OMPI_MCA_ras=^slurm`, `OMPI_MCA_fs=^gpfs`. 작업 풀은 D1 worker_pool.sh 그대로(작업당 2칸 × 8코어, PACK = d1x_verify_only.sh). 검증: K-1 재현(T00010, T00026)이 UBAI K-1과 최대 7e-9 kcal/mol, 게이트 전부 참, SP 입력 바이트 동일; D0 재확인(C0020, C0105) 통과(UBAI 8코어와 최대 1.3e-7). 돌려놓기(r4relay, UBAI 2시간마다): rc 0 행은 jobs·attempts·log 복사 → `$Q/done/<TX>` → parked 삭제 순서로, rc≠0(인프라) 행은 합치지 않고 parked만 지워 UBAI가 처음부터 다시 돈다. 기록 원본: `$X/r4/DECISION_R4.md`. 보고서에는 R4 행 수와 host(localhost, R4 잡 번호)를 따로 적는다. 확정(2026-12-06 05:15, UBAI 잡 r4start 1116906): UBAI에서 시작하지 않은 276행 중 pred_h ≤ 18인 181행에서 우선순위 맨 뒤 40행(우선순위 위치 282–347, pred_h 3.0–17.5, 합 497). 그사이 UBAI가 먼저 잡은 행 없음. 목록 `$X/r4/r4_rows.txt`(= `$Q/parked/` 40개, 05:16 조회와 일치), R4 worker 잡 1176(2칸 × 8코어), UBAI 회수 릴레이 r4relay(2시간마다 자기 다음 회차 예약). 종료(사용자 지시 2026-12-08 "r4 작업 모두 종료"): UBAI 잡 r4stop 1127985가 R4에 STOP을 쓰고 r4w 잡을 모두 취소한 뒤 r4relay를 한 번 돌린다. R4에서 rc 0으로 끝난 행은 위 순서로 합치고, 나머지 행(진행 중, 시작 전, 실패)은 parked만 지워 UBAI가 처음부터 다시 돈다(R4 부분 결과는 가져오지 않음). 정리가 끝나면 `$X/r4/R4_DONE`이 생기고 남은 릴레이는 스스로 취소한다. 합친 행과 되돌린 행 목록은 `$X/r4/merged.txt`, `returned.txt`. |

| D-26 | `monitor.py`(사전 등록 코드)는 7-3 STOP 네 조건을 매번 그때까지 끝난 행 전체로 판정해 `$Q/STOP`을 쓴다. 지시서 7-3은 "끝난 행이 50, 150, 250, …일 때" 판정한다. 12-04 20:30 TX233455가 stereo_mismatch로 끝났을 때, 입체 행이 몇 개뿐이라 1건만으로 15 %를 넘어 지시서보다 이르게 STOP을 쓸 수 있었다(실제로는 그 뒤 monitor를 돌리지 않아 STOP은 쓰이지 않음). | 등록 코드는 고치지 않고 `jobs/monitor.slurm`(monitor.py)을 더 쓰지 않는다. worker 채우기는 등록된 `jobs/submit.slurm`(submit.sh fill)으로 한다. 7-3 판정은 worker가 50·150·…행에서 스스로 돌리는 D1 `aggregate_run.py --interim`의 결과(`$XRUN/results/INTERIM_state.json`의 hits)로만 하며, ok 비율 hit는 무시하고 나머지 네 조건 hit가 있으면 `$Q/STOP`을 만든다. |
| D-27 | 12-09 사용자 지시로 모든 잡을 취소하고(restore58) D1X를 STOP으로 멈췄다가, 12-10 "d1x 시작"으로 재개했다(`work/M/resume.slurm`: STOP을 `work/M/STOP.restore58.removed_*`로 옮기고 fill). 재개 fill이 낸 worker 10개 중 7개(1130771–77)가 cpu2 n116에 배정됐는데, n116 /tmp 여유가 16 GB < `TMP_MIN_GB` 20이라 worker.pbs가 바로 끝나 칸이 비었다. 같은 때 사용자 지시 "1130760이 들어갈 자리만 남겨두고 채우기". | 등록된 `submit.sh`는 고치지 않고, 같은 worker env·sbatch 옵션에 `--exclude=n116`만 더하고 worker 목표 `W_RUN`을 환경에서 받는 `jobs/fill_excl.slurm`(새 파일, 등록 아님)으로 채운다. 지금은 W_RUN=9(1130760 몫 한 칸 비움, 잡 1130782), 1130760이 끝나면 W_RUN=10(잡 1130783, afterany:1130760). n116 /tmp가 회복될 때까지 이후 채우기도 fill_excl로 한다. TMP_MIN_GB 20 기준은 그대로 둔다(n110 infra_fail 2건의 교훈). 이어 사용자 지시 "2개의 d1x를 취소해줘. abl 잡이 우선임": 아직 시작하지 않은 worker 1130788·1130789와 채우기 1130783을 취소해 D1X를 worker 7개로 줄였다. 사용자가 칸을 돌려줄 때까지 7개를 넘겨 채우지 않는다. 같은 날 07:53 사용자 지시 "지금 걸려있는 d1x잡 모두 취소해줘. abl 끝나고 할게"로 `$Q/STOP`을 쓰고 D1X 잡을 모두 취소했다. 재개는 사용자 지시로만 한다(STOP을 옮기고 fill_excl W_RUN=10). |
| D-28 | 사용자 지시(12-10): "abl 모두 끝나면 자동 시작하기 1시간 내로 끝남". 로그인 노드에서는 감시를 돌릴 수 없다. | 계산 노드 대기 잡 `jobs/resume_after.slurm`(잡 1131572, 1코어·2 GB·48 h)이 사용자 잡 중 이름에 "abl"이 든 잡(대소문자 무시)이 대기·실행 모두 0이 될 때까지 2분마다 확인한 뒤, "abl"이 적힌 STOP만 `work/M/STOP.abl.removed_*`로 옮기고 fill_excl(W_RUN=10, n116 제외)로 worker를 채운다. 다른 사유의 STOP이면 건드리지 않고 끝낸다. 이 잡 자체도 FIFO로 대기 중인 abl 잡보다 늦게 시작한다. |
| D-29 | 사용자 지시(12-11): "토큰 소모 멈추기. 며칠씩 걸리는 작업이며, 잡들이 48시간이 되면 자동 재제출되는지만 확인하고 토큰소모 종료". worker는 자기 후속을 만들지 않으므로, 세션 점검이 없으면 후속 한 단계 뒤에 칸이 빈다. | 세션 cron(2시간마다 점검)을 지우고, 계산 노드의 자기 갱신 잡 `jobs/cycle.slurm`(잡 1133595, 이름 d1x_cyc)으로 바꾼다. 매 회차가 먼저 다음 회차를 `--begin=now+1hour`로 예약한 뒤 fill_excl(W_RUN=10, n116 제외)을 돌려, 끝난 worker 자리를 채우고 실행 중 worker에 afterany 후속을 붙인다(MaxSubmit 20 안에서). 대기 중인 회차는 실행 칸이 빌 때만 시작하므로 worker를 밀어내지 않는다. 남은 task 행이 0이 되거나 `work/M/CYCLE_STOP`이 있으면 갱신을 멈춘다. 7-3 판정(INTERIM_state hits)과 topup·collect 이후 단계는 세션이 다시 열릴 때 한다. |
| D-30 | 12-17 점검: TX468082가 `$Q/failed`(빈 파일, 12-14 16:17)이면서 claim(owner 1136515)도 남아 있었다. worker 1136515가 12-14 16:17:18 48 h 한도("CANCELLED … DUE TO TIME LIMIT")로 끊기면서 진행 중이던 TS 단계가 실패로 표시됐다(로그에 과학적 실패 사유 없음). 다른 한도 절단 행(TX291449, TX282537, TX430934, TX453679)은 실패 표시 없이 넘겨받아졌다. | 계산 결과가 아니라 인프라 절단이므로 다시 돌린다. 실패 표시를 `work/M/failed_TX468082.walltime_20261214`로 옮기고 claim은 그대로 두어, 남은 worker가 dead-owner 인계로 체크포인트(ts.tar)부터 이어 가게 했다. 다른 실패 4건(TX080451, TX404654, TX225399, TX422182)은 SP/TS 재실행까지 실패한 infra_fail이라 그대로 둔다. |

## Phase R

| # | 상황 | 결정 |
|---|---|---|
| D-10 | R-G2 "같은 key의 D1 cr2 `e_frag{k}_rel_eh`가 1e-9 Eh까지 같다"는 성립하지 않는다. D1LADDER Phase Q는 E_min보다 0.05 kcal/mol 넘게 높은 행만 바꿨다(`refs_q.py` `THR_REPLACE`). 또 `Q_keys.parquet`의 E_min은 Phase V(20개 key 낮춤) 이전 값이다. V가 정한 key는 `src_job`이 없다. | E_min = cr2 행 중 그 key의 최솟값(`/gpfs/tmp_cpu2/yeseo1ee/d1_ladder/refs_cr2.parquet`, V 이후). R-G2는 "key마다 cr2 값의 퍼짐 ≤ 0.05 kcal/mol"로 판정한다. V가 정한 key의 출처는 `D1cr2:V:<Vid>_<cid>`, 기준 xyz는 `cr2_V_refs/` 파일. key는 cr2 key를 만든 것과 같은 RDKit(reactot, 2026.03.2)으로 만든다. |
