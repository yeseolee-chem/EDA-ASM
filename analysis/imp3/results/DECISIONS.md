# IMP3 — 결정 · 편차 · 버그 기록

사용자 지시(2026-11-30): "cluade.md 준수. 모든 분기마다 추천 옵션 진행." 지시서 0-5절대로, 정해지지 않은 선택은 추천 쪽으로 정하고 여기에 적는다
(상황 / 선택지 / 고른 것 / 이유). 코드는 `gnn3/gnn3/training.py`(→ `im_training.py`), `analysis/gnn3r2/gr_common.py`(→ `im_common.py`),
`analysis/espb/{compare,figures}.py`, `gnn3/jobs/run.slurm`, `analysis/espb/jobs/{py.slurm,env.sh}`에서 복사했다(`results/COPY.json`, `COPY_DIFF.patch`).

## 실행 전 결정

| # | 상황 | 선택지 | 고른 것 | 이유 |
|---|---|---|---|---|
| DEC-1 | S0 job 스크립트가 2-1절 표에 없다 | (a) `jobs/s0.slurm` 추가 (b) 로그인 노드에서 직접 실행 | (a) `jobs/s0.slurm` (ESPB·GNN3R2의 s0 job과 같은 방식: origin/espb fetch, 디스크 여유 측정, reactot로 `s0_start.py`) | CLAUDE.md: 로그인 노드에서 python 금지 |
| DEC-2 | EQ 층의 이웃 합을 결합 목록 + `index_add_`로 모으는데(7-2), CUDA `index_add_`는 기본적으로 비결정적이다 | (a) EQ 프로세스에서만 `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` (b) 그대로 둠 (c) 모든 arm에 적용 | (a) | (c)는 GNN3 arm의 cuBLAS 설정을 바꿔 R0의 bit 재현을 깨뜨릴 수 있다. (b)는 같은 명령 재실행이 다른 수를 낸다. 결정론 모드에서 지원되지 않는 연산이 있으면(`--selftest`의 GPU 2-epoch fit이 확인) `warn_only=True`로 물러나고 `EQ_selftest.json`에 적는다 |
| DEC-3 | unit gate(R0-1…3, AP-3…5, EQ-1…4)의 기록 위치 | (a) unit json 안 (b) 별도 파일 | (b) `$IM/units/<이름>.gates.json`; R0는 `results/R0_check.json`, EQ 학습 전 검사는 `results/EQ_selftest.json`; `collect.py`가 `results/C_units.csv`·`C_report.json`에 모은다 | unit json은 `run_unit`이 gate 전에 쓰므로(캐시 단위) 분리하는 편이 멱등성에 안전하다 |
| DEC-4 | PaiNN 원형에는 LayerNorm이 없고 GNN3 층에는 있다 (7-2) | (a) 스칼라에만 LayerNorm (b) 없음 | (a) 지시서대로 스칼라에만 | 벡터에 LayerNorm을 걸면 등변성이 깨진다; GNN3와의 차이를 층의 방향 정보로 한정 |
| DEC-5 | P-3 표본 seed "20261130"이 fold마다 같은 seed인지 한 생성기를 이어 쓰는지 불명확 | (a) fold마다 `default_rng(20261130)` (b) 한 생성기 | (a) | 문자 그대로; 재현이 쉽다 |
| DEC-6 | 사전 등록 전 코드 검증 수단 | (a) `train_unit.py --smoke`(2 epoch, 1칸, seed 2개, 짝 수십 개, `$IM/smoke`에만 씀, gate 없음) (b) 바로 R0 | (a) | 사전 등록 뒤 수정은 재등록이 필요하다(5절). smoke 결과는 어떤 판정에도 쓰지 않는다 |
| DEC-7 | AP 추가 짝 가운데 기존 학습 짝과 같은 (a, b) 조합이 있을 수 있다(anchor 반응이 a_q인 경우) | (a) 그대로 둠 (b) 제거 | (a) 지시서 4-1에 제거 규칙이 없다; 개수만 `P_report.json`(P-4 `extra_equal_to_a_training_pair`)에 적는다 | 규칙 추가는 사전 등록 범위를 넓힌다 |
| DEC-8 | EQ 메시지의 방향: 결합 (i, j)마다 양방향 edge | (a) 양방향 (b) 단방향 | (a) 인접 행렬이 대칭이므로 (i, j)·(j, i) 둘 다 edge | GNN3 층도 양방향으로 메시지를 보낸다 |
| DEC-9 | 보조 비교의 "anchor 짝" 집합 | (a) test_all에서 ref_kind = anchor (b) P_sens | (a) | P_main·P_sens는 reference 짝만 담는다 |
| DEC-10 | 9-2절 표 3종(E_metrics, E_rank, E_breakdown)에 cause 표가 없다 | (a) 3종만 (b) ESPB처럼 E_cause 추가 | (a) | 지시서 그대로 |
| DEC-11 | AP·EQ·LC 배열의 fold 지정 | `--fold-from-array`(fold = `$SLURM_ARRAY_TASK_ID`) 옵션을 `train_unit.py`에 둔다 | — | `py.slurm`의 `@I` 치환은 `run.slurm`에 없다(원본 그대로 두기 위해 스크립트 쪽에서 처리) |
| DEC-12 | R0 job의 `--selftest`와 `CTRL`을 한 job에서 ':::'로 잇는다 | — | selftest가 실패하면 CTRL과 뒤 array가 모두 멈춘다 | 12절 표의 "R0 = selftest ::: CTRL" 그대로 |
| DEC-13 | C·E·F·R 코드(collect, compare, figures, report)는 학습이 끝나야 처음 돈다 | (a) 사전 등록 전에 가짜 unit으로 한 번 돌려 본다 (b) 끝난 뒤 고친다 | (a) `fake_units.py`가 GNN3R2 CV 예측 + seed 잡음으로 가짜 unit을 `$IM/smoke/fake_units`에 만들고, `IMP3_UNITS`·`IMP3_RESULTS` 환경 변수로 입력·출력을 `$IM/smoke/`로 돌려 네 스크립트를 돌린다. 가짜 결과는 어디에도 쓰지 않는다 | compare.py는 등록 파일이라 뒤에 고치면 재등록이 필요하다 |
| DEC-14 | `im_common.RES`를 둘로 나눈다 | — | `RES_FIXED` = 학습 전에 만드는 commit 입력(S0, P, lc_splits, 사전 등록, R0, EQ selftest), `RES` = C/E/F/R 출력(`IMP3_RESULTS`로만 바꿀 수 있음, 기본은 같은 폴더) | DEC-13의 dry run이 진짜 결과 폴더를 건드리지 않게 |
| DEC-15 | `gnn3.data.PairDataset`이 라벨 파일을 `B_label_report.json`의 **절대 경로**(gnn3r2 worktree)로 찾아 이 worktree에서는 항상 실패한다(smoke job 1104650) | (a) `im_common.check_label_report`가 파일 이름 + sha256으로 같은 검사를 하고 `label_report=None`으로 PairDataset을 만든다 (b) gnn3 코드 수정 | (a) | 기존 코드는 고치지 않는다(지시서). 검사 내용은 같다(all_pass, F_pairs_r.csv sha256) |
| DEC-16 | 사전 등록 전 코드 검토(검토자 6 + 반박자 2/건)에서 확인된 결함 | — | 고쳤다: (R-1) Phase P의 arm gate(P-3/4 → AP, P-5~7 → LC) 실패가 전체를 막았다 → `prep.py`는 P-1만 차단 gate로 두고 `arms_stopped`를 적으며 exit 0, `prereg.py write`는 P-1만 요구, `train_unit.py`는 중단된 arm을 거부(exit 3); (R-2) fit 캐시가 코드 버전과 고른 칸을 몰랐다 → 지문에 `im_training.py`(EQ는 `eq_model.py`도)의 sha256을 넣고, final fit 기록에 cell을 적어 지금 고른 (cell, best_epoch)와 비교, 다르면 TrainingError; (R-3) 원본 함수(seed_everything, identity_penalty_loss, swap_pair_order, iterate_training_batches, check_antisymmetry, check_no_leak, predictions_kcal)를 복사 대신 `gnn3.training`에서 import(3-3 마지막 줄); (R-4) TrainingError가 traceback으로 끝나 gate 파일이 없었다 → `<unit>.gates.json`에 ok false로 적고 exit 3; (R-5) EQ selftest의 EQ-1·EQ-2를 CPU float64로(7-3), GPU 2-epoch fit은 결정론 확인용으로 별도; (R-6) `CUBLAS_WORKSPACE_CONFIG`는 `--arm EQ`/`--arm=EQ`에만 두고 다른 arm은 상속값을 지움; warn_only 모드는 경고를 보이게 하고 `environment()`에 기록; (R-7) `P_report.json`(timestamp 포함)은 등록 sha256에서 빼고 내용 파일만 등록, `prep.current()`는 입력 sha256도 확인; (R-8) `compare.py`: P_main para 묶음 중복 제거, 학습 곡선 점의 비율 라벨을 반복문에서 모음, 비용 표를 (arm, model) 한 줄 + 칸별 열로; (R-9) `report.py`: C/E가 없는 중단 경로에서도 1·6·8절을 쓰고, 보조 표의 판정 열을 "방향(설명용)"으로, arm 행의 비고를 조건에 맞게; (R-10) fig2의 외삽 구간을 점선·빈 원·"extrapolation, not measured"로 구분; (R-11) `submit_train.sh`에 squeue 칸 수 검사, 로그인 노드 mkdir 제거; `run.slurm`의 추가 주석 줄 제거; `--units` 이름 검증 | 지시서 0-5(3): 버그는 고치고 적는다 |
| DEC-17 | 사전 등록 뒤 코드를 고쳐 다시 등록할 때 끝난 unit의 처리 | — | 지문에 코드 sha256이 들어가므로 캐시된 fit은 스스로 거부된다(TrainingError). 영향을 받는 unit은 `$IM/units/<이름>/`(fit 캐시)과 `<이름>.json`·`.parquet`·`__seed*.pt`·`.gates.json`을 **모두** 지운 뒤 같은 명령으로 다시 낸다 | 지시서 5 "이미 끝난 unit … 지우고 다시 돌린다" |
