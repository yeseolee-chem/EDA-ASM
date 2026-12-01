# ABL3 — 결정 · 편차 · 버그 기록

사용자 지시(2026-12-01): "claude.md 준수. 모든 분기는 추천 옵션으로 진행." 지시서 0-6절대로, 정해지지 않은 선택은 추천 쪽으로 정하고 여기에 적는다
(상황 / 선택지 / 고른 것 / 이유). 우선순위 (a) arm 사이 비교가 공정한 쪽 (b) test 점수를 보지 않고 정할 수 있는 쪽 (c) 계산이 적은 쪽.
코드는 `analysis/imp3/`(im_training → ab_training, im_common → ab_common, train_unit, prep, prereg, s0_start, collect, compare, figures, report,
fake_units, jobs)에서 복사했다(`results/COPY.json`, `COPY_DIFF.patch`).

## 실행 전 결정

| # | 상황 | 선택지 | 고른 것 | 이유 |
|---|---|---|---|---|
| DEC-1 | S0 job 스크립트가 2-1절 표에 없다 | (a) `jobs/s0.slurm` (IMP3 DEC-1과 같은 방식) (b) 로그인 노드에서 실행 | (a) origin/imp3 fetch, 디스크 여유 측정, reactot로 `s0_start.py`; `prep_chain.slurm` 안에서 bash 단계로도 돈다 | CLAUDE.md: 로그인 노드에서 python 금지 |
| DEC-2 | 학습 전 사슬(S0 → mkdir → P → 자체 검사 → smoke → 사전 등록 → 가짜 dry run)을 IMP3처럼 job 8개 의존성 사슬로 내면, IMP3 job 16개가 queue에 있어 MaxSubmit 20을 넘는다 | (a) 한 job(`jobs/prep_chain.slurm`, CPU 8코어 48 GB)에서 단계를 차례로 실행, 인터프리터만 단계마다 바꿈 (b) IMP3가 끝날 때까지 기다림 (c) 로그인 노드에서 단계별로 제출 | (a) mkdir job 1개 + 사슬 job 1개 = 2칸 | (c)는 로그인 노드 대기를 만든다(CLAUDE.md). 단계가 실패하면 그 자리에서 멈추고 인자로 그 단계부터 다시 낸다 |
| DEC-3 | 12절 제출 사슬: arm 12개 × 5칸 = 60칸을 afterany 묶음으로 내려면 한 번에 15칸이 비어 있어야 하는데 IMP3가 칸을 차지한다 | (a) 런처 job(`jobs/launcher.slurm`, cpu 1코어)이 compute node에서 `squeue`를 보며 R0 → arm array(지시서 12절 순서, afterok R0) → X → collect → compare → figures ::: report를 20칸 안에서 차례로 제출 (b) 로그인 노드 cron이 틈날 때마다 sbatch (c) IMP3가 끝날 때까지 대기 | (a) CLAUDE.md "launcher 자체를 sbatch job으로" 방식 | (b)는 로그인 노드에서 파일 검사가 필요하다(사용자 11-05 지시: 로그인은 one-shot sbatch와 git만). 런처는 멱등(끝난 unit · 대기 중 job은 건너뜀)이고 48 h 벽에서 같은 명령으로 다시 낸다 |
| DEC-4 | Phase X(8절)는 "GPU, `predict_pairs_fast`"로 적혀 있다 | (a) unit이 저장한 최종 5개 평균 예측으로 CPU에서 계산: yhat = f(a,b), `yhat_rev` = f(b,a) (test pool 모든 짝), `self_mean.npy` = f(a,a) (test 반응 모두) — 모두 `predict_pairs_fast`로 unit이 만든 값 (b) GPU에서 다시 예측 | (a) `consistency.py`, CPU | 수치가 같다(같은 네트워크 · 같은 함수 · 같은 평균). GPU 재예측은 계산만 더 든다(우선순위 c). X-1은 모든 test pool 짝 · 모든 test 반응을 덮는다 |
| DEC-5 | `results/C_fam.parquet`(짝 275,455 × 타깃 4 × 모델 12 ≈ 1,300만 행)는 git에 넣기엔 크다 | (a) `$AB/C/C_fam.parquet` + `results/C_fam_index.json`(sha256, 행 수, 모델별 짝 수) (b) 그대로 results/에 commit | (a) | CLAUDE.md: scratch 산출물은 commit하지 않는다. `C_ref.parquet`(8,175짝 × 4 × 13)은 results/에 둔다 |
| DEC-6 | 타깃 scale "pool 전체에서 열마다 표준편차(ddof 0, 평균은 빼지 않음)" (3-2) | (a) `np.std(axis 0)`(평균을 빼서 구한 표준편차)로 나누기만 하고 타깃에서 평균은 빼지 않음 — `gnn3.data.Standardizer`와 같은 뜻 (b) RMS(평균을 안 뺀 제곱평균제곱근) | (a) `ab_training.pool_target_scale` | GNN3R2 Standardizer의 "mean NOT removed"와 같은 의미; C-8이 따로 계산한 std와 1e-12로 비교 |
| DEC-7 | REF arm의 누출 검사(A-1 "REF는 원래 `check_no_leak`") | (a) 원래 `check_no_leak`(짝 수준) + U-8의 반응 수준 부분(V_fam · test pool 반응 ∉ 학습 반응)을 `leak["rows"]`로 함께 기록 (b) 원래 것만 | (a) `ab_training._leak` | REF는 검증 · test를 pool 짝으로 내므로 반응 수준 검사도 필요 |
| DEC-8 | unit gate의 기록 위치와 A-1 범위 | — | `$AB/units/<이름>.gates.json`(IMP3 DEC-3과 같음); A-1에 "최종 fit의 pool = fam_train 표 전체"와 "test pool 반응 = fold test 반응"을 더해 pool 표와 분할이 어긋나면 그 arm을 멈춘다 | 어긋남은 코드 결함이므로 결과로 삼지 않는다 |
| DEC-9 | `collect.py`에서 gate가 실패한 arm | (a) 그 arm을 자동으로 빼고 `stopped_arms`에 사유를 적은 뒤 계속(B0 실패 · C-2 실패만 exit 3) (b) IMP3처럼 exit 3 후 `--arms`로 수동 재실행 | (a) | 지시서 11 "그 arm만 중단"; 사람 손이 덜 든다. unit이 아직 없으면 exit 2(학습 미완) |
| DEC-10 | unit parquet 열(3-3 끝: a_rxn, b_rxn, fold, arm, target, y, yhat, yhat_seed_sd) | — | `model`, `yhat_rev`(f(b,a) 평균), `core`, `ref_pair_id`, `ref_sign`, `in_P_main`을 더한다; unit 폴더에 `self_mean.npy`(f(a,a))와 seed별 `final_<j>_rev.npy` · `_self.npy` | X(DEC-4)와 C(9-1)가 바로 쓴다 |
| DEC-11 | `gnn3.data.PairDataset`이 라벨 파일을 `B_label_report.json`의 절대 경로(gnn3r2 worktree)로 찾아 이 worktree에서 실패한다 | (a) `ab_common.check_label_report`가 파일 이름 + sha256으로 같은 검사, `label_report=None` (b) gnn3 수정 | (a) (IMP3 DEC-15와 같음) | 기존 코드는 고치지 않는다 |
| DEC-12 | 사전 등록 전 검증 수단 | — | `train_unit.py --smoke`(2 epoch, 1칸, seed 2개, 짝 수십 개, `$AB/smoke`) CTRL + 12 arm; `fake_units.py`로 가짜 unit을 만들어 consistency / collect / compare / figures / report를 `ABL3_UNITS` · `ABL3_RESULTS` · `ABL3_X` · `ABL3_C`로 `$AB/smoke/`에 돌린다(IMP3 DEC-6 · DEC-13) | smoke · 가짜 결과는 어떤 판정에도 쓰지 않는다 |
| DEC-13 | 자체 검사(7-2)의 범위 | (a) C-1 … C-8을 CPU float64로만 (b) IMP3처럼 GPU 2-epoch 결정론 fit도 | (a); GPU 검사는 R0(CTRL fold 4, bit 재현)가 맡는다 | GNN 경로와 cuBLAS 설정은 IMP3와 같다 |
| DEC-14 | A-3(max abs(barrier − Σ) ≤ 1e-4)은 "SumBarrier arm"에만 | — | Y4는 값만 기록(`required false`) | Y4는 합이 정확히 성립하지 않는다(L_id 벌점만) |
| DEC-15 | PLAIN · PLAINFLIP의 M-1과 X-1 | — | M-1은 기록만(U-3); X-1 위반 크기는 결과로 보고(11절 "PLAIN의 반대칭 위반이 큼 → 중단 아님") | 지시서 그대로 |
| DEC-16 | 10-2 "화합물 표기는 RDKit 구조식으로" | — | 보고서는 집계 표만 쓰고 개별 반응 · 치환기를 예로 들지 않으므로 구조식 그림을 만들지 않는다 | 예를 들 필요가 없다 |
| DEC-17 | 상대 차 r의 CI는 "같은 재추출"에서 | — | `compare.bootstrap_relative`가 `M.bootstrap_mae_difference`의 연산을 그대로 다시 하여(seed 20261019, 같은 가중치) MAE_arm* / MAE_B0*를 얻고, 절대 d · CI · p가 M의 값과 **정확히** 같은지 확인한다(다르면 STOP) | 등록된 함수와 같은 재추출임을 코드로 보증 |
| DEC-18 | 보조 비교의 기준과 GNN3R2 행 | — | 보조 비교도 모두 B0 대비; GNN3R2는 "GNN3R2 vs B0"(P_main all · para, test_all)로 d · r만 적고 판정 없음(9-4) | 지시서 9-4 |
| DEC-19 | fig2의 x(가중치 수) | — | 고른 칸의 가중치 수를 fold 5개 평균 | fold마다 고른 칸이 다를 수 있다 |
| DEC-20 | 자체 검사 C-4의 "불변"만 보면 검사가 공허할 수 있다 | — | B0(대조)에서 같은 교란(원자 · 전역 · 결합)이 출력을 ≥ 1e-6 바꾸는지도 함께 확인 | 검사가 실제로 무언가를 재는지 보증 |
| DEC-21 | smoke(DEC-12)의 pool | — | smoke 분할의 inner_train / inner_val / test 반응으로 fam 표를 잘라 pool · V_fam · test pool을 만든다(`FoldPools.subset`) | 진짜 pool 규칙(5-2)을 작은 집합에 그대로 적용 |
| DEC-22 | 사전 등록 전 코드 검토(검토자 6 + 반박자 2/건; 2026-12-01)와 첫 prep 사슬(job 1105882: S0 통과, P 통과 — 계열 182, 전체 짝 277,374, P-2 기대값 일치 —, 자체 검사 C-3 실패 2.6e-8 > 1e-9)에서 확인된 결함 | — | 고쳤다: (R-1) `SumBarrier.target_scale` buffer가 float32라 scale이 반올림된 뒤 `.double()`되어 C-3가 1e-9를 넘었다 → buffer를 float64로, `_model64`는 `.double()` 뒤에 scale을 넣는다(학습 float32 수치는 `append_sum`의 cast로 그대로); (R-2) `replace_stale`이 `self_rows.json`(지문 없음)을 stale로 보아 끝난 unit을 모두 옮겼다 → `tune_*/final_*.json`만 본다; (R-3) smoke가 코드 수정 뒤 캐시 지문 불일치로 죽었다 → smoke는 항상 `replace_stale`; (R-4) 가짜 DIFF unit이 이행성 X-2를 어겨 dry run이 X에서 멈췄다 → 반응별 교란을 차로 넣어 정확히 반대칭·이행적으로(PLAIN만 짝 잡음 추가); (R-5) `consistency.py`의 "unit 없음" 판정을 collect와 같게(gates.json 유무) 하고, 없음 기록의 `arms`를 dict로(`arms_requested` 추가), report/compare가 dict만 받게; (R-6) `E_consistency.csv`에 열 이름 고정(빈 표도 머리글); (R-7) report의 `prim.n.iloc[0]`을 빈 표에서 보호, DEC-14 본문의 세로줄 기호 제거(표 파서); (R-8) 런처: `squeue -r`로 array 원소를 세고(비확장 `squeue`는 대기 array를 한 줄로 센다), R0 의존성을 제출 직전마다 다시 구하고(끝난 R0 id를 참조하지 않음), sbatch 실패를 감지하고, X 사슬의 afterany 목록을 제출 시점의 queue에서 다시 만들며, `ABL3_RETRY=<arm,…>`로 지정한 arm은 `--replace-stale`로 다시 낸다; `submit_prep.sh` · `submit_train.sh`도 `squeue -r`; (R-9) `prep_chain.slurm` 첫 단계 인자 검증; `compile_check.slurm` 로그를 abl3_prep 폴더로 | 지시서 0-6(3): 버그는 고치고 적는다. 반박 단계 일부는 세션 한도로 끝나지 않아(launcher · report 건) 내가 코드로 직접 확인했다 |

## 학습 중 결정

| # | 상황 | 선택지 | 고른 것 | 이유 |
|---|---|---|---|---|
| DEC-23 | 2026-12-01 06:5x 사용자: "gpu1에 대기열이 길다면 다른 gpu도 가능". gpu1(RTX 3090)은 실행 44 · 대기 42, gpu2(A10)는 실행 18 · 대기 ~9, gpu3–5는 더 길다. 지시서 0-7 "GPU는 RTX 3090만" 완화 | (a) arm array를 `-p gpu1,gpu2 --gres=gpu:1`로(먼저 비는 쪽), R0는 RTX 3090 그대로 (b) gpu1만 유지 | (a) 대기 중이던 B0(원소 2–4) · B0S · REF array를 `scontrol update`로 옮기고, 런처(1106261 → 재제출)의 기본값을 gpu1,gpu2로 바꿈 | R0(bit 재현)는 이미 RTX 3090에서 통과. arm 비교에 GPU 종류(3090 / A10)가 섞이지만 unit마다 GPU 모델을 기록하고(`environment.gpu`, C_units.csv · 비용 표), 그 수치 차이는 seed 차이(B0S)보다 훨씬 작다. 사용자 지시 |
| DEC-24 | 2026-12-01 07:5x 사용자: "gpu 1,2 뿐만 아니라 3456 아무거나 써도 됨. 빠른 것으로 제출" | — | arm array의 partition을 `gpu1,gpu2,gpu3,gpu4,gpu5,gpu6`(RTX 3090 / A10 / A6000 Ada / A6000)으로 넓힘(`scontrol update` + 런처 기본값, 런처 재제출). R0는 RTX 3090에서 이미 통과 | 사용자 지시; GPU 모델은 unit마다 기록 |
