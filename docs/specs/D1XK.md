# D1XK — rel2에서 2-fold 대 4-fold 교차 학습: 안쪽칸 라벨을 더 늘릴지 판정 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(HEAD `32578c9` 또는 그 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XK.md`로 commit한다.
**새 코드:** `analysis/d1x/surrogate/kfold_x.py`, `kfold_eval.py`, `test_kfold.py`, `jobs/kfold.slurm` · **결과:** `analysis/d1x/surrogate/results/kfold/` · **scratch:** `$SK=/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold`
**모델:** pairgnn-share **rel2 `116f38a`**(이하 `$PGS = $SK/pairgnn-share`, GitHub에서 새로 clone). import만 하고 고치지 않는다.
**읽기만 하는 것 (수정·삭제 금지):** D1XS가 만든 파일 전부(`analysis/d1x/surrogate/results/`의 기존 파일, `$SS`), `analysis/d1x/results/`의 등록 파일, `$PGS`, `$PGTOK`, `$XG`, D1 데이터와 실행 트리. D1XS 스크립트(`train_x.py`, `evaluate_d1x.py` 등)는 고치지 않는다(`kfold_eval.py`가 `evaluate_d1x.py`를 import만 한다).
**순서:** 0 점검 → A 결정 기록·스크립트·분할 commit·push(**4-fold 망을 학습하기 전**) → R rel2 사본 → L 데이터 폴더·학습 commit·push → E 예측·판정 commit·push → **멈춤** → (F 최종 모델: 사용자가 "확정"이라고 한 뒤에만)

- 12절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 하고, 로그인 노드에서는 제출·조회·git만 한다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. MaxJobs 10, MaxSubmit 20이며 배열 원소 하나가 한 칸이다. **사용자의 다른 잡(LABEL_REPEAT 등)은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- D1XS 교차 평가(보조, 옛 모델 `84e9ce4`, 190행·16 core)에서 barrier MAE는 안쪽칸 라벨 λ = 0, 50, 100, 최대(평균 114.5개)에 1.892, 1.792, 1.779, 1.761 kcal/mol이었다. 마지막 걸음(100 → 최대)은 −0.017(95 % [−0.049, +0.013])이라, 감소가 다시 빨라지는지 멈추는지 이 자료로는 가릴 수 없다.
- **사용자 결정 (2026-12-20 09:42 KST, 카드 "4-fold로 먼저 판정"):** DFT를 더 돌리기 전에, 이미 있는 229개 라벨로 학습 라벨 수를 평균 114.5 → 171.7개로 늘렸을 때 오차가 얼마나 더 떨어지는지 잰다. 계속 떨어지면 라벨링을 더 하고, 평평하면 모델을 확정한다. → D-35
- 방법: 같은 190행을 두 번 평가한다. **K2**는 D1XS와 같은 2-fold(행이 속한 반을 본 적 없는 앙상블), **K4**는 각 반을 다시 둘로 나눈 4-fold(행이 속한 4분의 1만 본 적 없는 앙상블)다. 행마다 K2의 학습 집합이 K4의 학습 집합에 포함되므로(같은 반의 다른 4분의 1이 더해짐) 차이는 "라벨 약 57개를 더한 효과"다. 둘 다 rel2 모델로 학습해 모델 판의 차이가 섞이지 않게 한다. rel2 λ = 0(최종 망 5개)도 같은 행에서 평가해 D1XS 효과가 rel2에서도 나오는지 함께 본다.
- 두 예측(D1XS 결과에서 미리 계산, 10절): 로그 꼴로 줄어들면 Δ₄₂ ≈ −0.013, 마지막 걸음의 라벨당 기울기가 그대로 이어지면 Δ₄₂ ≈ −0.067. 판정선은 그 가운데 −0.040이다.
- 비용: 망 60개(K2 2개 × 10 + K4 4개 × 10). rel2 최종 망은 A10에서 seed당 약 1,320 s였으므로 약 22 GPU-h, 예측은 1 GPU-h 미만이다. DFT는 없다.

## 2. 이름

| 이름 | 값 |
|---|---|
| `$SK` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold` (새로 만든다; job 파일의 `D1XK_SCRATCH`) |
| `$PGS` | `$SK/pairgnn-share` = GitHub `yeseolee-chem/pairgnn-share`의 `116f38a9194ae17b50a8884f30d311742bd3f1b8` (rel2) |
| `$SS`, `$XG` | D1XS scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate`, D1XG2 scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x/g2` (읽기만) |
| `$PGENV`, `$PGTOK` | `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn`, `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens` |
| `results/` | `analysis/d1x/surrogate/results/` (`results/kfold/`가 이 지시서의 결과 폴더) |
| 반 E / T | 9-3 분할의 eval / train 행 |
| fold E1, E2, T1, T2 | 반을 다시 둘로 나눈 4분의 1(3절) |
| 자격 행 | D-31 (1)과 같다: `labels_d1x_3ch_f.parquet`에 있고 P-4를 통과한 축 앵커 ≥ 1 (229행) |
| 평가 행 | D-31 (4)와 같다: `labels_d1x_3ch_f.parquet`에 있고 P-4를 통과한 축 앵커 2개 (190행) |
| K2_E, K2_T | 반 E(T)를 평가하는 앙상블. Add = 다른 반의 자격 행 전부 = D1XS primary(swap) λ = 최대 |
| K4_f | fold f를 평가하는 앙상블. Add = f 밖의 자격 행 전부 |
| K1_all | Add = 자격 행 229개 전부 (Phase F 전용) |
| 망 번호 i | 앙상블 안의 망 번호. seed = 20261019 + i. K2·K4는 i = 0…9, λ = 0과 K1_all은 i = 0…4 (rel2 `K.FINAL_SEEDS`와 같은 번호) |
| n2(r), n4(r) | 평가 행 r을 평가하는 K2, K4 앙상블의 Add 행 수 |

## 3. 분할과 앙상블 (D-35 (1), (2))

**분할 규칙.** `analysis/d1x/results/split_d1x.csv`의 269행을 쌍극자마다 `order_rank`(π_d 순서) 순으로 놓고 위치 k = 1, 2, …를 매긴다. 9-3은 홀수 k를 eval, 짝수 k를 train으로 정했다(스크립트가 확인). 같은 번갈아 배정을 반 안에서 이어 간다: k mod 4 = 1 → E1, 3 → E2, 2 → T1, 0 → T2. 라벨 값은 읽지 않는다(`labels_d1x_3ch_f.parquet`는 `job_id` 열만 읽는다).

| fold | 자격 행 | 평가 행 | 평가 앙상블 K2 (Add 수) | 평가 앙상블 K4 (Add 수) |
|---|---|---|---|---|
| E1 | 57 | 50 | K2_E (113) | K4_E1 (172) |
| E2 | 59 | 46 | K2_E (113) | K4_E2 (170) |
| T1 | 56 | 44 | K2_T (116) | K4_T1 (173) |
| T2 | 57 | 50 | K2_T (116) | K4_T2 (172) |
| 합 | 229 | 190 | n2 평균 114.48 | n4 평균 171.75 |

**데이터 폴더의 예상값** (rel2 `pipeline/model/data` + Add 행, 이 저장소의 커밋된 파일로 미리 만들어 본 값):

| 앙상블 | Add 행 | 축 앵커 짝 | 반응 수 | 짝 수 | `reactions.csv` sha256 앞 12자리 |
|---|---|---|---|---|---|
| K2_E | 113 | 207 | 8,704 | 277,389 | `3a46965a60bd` (= D1XS `primary_lammax_o1`) |
| K2_T | 116 | 212 | 8,707 | 277,394 | `69b02623b947` (= D1XS `swap_lammax_o1`) |
| K4_E1 | 172 | 312 | 8,763 | 277,494 | `cddc9de2051b` |
| K4_E2 | 170 | 314 | 8,761 | 277,496 | `663364c77688` |
| K4_T1 | 173 | 319 | 8,764 | 277,501 | `ecaf847c9ae3` |
| K4_T2 | 172 | 312 | 8,763 | 277,494 | `b9f8de90c9c3` |
| K1_all | 229 | 419 | 8,820 | 277,601 | `e12fac05d495` |

K2_E·K2_T의 데이터가 D1XS λ = 최대와 바이트 단위로 같다(rel2의 `pipeline/model/data`가 `84e9ce4`와 같기 때문). 그래서 K2와 D1XS λ = 최대의 차이는 모델 판(rel2: 6 × 64, 97 epoch, 전역 특성 138개·원자 열 10개·결합 종류 2개)뿐이다.

## 4. Phase 0 — 점검

0. 셸에서 `export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x SK=/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold SS=/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate`를 먼저 정한다. 아래 `sbatch`는 모두 `cd $WT`에서 낸다(job 파일 경로가 상대 경로).
1. `cd $WT && git fetch origin && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor 32578c9 HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 번호가 D-34이고 D-35가 없어야 한다. 있으면 STOP.
3. `$SS/data/primary_lammax_o1`, `$SS/data/swap_lammax_o1`, `$SS/pairs_d1x.csv`가 있는지 적는다(없으면 K-1 (d)와 E-1 비교를 건너뛴다. STOP 아님).
4. job 자리: `squeue -u $USER`로 실행 중 수와 전체 수를 세어 `free_run = 10 − 실행 중`, `free_submit = 20 − 전체`를 적는다. 모든 제출은 이 안에서 한다. GPU 파티션은 `sinfo -p gpu3,gpu4,gpu5 -o "%.9P %.6t %.10G %C"`로 본다.

## 5. Phase A — 결정 기록·스크립트·분할 commit·push (학습 전)

**이 단계의 push가 끝나기 전에는 어떤 4-fold 망도 학습하지 않는다.**

1. `analysis/d1x/results/DECISIONS.md` 끝(D-34 행 바로 뒤, Phase X 표 안)에 13절의 **D-35** 행을 그대로 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
2. `analysis/d1x/surrogate/`에 14절의 네 파일을 글자 그대로 옮긴다. sha256이 14절 값과 같아야 한다(다르면 STOP).
3. 가짜 자료 시험: `sbatch -p cpu1,cpu2 -J d1xk_test --export=ALL,ENVN=reactot,SCRIPT=surrogate/test_kfold.py,ARGS=/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold/test analysis/d1x/jobs/py.slurm`. 마지막 줄이 `ALL PASS`가 아니면 STOP. (사례 세 가지: 계속 감소 → A, 평평 → B, `ens.csv`를 1e-6 바꿈 → KV-1 STOP.)
4. 분할: `sbatch -p cpu1,cpu2 -J d1xk_folds --export=ALL,ENVN=reactot,SCRIPT=surrogate/kfold_x.py,ARGS=folds analysis/d1x/jobs/py.slurm`. exit 0이어야 한다(exit 3 = K-0 실패 → STOP). 확인:
   - K-0 (스크립트가 검사): 9-3 홀짝 배정, K2_E·K2_T의 Add = `add_sets.csv`의 primary·swap λ = 최대(o = 1), 3절 표의 행 수, 행마다 K2 집합 ⊂ K4 집합이고 그 행은 어느 쪽에도 없음, 기준 기울기를 `results/crossfit/per_reaction_AE.csv`에서 다시 계산한 값이 b_ref = −0.03123, s_last = −0.001162와 같음(차 ≤ 5e-6, 5e-7).
   - `results/kfold/K0_report.json`의 `reference`: h_flat −0.012669, h_lin −0.066540, midpoint −0.039604.
   - sha256: `folds.csv` `9c9e43c23c63306c1de09457a9cfa3eb3710976bfad66d95a2c33dcabe2f867d`, `k_sets.csv` `4f5422a7025f03e740e90e8b99a718477ca8d4d8b8ccf14f9882668178f489e1`. 다르면 다른 줄을 보고하고 계속한다(K-0이 통과했으면 STOP 아님).
5. 이 파일을 `docs/specs/D1XK.md`로 둔다. commit `D1XK A: D-35 (before any 4-fold network is trained), scripts, folds` → push. push한 commit을 `results/kfold/A_commit.txt`에 적어 다음 commit에 넣는다.

## 6. Phase R — rel2 사본

1. `mkdir -p $SK && git clone https://github.com/yeseolee-chem/pairgnn-share $SK/pairgnn-share && git -C $SK/pairgnn-share checkout --detach 116f38a9194ae17b50a8884f30d311742bd3f1b8`. 원격 main이 `116f38a`보다 앞서 있어도 `116f38a`를 쓴다(그 사실만 보고).
2. sha256이 아래와 같아야 한다(다르면 STOP):

| 파일 (`$PGS/pipeline/results/model_final/`) | sha256 |
|---|---|
| `final.json` | `1c8ad0bdbaaa0723e8fac9446ccfd671c9f4f762de602041a891ff0bc3a0b4c3` |
| `final_seed0.pt` | `0446cc10cd403f97d0a9947ba20831e50fec865dd254fb5403385fa878747310` |
| `final_seed1.pt` | `1898034ca3187ac49244e0d128e47a7086ba35f4c35f9d540090e97dc130d1c0` |
| `final_seed2.pt` | `e6dd48e1727c803f90c3aed1fcbcb61cf0ca5b387bf5d49a6c9fa3394185229b` |
| `final_seed3.pt` | `a769777f1262cee525d904b8f6afa07444dc0b09020f914b74a1295d0e39d24c` |
| `final_seed4.pt` | `eece2741516ea8dcaaf93b04fc1706606a86de3b0d7c2e5798db2a2499c239a6` |

3. `final.json`의 setting: cell 6 × 64, 97 epoch; seed 20261019–20261023. 스크립트는 HEAD, 추적 파일 변경 없음, `pairgnn`을 `$PGS`에서 import하는지 매번 확인한다(`rel2_imports`).

## 7. Phase L — 데이터 폴더와 학습

1. **prep (CPU):** `sbatch -p cpu1,cpu2 -J d1xk_prep analysis/d1x/surrogate/jobs/kfold.slurm prep`. exit 0, `results/kfold/K_prep.json`의 `stop`이 비어 있어야 한다.
   - 토큰: `$SK/tokens_all/` = D1 8,617개(`$PGTOK`, rel2 `upstream_data/dataset/token_manifest.csv`의 sha256과 같아야 함. rel2에서 `T_manifest.csv`가 `token_manifest.csv`로 이름이 바뀌었다)와 D1X 236개(`$XG/fu2/tokens`, `$XG/add1/fu2/tokens`; `results/T_manifest_all.csv`의 sha256과 같아야 함)의 symlink.
   - K-1 (STOP): (a) Add 행 3채널 ≤ 1e-9, (b) `Dataset`이 열림, (c) 짝 수 = 3절 표, (d) K2_E·K2_T에 덧붙인 바이트 = D1XS λ = 최대 폴더의 덧붙인 바이트(`$SS` 폴더가 없으면 건너뜀). (e)는 보고만: rel2 기반 파일 = D1XS 기반 부분(예상: 모두 같음).
   - 반응 수·짝 수·`reactions.csv` sha256이 3절 표와 다르면 다른 값을 보고하고 STOP.
2. **학습 (GPU):** 망 60개. `n = min(10, free_submit)`, 동시 실행은 `free_run`까지: `sbatch -p <GPU 파티션> --gres=gpu:1 --array=0-<n-1>%<free_run> -J d1xk_L analysis/d1x/surrogate/jobs/kfold.slurm train --ntasks <n>`. 망 k(K2_E 0…9, K2_T 0…9, K4_E1 0…9, … 순서)는 task k mod n이 맡는다. n = 10이면 task마다 6개, A10 기준 약 2.3 h다.
   - 되도록 한 GPU 종류(rel2 최종 모델과 같은 A10이 있으면 A10)에서 돌린다. 섞이면 `K_runs.csv`의 `gpu` 열로 보고한다(STOP 아님).
   - 이미 `.pt`와 `.json`이 있는 망은 건너뛴다. 잘린 task는 같은 명령으로 다시 내면 이어진다.
   - `train_final`의 antisymmetry 검사가 실패하면 STOP. task에 GPU가 보이지 않으면 스크립트가 멈춘다(STOP 아님, 파티션을 고쳐 다시 낸다).
3. **runs (CPU):** `... kfold.slurm runs` → `results/kfold/K_runs.csv` 60행(ens, 망 번호, seed, n_reactions, n_pairs, seconds, antisymmetry_ok, gpu, pt sha256, 데이터 sha256). n_reactions·n_pairs가 3절 표와 같아야 한다.
4. commit `D1XK L: 2-fold and 4-fold ensembles on rel2 (60 networks)` → push.

## 8. Phase E — 예측과 판정

1. **짝 파일 (E-1):** `sbatch -p cpu1,cpu2 -J d1xk_pairs --export=ALL,ENVN=reactot,SCRIPT=surrogate/evaluate_d1x.py,ARGS="pairs --labels $WT/analysis/d1x/surrogate/results/labels_d1x_3ch_f.parquet --anchors $WT/analysis/d1x/surrogate/results/anchors_d1x_p4.csv --out /gpfs/tmp_cpu2/yeseo1ee/d1x/kfold/pairs_d1x.csv" analysis/d1x/jobs/py.slurm`. 419짝(229반응). `$SS/pairs_d1x.csv`가 있으면 `cmp`로 같아야 한다(다르면 STOP). 이 저장소에서 만든 파일의 sha256은 `af3ad4da304628436bcc361b8c82943a45a6c17399c70a4be1800ac927bc1214`이다.
2. **예측 (GPU):** `sbatch -p <GPU 파티션> --gres=gpu:1 -J d1xk_pred analysis/d1x/surrogate/jobs/kfold.slurm predict`. rel2 `predict.py`를 고치지 않고, 망 하나씩(`$SK/pred/<ens>/seed<i>.csv`)과 앙상블 전체(`ens.csv`)로 부른다. λ = 0은 rel2 최종 망 `final_seed<i>.pt`(i = 0…4)다. 파일 72개, 목록과 sha256은 `results/kfold/K_pred.csv`.
3. **판정 (CPU, reactot):** `sbatch -p cpu1,cpu2 -J d1xk_E --export=ALL,ENVN=reactot,SCRIPT=surrogate/kfold_eval.py,ARGS="--labels $WT/analysis/d1x/surrogate/results/labels_d1x_3ch_f.parquet --anchors $WT/analysis/d1x/surrogate/results/anchors_d1x_p4.csv --axis /gpfs/tmp_cpu2/yeseo1ee/d1x/kfold/pairgnn-share/pipeline/model/data/reactions.csv --folds $WT/analysis/d1x/surrogate/results/kfold/folds.csv --ref $WT/analysis/d1x/surrogate/results/kfold/K0_report.json --pred /gpfs/tmp_cpu2/yeseo1ee/d1x/kfold/pred --out $WT/analysis/d1x/surrogate/results/kfold --d1xs $WT/analysis/d1x/surrogate/results/crossfit/summary.json" analysis/d1x/jobs/py.slurm` (`$WT`는 제출 셸에서 펼쳐진다). 공백이 든 `ARGS`가 `--export`로 넘어가지 않으면, `py.slurm`과 같은 머리말(ENVN=reactot)에 이 명령 한 줄만 바꾼 임시 job 파일을 `$SK/jobs/`에 만들어 내도 된다(저장소에는 넣지 않는다). exit 3이면 STOP(KV-1: 망별 예측 평균 = `ens.csv`, KV-2: `evaluate_d1x.surrogate_errors`와 같은 AE, KV-3: 기준값 재현; 모두 ≤ 1e-9).
4. `results/kfold/summary.json`, `per_reaction.csv`의 sha256을 `results/kfold/K_sha256.txt`에 적는다.
5. 보고서 `results/kfold/REPORT_D1XK.md`(한국어, 표 위주, 11절 항목).
6. commit `D1XK E: 4-fold vs 2-fold verdict on rel2 (sha256 in K_sha256.txt)` → push. **여기서 멈춘다.** `kfold_eval.py`가 찍은 다섯 줄과 보고서를 사용자에게 보여 준다. 다음 단계(라벨링 추가, 확정, 보류)는 사용자가 정한다.

## 9. Phase F — 최종 모델 (사용자가 "확정"이라고 한 뒤에만)

- `sbatch -p <GPU 파티션> --gres=gpu:1 -J d1xk_F analysis/d1x/surrogate/jobs/kfold.slurm train --final` → `$SK/models/K1_all/seed0–4/final_seed0.pt` (seed 20261019–20261023, 약 2 GPU-h). `kfold.slurm runs`로 `K_runs.csv`에 5행을 더한다(n_reactions 8,820, n_pairs 277,601).
- 이 모델은 eval 행까지 모두 학습하므로 따로 남은 평가 행이 없다. 오차는 Phase E의 K4 값(평균 171.7개)으로 보고한다(라벨이 더 많으므로 보수적).
- commit `D1XK F: final interior model (rel2 + 229 interior labels)` → push.

## 10. 판정 규칙 (D-35 (3))

**망 하나의 추정값** (D1XS와 같은 고정 앵커 식). 평가 행 r, 축 앵커 j ∈ {XH, HY}, 앵커의 DFT 채널 값 e_j, 망의 짝 예측 ŷ_rj에 대해

  ê_r = ½ Σ_j (e_j + ŷ_rj)   (strain, inter, solv 각각; Σ_j는 두 앵커에 대한 합)
  barrier 추정 = 세 채널 추정의 합

앙상블 추정 = 앙상블 망들의 ê_r 평균. 오차 AE_r = |앙상블 추정 − DFT 라벨|(|·|는 절댓값), MAE = 190행 AE의 평균.

**1차 통계량.** Δ₄₂ = MAE(K4) − MAE(K2), barrier, 두 앙상블 모두 망 10개.

**구간.** 2단 bootstrap B = 10,000(seed 20261220): 한 번 뽑을 때마다 ① core 16개를 복원 추출하고(한 core의 행은 함께 움직임), ② 망 번호 0…9를 복원 추출한다(K2와 K4가 같은 seed 번호를 쓰므로 같은 뽑기를 함께 씀). 뽑힌 망의 평균으로 추정, 뽑힌 행으로 MAE 차를 구한다. 90 % 구간 = 5·95 백분위 [L90, U90]. core 단위 재추출은 Field & Welsh (2007)의 군집 bootstrap이고, 망 재추출은 학습 seed에 따른 흔들림을 구간에 넣기 위한 것이다.

**기준값** (D1XS 교차 평가 결과에서 계산해 미리 고정; 옛 모델의 곡선 모양을 rel2의 예측으로 쓴다는 가정):

- b_ref = −0.03123: λ = 50, 100, 최대(x = 50, 100, 114.484)의 barrier MAE를 ln x에 직선으로 맞춘 기울기(ln은 자연로그)
- s_last = −0.001162: 행마다 (AE_최대 − AE_100) / (최대의 Add 수 − 100)의 평균
- h_flat = b_ref × 평균 ln(n4(r)/n2(r)) = −0.0127 (로그 꼴로 줄어들 때 기대값)
- h_lin = s_last × 평균 (n4(r) − n2(r)) = −0.0665 (마지막 걸음의 라벨당 기울기가 이어질 때 기대값)
- h_mid = (h_flat + h_lin) / 2 = −0.0396

**판정.**

| 판정 | 조건 | 뜻 |
|---|---|---|
| A "계속 감소" | Δ₄₂ ≤ h_mid 그리고 U90 < 0 | 라벨 57개 정도로도 오차가 뚜렷이 줄어 직선 연장에 가깝다. 라벨링 추가의 근거 |
| B "평평" | Δ₄₂ > h_mid 그리고 L90 > h_lin | 직선 연장(−0.067)을 5 % 수준에서 배제한다. 모델 확정의 근거 |
| C "불명확" | 그 밖 | 사용자가 정한다 |

U90 < 0, L90 > h_lin은 각각 한쪽 5 % 검정이다(90 % 구간과 두 단측 검정의 관계: Schuirmann 1987). A와 B는 Δ₄₂가 h_mid의 어느 쪽에 있느냐로 갈리므로 동시에 성립하지 않는다.

**예상 검정력(근사).** D1XS 교차 평가에서 라벨 64개 차이(λ 50 → 최대)의 core bootstrap 표준오차는 0.021이었다. 망 seed 흔들림을 더해 Δ₄₂의 표준오차를 0.022–0.026으로 잡으면, 참값이 h_flat일 때 B가 나올 확률은 약 0.66–0.79, A가 잘못 나올 확률은 약 0.11–0.12이고, 참값이 h_lin일 때 A가 나올 확률은 약 0.82–0.89다. 행 수(190)가 정해져 있어 망을 더 늘려도 이 값은 크게 바뀌지 않는다.

**보고만 하는 것.** 채널별 Δ₄₂(90 % 구간), 쌍극자별 Δ₄₂(core를 쌍극자 안에서 재추출), K2·K4(망 0…4) 대 rel2 λ = 0(같은 seed 번호, 95 % 구간; D1XS 옛 모델의 −0.131과 나란히), 망 하나씩의 MAE와 그 SD, 90 % split-conformal 반폭(λ = 0, K2, K4), rel2 기울기 Δ₄₂ / 평균 ln(n4/n2)와 그것으로 229 → 500, 1,000개를 외삽한 값(측정이 아니라 외삽임을 적는다; 학습 곡선 모양은 가정할 수 없다: Viering & Loog 2023).

## 11. 보고서 `results/kfold/REPORT_D1XK.md`

- 분할 표(3절)와 실제 학습 표(앙상블별 망 수, GPU, 평균 seconds)
- barrier·채널 MAE: λ = 0(rel2, 망 5), K2(망 10), K4(망 10), K2·K4(망 0…4)
- **판정:** Δ₄₂, [L90, U90], h_flat, h_lin, h_mid, 판정 A/B/C
- rel2 재현: K2(망 0…4) − λ = 0, K4(망 0…4) − λ = 0과 D1XS 옛 모델 값(λ 최대 − 0 = −0.131 [−0.178, −0.089])
- 채널별·쌍극자별 Δ₄₂, 망 하나씩의 MAE SD, conformal 반폭, rel2 기울기와 외삽(외삽이라고 적음)
- 한계: 기준값이 옛 모델 곡선에서 왔다는 가정, 190행·16 core라는 크기, 쌍극자 치우침, 4분의 1 분할이 π 순서 번갈아 배정이라는 점

## 12. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `32578c9`의 후손이 아님, D-35가 이미 있음 |
| A | 스크립트 sha256 불일치, `test_kfold.py` 실패, K-0 실패(exit 3) |
| R | rel2 파일 sha256 불일치 |
| L | 토큰 sha256 불일치, K-1 (a)–(d) 실패, 3절 표와 다른 반응·짝 수, antisymmetry 실패 |
| E | E-1 짝 파일이 `$SS/pairs_d1x.csv`와 다름, KV-1–KV-3 실패(exit 3) |
| 언제든 | pairgnn 코드·설정·손실·짝 추출·epoch를 바꾸고 싶어짐; 분할·자격·평가 행을 바꾸게 됨; 판정 규칙이나 기준값을 결과를 본 뒤 바꾸고 싶어짐; D1XS 결과나 등록 파일을 고쳐야 함; 사용자의 다른 잡을 건드려야 함; force push가 필요함; fast-forward 불가 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 13. DECISIONS.md에 덧붙일 줄

| # | 상황 | 결정 |
|---|---|---|
| D-35 | 사용자 결정(2026-12-20 09:42 KST, 카드 "4-fold로 먼저 판정"; 4-fold 망을 학습하기 전). D1XS 교차 평가(보조, 옛 모델 `84e9ce4`, 190행)에서 barrier MAE가 λ = 0, 50, 100, 최대(평균 114.5)에 1.892, 1.792, 1.779, 1.761이었고, 마지막 걸음 −0.017(95 % [−0.049, +0.013])로는 감소가 빨라지는지 멈추는지 가릴 수 없었다. 실행 지시서 `docs/specs/D1XK.md`. | (1) **분할.** `split_d1x.csv`의 행을 쌍극자마다 π_d 순서로 놓은 위치 k(9-3: 홀수 eval, 짝수 train)에서 k mod 4 = 1 → E1, 3 → E2, 2 → T1, 0 → T2. 라벨 값을 보지 않는다. 자격 행(229)과 평가 행(190)은 D-31 (1), (4)와 같다. (2) **앙상블.** K2_E = D1XS primary λ = 최대(Add 113), K2_T = swap λ = 최대(Add 116), K4_f = fold f 밖의 자격 행 전부(Add 170–173). 모델은 pairgnn-share rel2 `116f38a` 최종 설정(6 × 64, 97 epoch)과 `train_final` 그대로이고, 망 seed = 20261019 + i(i = 0…9; 0…4는 rel2 최종 망과 같은 번호)다. λ = 0은 rel2 최종 망 5개다. 평가 행은 자기 반(K2)과 자기 fold(K4)를 본 적 없는 앙상블로만 평가하고, 행마다 K2 학습 집합 ⊂ K4 학습 집합이므로 같은 190행에서 짝 비교한다. (3) **판정(barrier).** Δ₄₂ = MAE(K4) − MAE(K2), 망 10개 앙상블. 구간은 core와 망 번호를 함께 복원 추출하는 2단 bootstrap(B = 10,000, seed 20261220; K2와 K4는 같은 망 번호 뽑기를 함께 씀)의 5·95 백분위 [L90, U90]. 기준값은 D1XS 교차 평가에서 미리 계산했다: b_ref = −0.03123(λ 50, 100, 최대의 MAE를 ln 라벨 수에 맞춘 기울기), s_last = −0.001162(행별 (AE_최대 − AE_100) / (최대 − 100)의 평균), h_flat = b_ref × 평균 ln(n4/n2) = −0.0127, h_lin = s_last × 평균(n4 − n2) = −0.0665, h_mid = −0.0396. A "계속 감소" ⟺ Δ₄₂ ≤ h_mid 그리고 U90 < 0. B "평평" ⟺ Δ₄₂ > h_mid 그리고 L90 > h_lin. 그 밖은 C "불명확". A는 라벨링 추가의 근거, B는 모델 확정의 근거이고, 다음 단계는 어느 쪽이든 사용자가 정한다. (4) **보고만.** 채널별·쌍극자별 Δ₄₂, K2·K4(망 0…4) 대 rel2 λ = 0, 망 하나씩의 MAE 퍼짐, 90 % conformal 반폭, rel2 기울기와 외삽. (5) **9-3 예외.** K4는 평가 행과 같은 반의 다른 행(그 행 자신은 아님)으로 학습하고, 그 결과가 라벨링·확정 결정에 쓰인다. D1XS 주 분석의 결과와 판정은 바꾸지 않는다. 사용자가 확정하면(Phase F) 최종 모델은 자격 행 229개 전부(eval 행 포함)로 학습하고, 그 오차는 K4 교차 평가값(평균 171.7개)으로 보고한다. 설정·손실·짝 추출·epoch는 바꾸지 않는다(조정 없음). 코드 `surrogate/kfold_x.py`, `surrogate/kfold_eval.py`(가짜 자료 시험 `surrogate/test_kfold.py` 통과). |

## 참고문헌 (DOI는 Crossref에서 확인)

- Field, C. A. & Welsh, A. H. Bootstrapping clustered data. *J. R. Stat. Soc. B* **69**, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x
- Schuirmann, D. J. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *J. Pharmacokinet. Biopharm.* **15**, 657–680 (1987). https://doi.org/10.1007/BF01068419
- Viering, T. & Loog, M. The shape of learning curves: a review. *IEEE Trans. Pattern Anal. Mach. Intell.* **45**, 7799–7819 (2023). https://doi.org/10.1109/TPAMI.2022.3220744

## 14. 스크립트 (글자 그대로 쓴다)

| 파일 | sha256 |
|---|---|
| `analysis/d1x/surrogate/kfold_x.py` | `192c7d358ca05cf60a78a31ac790702c6649a293e7c511aea72da1e758df829d` |
| `analysis/d1x/surrogate/kfold_eval.py` | `9bbec31a5c41e0cee1f518063f72523ede68a9b6aad74122aabf537d3e13a5f3` |
| `analysis/d1x/surrogate/test_kfold.py` | `a7d1a304b72dc7893966725fe1fff21a2955368e23e2a974c82082a6c3123236` |
| `analysis/d1x/surrogate/jobs/kfold.slurm` | `37d41a9a33d9ee608730689976b884bcb133ff4f10fd9e0266bd1180a79333f6` |

각 파일은 아래 코드 블록의 내용 그대로다(블록 안의 마지막 줄 뒤에 줄바꿈 하나). 옮긴 뒤 sha256을 위 표와 비교한다.

### `analysis/d1x/surrogate/kfold_x.py`

````python
#!/usr/bin/env python3
"""kfold_x.py — D1XK (docs/specs/D1XK.md, DECISIONS D-35): 2-fold and 4-fold cross-fitted ensembles on pairgnn-share rel2.

    python kfold_x.py folds                           # any env with pandas + pyarrow; reads no label value
    python kfold_x.py prep                            # pairgnn env, CPU: $SK/tokens_all, data folders, K-1 checks
    python kfold_x.py train --task i --ntasks n       # pairgnn env, GPU: share i of the test runs (K2_*, K4_*)
    python kfold_x.py train --final                   # pairgnn env, GPU: K1_all (Phase F, only on the user's word)
    python kfold_x.py predict                         # pairgnn env, GPU: per-network and ensemble predictions
    python kfold_x.py runs                            # results/kfold/K_runs.csv over every finished network

folds (D-35 (1)): within each dipole the rows of analysis/d1x/results/split_d1x.csv are put in pi_d order (order_rank);
  position k = 1, 2, ... Split 9-3 gave odd k to eval, even k to train (checked). The quarters continue the same
  alternation inside each half: k mod 4 = 1 -> E1, 3 -> E2, 2 -> T1, 0 -> T2.
  eligible = row of results/labels_d1x_3ch_f.parquet (job_id column only) with n_axis_anchors_p4 >= 1 (Q_rows.csv);
  evaluated = the same with n_axis_anchors_p4 == 2.
  Ensembles: K2_E (evaluates half E, Add = eligible rows of half T; = D1XS primary lam max), K2_T (evaluates T, Add =
  eligible of E; = swap lam max), K4_<f> (evaluates fold f, Add = eligible rows outside f), K1_all (Add = all eligible;
  Phase F only). Outputs results/kfold/folds.csv, k_sets.csv, K0_report.json (counts, n2/n4, the D-35 reference values).
prep: data folder $SK/data/<ens>/ = rel2 pipeline/model/data (bytes) + Add rows, the same construction as D1XS
  train_x.build_folder (spec D1XS 10). Tokens $SK/tokens_all/<rxn_id>.npz: symlinks to $PGTOK (D1; sha256 checked
  against rel2 upstream_data/dataset/token_manifest.csv) and to the D1X token files (sha256 checked against
  results/T_manifest_all.csv). K-1 (STOP on a, b, c): (a) to_channels of the Add rows vs labels_d1x_3ch.parquet
  <= 1e-9; (b) Dataset opens; (c) pairs = 277,182 + P-4 axis anchors of the Add rows; (d) the Add-row bytes appended to
  reactions/families/tokens.csv of K2_E / K2_T equal those of $SS/data/primary_lammax_o1 / swap_lammax_o1 (skipped
  when that folder is gone); (e) report only: whether the rel2 base files equal the base part of those D1XS folders.
train: pairgnn.training.train_final(Dataset, setting of rel2 final.json, out_dir, seeds=[s]) once per network,
  s = K.SEED + m (20261019 + m); m = 0..9 for K2_* and K4_*, m = 0..4 (= K.FINAL_SEEDS) for K1_all.
  out_dir $SK/models/<ens>/seed<m>/ (final_seed0.pt / .json; skipped when both exist).
predict: rel2 pipeline/model/scripts/predict.py, unchanged, with --tokens $SK/tokens_all --pairs $SK/pairs_d1x.csv:
  one network at a time -> $SK/pred/<ens>/seed<m>.csv, and all networks of the ensemble -> $SK/pred/<ens>/ens.csv;
  lam 0 = rel2 pipeline/results/model_final/final_seed<m>.pt (m = 0..4) -> $SK/pred/lam0/. A file that exists is kept.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
KRES = RES / "kfold"
D1XRES = HERE.parent / "results"
SK = Path(os.environ.get("D1XK_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold"))
SS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate")
XG = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2")
PGS = SK / "pairgnn-share"
REL2 = "116f38a9194ae17b50a8884f30d311742bd3f1b8"
PGTOK = Path(os.environ.get("PAIRGNN_TOKENS", "/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens"))
BASE = PGS / "pipeline" / "model" / "data"
FINAL_DIR = PGS / "pipeline" / "results" / "model_final"
PREDICT = PGS / "pipeline" / "model" / "scripts" / "predict.py"
TOK_ALL = SK / "tokens_all"
PAIRS = SK / "pairs_d1x.csv"
BASE_PAIRS = 277182
TOL_3CH = 1e-9
N_SEEDS_TEST, N_SEEDS_FINAL = 10, 5
FOLD_OF_POS = {1: "E1", 3: "E2", 2: "T1", 0: "T2"}               # position k mod 4 -> fold
FOLDS = ("E1", "E2", "T1", "T2")
TEST_ENS = ("K2_E", "K2_T", "K4_E1", "K4_E2", "K4_T1", "K4_T2")
# D-35 (2): reference slopes from the committed D1XS crossfit results (results/crossfit/per_reaction_AE.csv,
# 190 rows with two anchors): B_REF = slope of the least-squares line of the barrier MAE at lam 50, 100, max against
# ln(number of Add rows) (x = 50, 100, mean n_max 114.484); S_LAST = mean over rows of (AE_max - AE_100) / (n_max - 100).
B_REF = -0.03123
S_LAST = -0.001162
EXPECT = dict(n_rows=269, eligible={"E1": 57, "E2": 59, "T1": 56, "T2": 57},
              evaluated={"E1": 50, "E2": 46, "T1": 44, "T2": 50})


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def write_json(path: Path, obj):
    write_atomic(path, json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------------ folds (no label value is read)
def fold_table() -> pd.DataFrame:
    S = pd.read_csv(D1XRES / "split_d1x.csv", comment="#", dtype={"job_id": str})
    S = S.sort_values(["dipole", "order_rank"], kind="mergesort").reset_index(drop=True)
    S["pos"] = S.groupby("dipole").cumcount() + 1
    bad = S[(S.pos % 2 == 1) != (S.split == "eval")]
    if len(bad):
        raise SystemExit(f"STOP: split_d1x.csv is not the odd/even alternation of 9-3: {bad.job_id.tolist()[:10]}")
    S["half"] = np.where(S.split == "eval", "E", "T")
    S["fold"] = (S.pos % 4).map(FOLD_OF_POS)
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    inF = set(pd.read_parquet(RES / "labels_d1x_3ch_f.parquet", columns=["job_id"]).job_id)
    if not inF <= set(S.job_id):
        raise SystemExit("STOP: labels_d1x_3ch_f has rows outside split_d1x.csv")
    na = S.job_id.map(Q["n_axis_anchors_p4"]).fillna(0).astype(int)
    S["in_f"] = S.job_id.isin(inF)
    S["n_axis_anchors_p4"] = na
    S["eligible"] = S.in_f & (na >= 1)
    S["evaluated"] = S.in_f & (na == 2)
    return S[["job_id", "dipole", "order_rank", "pos", "split", "half", "fold", "in_f", "n_axis_anchors_p4",
              "eligible", "evaluated"]]


def k_sets(S: pd.DataFrame) -> dict:
    el = S[S.eligible]
    sets = {"K2_E": sorted(el[el.half == "T"].job_id), "K2_T": sorted(el[el.half == "E"].job_id)}
    for f in FOLDS:
        sets[f"K4_{f}"] = sorted(el[el.fold != f].job_id)
    sets["K1_all"] = sorted(el.job_id)
    return sets


def cmd_folds() -> int:
    S = fold_table()
    sets = k_sets(S)
    stop = []
    A = pd.read_csv(RES / "add_sets.csv", dtype={"lam": str, "job_id": str})
    for ens, d in (("K2_E", "primary"), ("K2_T", "swap")):
        ref = set(A[(A.direction == d) & (A.lam == "max") & (A.o == 1)].job_id)
        if set(sets[ens]) != ref:
            stop.append(f"K-0: {ens} Add != D1XS {d} lam max ({len(sets[ens])} vs {len(ref)})")
    ne = S.groupby("fold").eligible.sum().astype(int).to_dict()
    nv = S.groupby("fold").evaluated.sum().astype(int).to_dict()
    if len(S) != EXPECT["n_rows"] or ne != EXPECT["eligible"] or nv != EXPECT["evaluated"]:
        stop.append(f"K-0: counts rows {len(S)} eligible {ne} evaluated {nv} != {EXPECT}")
    ev = S[S.evaluated].copy()
    for r in ev.itertuples():                                       # nesting: K2 set of r inside its K4 set, r in neither
        s2, s4 = set(sets[f"K2_{r.half}"]), set(sets[f"K4_{r.fold}"])
        if not s2 < s4 or r.job_id in s4:
            stop.append(f"K-0: nesting fails for {r.job_id}")
            break
    ev["n2"] = ev.half.map(lambda h: len(sets[f"K2_{h}"]))
    ev["n4"] = ev.fold.map(lambda f: len(sets[f"K4_{f}"]))
    cf = pd.read_csv(RES / "crossfit" / "per_reaction_AE.csv", dtype={"lam": str, "job_id": str})
    cf = cf[(cf.n_anchors == 2) & cf.barrier.notna()]               # the committed D1XS result (old model)
    W = cf.pivot_table(index=["job_id", "half"], columns="lam", values="barrier").reset_index()
    W["nmax"] = W.half.map({"primary": len(sets["K2_E"]), "swap": len(sets["K2_T"])})
    x = np.log([50.0, 100.0, float(W.nmax.mean())])
    b_chk = float(np.polyfit(x, [W["50"].mean(), W["100"].mean(), W["max"].mean()], 1)[0])
    s_chk = float(((W["max"] - W["100"]) / (W.nmax - 100)).mean())
    if len(W) != 190 or abs(b_chk - B_REF) > 5e-6 or abs(s_chk - S_LAST) > 5e-7:
        stop.append(f"K-0: reference slopes {b_chk}, {s_chk} (rows {len(W)}) != {B_REF}, {S_LAST}")
    h_flat = B_REF * float(np.log(ev.n4 / ev.n2).mean())
    h_lin = S_LAST * float((ev.n4 - ev.n2).mean())
    rows = [dict(ens=e, job_id=j) for e, js in sets.items() for j in js]
    KRES.mkdir(parents=True, exist_ok=True)
    write_atomic(KRES / "folds.csv", S.to_csv(index=False))
    write_atomic(KRES / "k_sets.csv", pd.DataFrame(rows).to_csv(index=False))
    rep = dict(spec="docs/specs/D1XK.md (D-35)", written=time.strftime("%F %T"), n_rows=int(len(S)),
               eligible=ne, evaluated=nv, n_eligible=int(S.eligible.sum()), n_evaluated=int(len(ev)),
               n_add={e: len(js) for e, js in sets.items()},
               n2_mean=float(ev.n2.mean()), n4_mean=float(ev.n4.mean()),
               reference=dict(B_REF=B_REF, S_LAST=S_LAST, B_REF_recomputed=b_chk, S_LAST_recomputed=s_chk, h_flat=h_flat, h_lin=h_lin, midpoint=(h_flat + h_lin) / 2),
               evaluated_by_fold_dipole=ev.groupby(["fold", "dipole"]).size().unstack(fill_value=0).to_dict(),
               stop=stop, sha256={n: sha(KRES / n) for n in ("folds.csv", "k_sets.csv")})
    write_json(KRES / "K0_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("n_eligible", "n_evaluated", "eligible", "evaluated", "n_add", "n2_mean",
                                          "n4_mean", "reference", "stop")}, indent=1))
    return 3 if stop else 0


# ------------------------------------------------------------------ rel2 import guard
def rel2_imports():
    if not (PGS / ".git").exists():
        raise SystemExit(f"STOP: no rel2 clone at {PGS}")
    head = subprocess.run(["git", "-C", str(PGS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(PGS), "status", "--porcelain"], capture_output=True, text=True).stdout
    if head != REL2 or dirty.strip():
        raise SystemExit(f"STOP: {PGS} HEAD {head} (want {REL2}) or tracked changes:\n{dirty}")
    for p in (PGS / "pipeline" / "tables", PGS / "pipeline" / "model"):
        sys.path.insert(0, str(p))
    import pairgnn
    if not str(Path(pairgnn.__file__).resolve()).startswith(str(PGS.resolve()) + os.sep):
        raise SystemExit(f"STOP: pairgnn imported from {pairgnn.__file__}, not from {PGS}")
    return pairgnn


def ensembles(final: bool = False) -> dict:
    T = pd.read_csv(KRES / "k_sets.csv", dtype={"job_id": str})
    names = ("K1_all",) if final else TEST_ENS
    return {e: sorted(T[T.ens == e].job_id) for e in names}


# ------------------------------------------------------------------ prep
def link_tokens(tm_x: pd.DataFrame) -> dict:
    TOK_ALL.mkdir(parents=True, exist_ok=True)
    d1 = pd.read_csv(PGS / "upstream_data" / "dataset" / "token_manifest.csv")
    bad = [int(r.rxn_id) for r in d1.itertuples() if sha(PGTOK / f"{int(r.rxn_id)}.npz") != r.sha256]
    if bad:
        raise SystemExit(f"STOP: {len(bad)} D1 token files differ from rel2 token_manifest.csv: {bad[:10]}")
    srcs = {int(r): PGTOK / f"{int(r)}.npz" for r in d1.rxn_id}
    bad = []
    for r in tm_x.itertuples():
        p = next((q for q in (XG / "fu2" / "tokens" / f"{int(r.rxn_id)}.npz",
                              XG / "add1" / "fu2" / "tokens" / f"{int(r.rxn_id)}.npz") if q.is_file()), None)
        if p is None:
            raise SystemExit(f"STOP: no token file for D1X {r.rxn_id}")
        if sha(p) != r.sha256:
            bad.append(int(r.rxn_id))
        srcs[int(r.rxn_id)] = p
    if bad:
        raise SystemExit(f"STOP: {len(bad)} D1X token files differ from results/T_manifest_all.csv: {bad[:10]}")
    for r, p in srcs.items():
        dst = TOK_ALL / f"{r}.npz"
        if dst.is_symlink():
            if os.readlink(dst) != str(p):
                raise SystemExit(f"STOP: {dst} -> {os.readlink(dst)} != {p}")
            continue
        os.symlink(str(p), str(dst))
    return dict(n_d1=len(d1), n_d1x=len(tm_x), sha256_checked=True, folder=str(TOK_ALL))


def build_folder(ens: str, jobs: list, lab: dict, Q: pd.DataFrame, Ap: pd.DataFrame, tm_x: pd.DataFrame, MT) -> dict:
    d = SK / "data" / ens
    d.mkdir(parents=True, exist_ok=True)
    cores = pd.read_csv(BASE / "cores.csv").set_index("core")
    rx = (BASE / "reactions.csv").read_bytes()
    for f in ("reactions.csv", "families.csv", "tokens.csv"):
        if not (BASE / f).read_bytes().endswith(b"\n"):
            raise SystemExit(f"STOP: {BASE / f} does not end with a newline (rows would be glued on append)")
    cols = rx.decode().splitlines()[0].split(",")
    if cols[:4] != ["rxn_id", "job_id", "core", "fold"] or cols[4:] != list(MT.LABEL_SOURCE):
        raise SystemExit(f"STOP: reactions.csv columns {cols}")
    add_rows, fam_rows, tok_rows, n_anchor = [], [], [], 0
    for j in jobs:
        rec, q = lab[j], Q.loc[j]
        rid, core = int(q.meta_rxn_id), str(q.core)
        if core not in cores.index:
            raise SystemExit(f"STOP: core {core} of {j} not in cores.csv")
        add_rows.append([rid, j, core, int(cores.at[core, "fold"])] + [float(rec[MT.LABEL_SOURCE[k]]) for k in MT.LABEL_SOURCE])
        for an in ("XH", "HY"):
            v = Ap.at[j, f"rxn_{an}"]
            if pd.isna(v) or str(v) == "":
                continue
            fam = f"x:{rid}:{an}"
            fam_rows += [[fam, rid], [fam, int(v)]]
            n_anchor += 1
        t = tm_x.loc[rid]
        tok_rows.append([rid, int(t.n_atoms), str(t.sha256)])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for r in add_rows:
        w.writerow([r[0], r[1], r[2], r[3]] + [repr(x) for x in r[4:]])
    write_atomic(d / "reactions.csv", rx + buf.getvalue().encode())
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(fam_rows)
    write_atomic(d / "families.csv", (BASE / "families.csv").read_bytes() + buf.getvalue().encode())
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(tok_rows)
    write_atomic(d / "tokens.csv", (BASE / "tokens.csv").read_bytes() + buf.getvalue().encode())
    for f in ("cores.csv", "global_features.csv"):
        shutil.copyfile(BASE / f, d / f)
    return dict(folder=str(d), n_add=len(add_rows), n_anchor_pairs=n_anchor,
                sha256={f: sha(d / f) for f in ("reactions.csv", "families.csv", "tokens.csv", "cores.csv",
                                                "global_features.csv")})


def k1_checks(ens: str, info: dict, three: pd.DataFrame) -> dict:
    from pairgnn import constants as K
    from pairgnn.channels import to_channels
    from pairgnn.data import Dataset
    d = Path(info["folder"])
    t = pd.read_csv(d / "reactions.csv").set_index("rxn_id")
    add = t.loc[three.index.intersection(t.index)]
    e = to_channels(add[list(K.LABELS)].to_numpy())
    ref = three.loc[add.index]
    diff_a = float(max(np.abs(e - ref[["strain", "inter", "solv"]].to_numpy()).max(),
                       np.abs(add["barrier"].to_numpy() - ref["barrier"].to_numpy()).max())) if len(add) else 0.0
    ds = Dataset(d, TOK_ALL)
    n_pairs = int(len(ds.pairs(ds.rxn_ids).ids))
    want = BASE_PAIRS + info["n_anchor_pairs"]
    out = dict(ens=ens, a_max_diff=diff_a, a_ok=diff_a <= TOL_3CH and len(add) == info["n_add"], b_ok=True,
               n_reactions=int(len(ds.rxn_ids)), n_pairs=n_pairs, n_pairs_want=want, c_ok=n_pairs == want)
    old = {"K2_E": SS / "data" / "primary_lammax_o1", "K2_T": SS / "data" / "swap_lammax_o1"}.get(ens)
    if old is not None:
        if old.is_dir():
            same_add, same_base = {}, {}
            for f in ("reactions.csv", "families.csv", "tokens.csv"):
                nb, ob = (BASE / f).read_bytes(), (old / f).read_bytes()
                new, prev = (d / f).read_bytes(), ob
                n_old_base = len(prev) - (len(new) - len(nb))      # same appended length if the Add rows are the same
                same_add[f] = n_old_base >= 0 and new[len(nb):] == prev[n_old_base:]
                same_base[f] = same_add[f] and nb == prev[:n_old_base]
            out.update(d_ok=all(same_add.values()), d_detail=same_add, e_base_equal_d1xs=same_base)
        else:
            out.update(d_ok=None, d_detail=f"skipped: {old} not found")
    return out


def cmd_prep() -> int:
    rel2_imports()
    import make_tables as MT
    lab = {r["job_id"]: r for r in json.load(open(D1XRES / "labels_d1x.json"))}
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    tm_x = pd.read_csv(RES / "T_manifest_all.csv")
    tm_x = tm_x[tm_x.rxn_id >= 3000000].set_index("rxn_id", drop=False)
    three = pd.read_parquet(D1XRES / "labels_d1x_3ch.parquet").set_index("meta_rxn_id")
    tok = link_tokens(tm_x)
    final = json.loads((FINAL_DIR / "final.json").read_text())
    rep = dict(spec="docs/specs/D1XK.md (K-1)", written=time.strftime("%F %T"), rel2=REL2, tokens=tok,
               setting=final["setting"], lam0_sha256={p.name: sha(p) for p in sorted(FINAL_DIR.glob("final_seed*.pt"))},
               ensembles={}, stop=[])
    for ens, jobs in {**ensembles(), **ensembles(final=True)}.items():
        info = build_folder(ens, jobs, lab, Q, Ap, tm_x, MT)
        chk = k1_checks(ens, info, three)
        rep["ensembles"][ens] = dict(info, K1=chk)
        for k in ("a_ok", "b_ok", "c_ok", "d_ok"):
            if chk.get(k) is False:
                rep["stop"].append(f"{ens}: K-1 {k[0]} failed")
        print(json.dumps(rep["ensembles"][ens], default=str), flush=True)
    write_json(KRES / "K_prep.json", rep)
    return 3 if rep["stop"] else 0


# ------------------------------------------------------------------ train
def run_list(final: bool = False) -> list:
    n = N_SEEDS_FINAL if final else N_SEEDS_TEST
    seed0 = 20261019                                                # = pairgnn constants SEED (checked in cmd_train)
    return [dict(ens=e, m=m, seed=seed0 + m, out=SK / "models" / e / f"seed{m}")
            for e in ensembles(final) for m in range(n)]


def cmd_train(task: int, ntasks: int, final: bool) -> int:
    rel2_imports()
    import torch
    from pairgnn import constants as K
    from pairgnn.data import Dataset
    from pairgnn.training import train_final
    if K.SEED != 20261019 or list(K.FINAL_SEEDS) != [20261019 + m for m in range(5)]:
        raise SystemExit(f"STOP: rel2 seeds {K.SEED} {K.FINAL_SEEDS}")
    prep = json.loads((KRES / "K_prep.json").read_text())
    if prep["stop"]:
        raise SystemExit(f"STOP: K-1 failed: {prep['stop']}")
    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU visible to this task")
    setting = json.loads((FINAL_DIR / "final.json").read_text())["setting"]
    runs = run_list(final)
    mine = [r for k, r in enumerate(runs) if k % ntasks == task]
    print(f"[kfold_x] task {task}/{ntasks}: {len(mine)} runs on {torch.cuda.get_device_name(0)}", flush=True)
    cache = {}
    for r in mine:
        if (r["out"] / "final_seed0.pt").is_file() and (r["out"] / "final_seed0.json").is_file():
            print(f"[kfold_x] skip {r['ens']} m {r['m']}", flush=True)
            continue
        if r["ens"] not in cache:
            cache.clear()
            cache[r["ens"]] = Dataset(SK / "data" / r["ens"], TOK_ALL)
        t0 = time.time()
        rep = train_final(cache[r["ens"]], setting, r["out"], seeds=[r["seed"]])
        print(f"[kfold_x] done {r['ens']} m {r['m']} seed {r['seed']} n_reactions {rep['n_reactions']} "
              f"n_pairs {rep['n_pairs']} {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------ predict
def predict(models: str, out: Path) -> None:
    if out.is_file():
        print(f"exists {out}", flush=True)
        return
    cmd = [sys.executable, str(PREDICT), "--models", models, "--tokens", str(TOK_ALL), "--pairs", str(PAIRS),
           "--out", str(out)]
    print("===", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"predict.py exit {r.returncode} for {models}")


def cmd_predict() -> int:
    rel2_imports()
    if not PAIRS.is_file():
        raise SystemExit(f"STOP: {PAIRS} missing (D1XK E-1)")
    for m in range(N_SEEDS_FINAL):
        predict(str(FINAL_DIR / f"final_seed{m}.pt"), SK / "pred" / "lam0" / f"seed{m}.csv")
    predict(str(FINAL_DIR / "final_seed*.pt"), SK / "pred" / "lam0" / "ens.csv")
    for ens in TEST_ENS:
        n = len(list((SK / "models" / ens).glob("seed*/final_seed0.pt")))
        if n != N_SEEDS_TEST:
            raise SystemExit(f"STOP: {ens} has {n} of {N_SEEDS_TEST} networks")
        for m in range(N_SEEDS_TEST):
            predict(str(SK / "models" / ens / f"seed{m}" / "final_seed0.pt"), SK / "pred" / ens / f"seed{m}.csv")
        predict(str(SK / "models" / ens / "seed*" / "final_seed0.pt"), SK / "pred" / ens / "ens.csv")
    rows = [dict(ens=p.parent.name, file=p.name, sha256=sha(p)) for p in sorted((SK / "pred").glob("*/*.csv"))]
    write_atomic(KRES / "K_pred.csv", pd.DataFrame(rows).to_csv(index=False))
    print(f"{len(rows)} prediction files")
    return 0


# ------------------------------------------------------------------ runs
def cmd_runs() -> int:
    prep = json.loads((KRES / "K_prep.json").read_text())
    rows = []
    for final in (False, True):
        if not (KRES / "k_sets.csv").is_file():
            break
        for r in run_list(final):
            fj, pt = r["out"] / "final.json", r["out"] / "final_seed0.pt"
            if not (fj.is_file() and pt.is_file()):
                continue
            f = json.loads(fj.read_text())
            s = f["seeds"][0]
            if int(s["seed"]) != r["seed"]:
                raise SystemExit(f"STOP: {fj} seed {s['seed']} != {r['seed']}")
            dsha = prep["ensembles"][r["ens"]]["sha256"]
            rows.append(dict(ens=r["ens"], m=r["m"], seed=r["seed"], n_reactions=f["n_reactions"], n_pairs=f["n_pairs"],
                             seconds=round(float(s["seconds"]), 1), antisymmetry_ok=bool(s["antisymmetry"]["ok"]),
                             gpu=f.get("environment", {}).get("gpu"), pt_sha256=sha(pt),
                             reactions_sha256=dsha["reactions.csv"], families_sha256=dsha["families.csv"],
                             tokens_sha256=dsha["tokens.csv"]))
    L = pd.DataFrame(rows)
    write_atomic(KRES / "K_runs.csv", L.to_csv(index=False))
    print(L.groupby("ens").size().to_string() if len(L) else "no runs")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "prep", "train", "predict", "runs"])
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="train K1_all (Phase F)")
    a = ap.parse_args()
    if a.cmd == "folds":
        sys.exit(cmd_folds())
    if a.cmd == "prep":
        sys.exit(cmd_prep())
    if a.cmd == "train":
        sys.exit(cmd_train(int(os.environ.get("SLURM_ARRAY_TASK_ID", a.task)), a.ntasks, a.final))
    if a.cmd == "predict":
        sys.exit(cmd_predict())
    sys.exit(cmd_runs())
````

### `analysis/d1x/surrogate/kfold_eval.py`

````python
#!/usr/bin/env python3
"""kfold_eval.py — D1XK Phase E (docs/specs/D1XK.md, DECISIONS D-35): K4 vs K2 on pairgnn-share rel2.

  python kfold_eval.py --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv \
      --axis $PGS/pipeline/model/data/reactions.csv --folds results/kfold/folds.csv --ref results/kfold/K0_report.json \
      --pred $SK/pred --out results/kfold [--d1xs results/crossfit/summary.json]

Rows: the evaluated rows of folds.csv (two P-4 axis anchors; 190). Arms, each row scored by networks that never saw it:
  lam0 = rel2 final networks (seeds m = 0..4), K2 = K2_<half of the row> (m = 0..9), K4 = K4_<fold of the row> (m = 0..9).
  K2_5 / K4_5 = the same arms with m = 0..4 only (same seed numbers as lam0).
Estimate of one network m (evaluate_d1x.py, fixed anchors): e_rm = mean_j (e_j + y^_rj,m) over the two axis anchors j,
  barrier = sum of the three channels. Arm estimate = mean over its networks; AE = |estimate - DFT label|.
Checks (STOP on failure, exit 3): KV-1 the mean of the per-network prediction files equals ens.csv (<= 1e-9);
  KV-2 evaluate_d1x.surrogate_errors on ens.csv gives the same AE (<= 1e-9); KV-3 n2/n4 and the reference values of
  K0_report.json are reproduced from folds.csv.
Intervals: two-level bootstrap, B draws (seed --seed): cores resampled with replacement (rows of a core move
  together) and, in the same draw, the networks resampled with replacement, one draw of network indices shared by
  arms that use the same seed numbers (K2 and K4; lam0, K2_5 and K4_5). Statistic = difference of MAEs over the drawn
  rows. 90 % interval = 5th and 95th percentiles; 95 % = 2.5th and 97.5th.
Verdict (D-35 (3), barrier, D = MAE(K4) - MAE(K2), [L90, U90]; h_flat, h_lin, midpoint from K0_report.json):
  A "still falling"  <=>  D <= midpoint and U90 < 0
  B "flat"           <=>  D >  midpoint and L90 > h_lin
  C "unclear"        otherwise
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_d1x as EV  # noqa: E402

CH = EV.CHANNELS
TG = EV.TARGETS
TOL = 1e-9
ARMS = {"lam0": 5, "K2": 10, "K4": 10}


def ens_of(arm: str, half: str, fold: str) -> str:
    return "lam0" if arm == "lam0" else (f"K2_{half}" if arm == "K2" else f"K4_{fold}")


def read_pred(path: Path) -> dict:
    p = pd.read_csv(path)
    return {(int(i), int(j)): np.array(v, float) for i, j, *v in p[["i_rxn", "j_rxn", *CH]].itertuples(index=False)}


def estimates(rows: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: dict) -> np.ndarray:
    """[rows, 4]: strain, inter, solv, barrier estimate of one prediction file (both axis anchors required)."""
    out = np.empty((len(rows), 4))
    for k, r in enumerate(rows.itertuples()):
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            key = (int(r.meta_rxn_id), int(j)) if pd.notna(j) else None
            if key is None or key not in pred:
                raise SystemExit(f"STOP: no prediction for {r.job_id} anchor {v}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + pred[key])
        e = np.mean(est, axis=0)
        out[k, :3], out[k, 3] = e, e.sum()
    return out


def mae_draws(P: np.ndarray, y: np.ndarray, V: np.ndarray, Wr: np.ndarray) -> np.ndarray:
    """P [networks, rows] estimates, V [B, networks] network weights (sum 1), Wr [B, rows] row weights -> MAE [B]."""
    ae = np.abs(V @ P - y)
    return (Wr * ae).sum(1) / Wr.sum(1)


def interval(d: np.ndarray) -> dict:
    q = np.quantile(d, [0.025, 0.05, 0.95, 0.975])
    return dict(lo95=float(q[0]), lo90=float(q[1]), hi90=float(q[2]), hi95=float(q[3]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("labels", "anchors", "axis", "folds", "ref", "pred", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--d1xs", type=Path, default=None, help="D1XS results/crossfit/summary.json (reported beside)")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--conf-alpha", type=float, default=0.10)
    a = ap.parse_args()
    lab = EV.read_table(a.labels).set_index("job_id")
    anc, axis = EV.read_anchors(a.anchors), EV.axis_channels(a.axis)
    F = pd.read_csv(a.folds, dtype={"job_id": str})
    ev = F[F.evaluated].merge(lab[["meta_rxn_id", "core", *TG]], left_on="job_id", right_index=True, how="left")
    if ev.meta_rxn_id.isna().any():
        raise SystemExit("STOP: evaluated rows missing from the labels file")
    ev = ev.sort_values(["fold", "job_id"]).reset_index(drop=True)
    stop = []
    # KV-3: n2 / n4 and the reference values
    ref = json.loads(a.ref.read_text())
    T = pd.read_csv(a.folds.parent / "k_sets.csv", dtype={"job_id": str})
    nadd = T.groupby("ens").size().to_dict()
    ev["n2"] = ev.half.map(lambda h: nadd[f"K2_{h}"])
    ev["n4"] = ev.fold.map(lambda f: nadd[f"K4_{f}"])
    R = ref["reference"]
    h_flat = R["B_REF"] * float(np.log(ev.n4 / ev.n2).mean())
    h_lin = R["S_LAST"] * float((ev.n4 - ev.n2).mean())
    if max(abs(h_flat - R["h_flat"]), abs(h_lin - R["h_lin"]), abs((h_flat + h_lin) / 2 - R["midpoint"])) > 1e-12:
        stop.append("KV-3: reference values differ from K0_report.json")
    mid = R["midpoint"]
    # per-network estimates; KV-1, KV-2
    y = ev[list(TG)].to_numpy(float)                                  # [rows, 4]
    P = {arm: np.full((n, len(ev), 4), np.nan) for arm, n in ARMS.items()}
    kv = {}
    for arm, n in ARMS.items():
        for ens in sorted({ens_of(arm, h, f) for h, f in zip(ev.half, ev.fold)}):
            idx = np.array([k for k, (h, f) in enumerate(zip(ev.half, ev.fold)) if ens_of(arm, h, f) == ens])
            rows = ev.iloc[idx]
            files = [a.pred / ens / f"seed{m}.csv" for m in range(n)]
            per = [pd.read_csv(p) for p in files]
            ensf = pd.read_csv(a.pred / ens / "ens.csv")
            same_pairs = all(q[["pair_id", "i_rxn", "j_rxn"]].equals(ensf[["pair_id", "i_rxn", "j_rxn"]]) for q in per)
            d1 = float(np.abs(np.mean([q[list(TG)].to_numpy(float) for q in per], axis=0)
                              - ensf[list(TG)].to_numpy(float)).max())
            for m in range(n):
                P[arm][m, idx, :] = estimates(rows, anc, axis, read_pred(files[m]))
            ae_mine = np.abs(P[arm][:, idx, :].mean(0) - y[idx])
            sub = lab.loc[rows.job_id].reset_index()
            ae_ev = EV.surrogate_errors(sub, anc, axis, ensf, 2).loc[rows.job_id, list(TG)].to_numpy(float)
            d2 = float(np.abs(ae_mine - ae_ev).max())
            kv[ens] = dict(n_networks=n, rows=int(len(idx)), same_pairs=bool(same_pairs), kv1_max_diff=d1,
                           kv2_max_diff=d2)
            if not same_pairs or d1 > TOL:
                stop.append(f"KV-1 {ens}: pairs {same_pairs}, max diff {d1:.3g}")
            if d2 > TOL:
                stop.append(f"KV-2 {ens}: max AE diff {d2:.3g}")
    if np.isnan(P["K2"]).any() or np.isnan(P["K4"]).any() or np.isnan(P["lam0"]).any():
        stop.append("missing estimates")
    if stop:
        print("\n".join(stop))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.json").write_text(json.dumps(dict(stop=stop, checks=kv), indent=1))
        return 3
    P["K2_5"], P["K4_5"] = P["K2"][:5], P["K4"][:5]
    # bootstrap draws: cores, then the 10-network index draw (K2, K4), then the 5-network draw (lam0, K2_5, K4_5)
    rng = np.random.default_rng(a.seed)
    codes, cidx = np.unique(ev.core.to_numpy(str), return_inverse=True)
    nc = len(codes)
    Wc = rng.multinomial(nc, np.full(nc, 1 / nc), size=a.B).astype(float)
    Wr = Wc[:, cidx]
    V = {10: rng.multinomial(10, np.full(10, 0.1), size=a.B) / 10, 5: rng.multinomial(5, np.full(5, 0.2), size=a.B) / 5}
    nets = {"lam0": 5, "K2": 10, "K4": 10, "K2_5": 5, "K4_5": 5}
    point = {arm: {t: float(np.abs(P[arm][:, :, k].mean(0) - y[:, k]).mean()) for k, t in enumerate(TG)} for arm in nets}
    draws = {arm: {t: mae_draws(P[arm][:, :, k], y[:, k], V[nets[arm]], Wr) for k, t in enumerate(TG)} for arm in nets}

    def compare(x: str, z: str) -> dict:
        return {t: dict(dMAE=point[x][t] - point[z][t], **interval(draws[x][t] - draws[z][t])) for t in TG}

    out = dict(spec="docs/specs/D1XK.md (D-35)", settings=dict(B=a.B, seed=a.seed, conformal_alpha=a.conf_alpha),
               n_rows=int(len(ev)), n_cores=int(nc), rows_by_fold=ev.fold.value_counts().sort_index().to_dict(),
               n2_mean=float(ev.n2.mean()), n4_mean=float(ev.n4.mean()), checks=kv, MAE=point)
    out["K4_vs_K2"] = compare("K4", "K2")
    out["K2_5_vs_lam0"] = compare("K2_5", "lam0")
    out["K4_5_vs_lam0"] = compare("K4_5", "lam0")
    b = out["K4_vs_K2"]["barrier"]
    A = b["dMAE"] <= mid and b["hi90"] < 0
    Bv = b["dMAE"] > mid and b["lo90"] > h_lin
    out["verdict"] = dict(D=b["dMAE"], L90=b["lo90"], U90=b["hi90"], h_flat=h_flat, h_lin=h_lin, midpoint=mid,
                          verdict="A" if A else ("B" if Bv else "C"),
                          meaning={"A": "still falling", "B": "flat", "C": "unclear"}["A" if A else ("B" if Bv else "C")])
    # per dipole (descriptive): cores resampled inside the dipole
    per_dip = {}
    for dp in sorted(ev.dipole.unique()):
        m = (ev.dipole == dp).to_numpy()
        cd, ci = np.unique(ev.core.to_numpy(str)[m], return_inverse=True)
        Wd = rng.multinomial(len(cd), np.full(len(cd), 1 / len(cd)), size=a.B).astype(float)[:, ci]
        d = (mae_draws(P["K4"][:, m, 3], y[m, 3], V[10], Wd) - mae_draws(P["K2"][:, m, 3], y[m, 3], V[10], Wd))
        pt = float(np.abs(P["K4"][:, m, 3].mean(0) - y[m, 3]).mean() - np.abs(P["K2"][:, m, 3].mean(0) - y[m, 3]).mean())
        per_dip[dp] = dict(n=int(m.sum()), n_cores=int(len(cd)), dMAE=pt, **interval(d))
    out["K4_vs_K2_barrier_by_dipole"] = per_dip
    # seed spread: MAE of each single network (pooled over the folds of the arm)
    out["single_network_MAE_barrier"] = {arm: dict(values=[float(np.abs(P[arm][m, :, 3] - y[:, 3]).mean())
                                                           for m in range(ARMS[arm])]) for arm in ARMS}
    for arm, v in out["single_network_MAE_barrier"].items():
        v["sd"] = float(np.std(v["values"], ddof=1))
    out["conformal_halfwidth_barrier"] = {arm: EV.conformal(np.abs(P[arm][:, :, 3].mean(0) - y[:, 3]), a.conf_alpha)
                                          for arm in ARMS}
    # rel2 log-linear slope from K2 -> K4 (descriptive; extrapolation beyond 229 labels is not a measurement)
    c = float(np.log(ev.n4 / ev.n2).mean())
    dd = draws["K4"]["barrier"] - draws["K2"]["barrier"]
    slope = dict(b_rel2=b["dMAE"] / c, lo90=float(np.quantile(dd / c, 0.05)), hi90=float(np.quantile(dd / c, 0.95)))
    slope["gain_229_to"] = {str(n): -slope["b_rel2"] * math.log(n / 229) for n in (500, 1000)}
    out["loglinear_rel2"] = slope
    if a.d1xs is not None and a.d1xs.is_file():
        s = json.loads(a.d1xs.read_text())["crossfit"]
        out["d1xs_crossfit_old_model"] = dict(MAE_barrier=s["MAE"], max_vs_lam0=s["vs_lam0"]["max"]["barrier"])
    # per-reaction table
    tab = ev[["job_id", "dipole", "core", "half", "fold", "n2", "n4"]].copy()
    tab["y_barrier"] = y[:, 3]
    for arm in ARMS:
        e = P[arm].mean(0)
        tab[f"{arm}_est_barrier"] = e[:, 3]
        for k, t in enumerate(TG):
            tab[f"{arm}_ae_{t}"] = np.abs(e[:, k] - y[:, k])
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "per_reaction.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    v = out["verdict"]
    print(f"rows {out['n_rows']} cores {nc}; n2 {out['n2_mean']:.2f} n4 {out['n4_mean']:.2f}")
    print("barrier MAE " + ", ".join(f"{arm} {point[arm]['barrier']:.3f}" for arm in nets))
    print(f"K4 - K2 barrier {v['D']:+.4f} 90% [{v['L90']:+.4f}, {v['U90']:+.4f}]; h_flat {h_flat:+.4f} h_lin "
          f"{h_lin:+.4f} midpoint {mid:+.4f} -> verdict {v['verdict']} ({v['meaning']})")
    for k in ("K2_5_vs_lam0", "K4_5_vs_lam0"):
        t = out[k]["barrier"]
        print(f"{k} barrier {t['dMAE']:+.4f} 95% [{t['lo95']:+.4f}, {t['hi95']:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
````

### `analysis/d1x/surrogate/test_kfold.py`

````python
#!/usr/bin/env python3
"""test_kfold.py - checks kfold_eval.py on made-up data whose answer is known (D1XK A-3).

    python test_kfold.py WORKDIR        # reactot (pandas, pyarrow, scipy); prints ALL PASS at the end

Made-up rows: 2 dipoles x 4 cores, 4 folds. Every network predicts y^_ij = (label of i) - e_j + err, so the
fixed-anchor estimate is label + err. Case "falling": K4 errors = 0.9 x K2 errors (verdict A). Case "flat": K4 errors
= K2 errors + small network noise (verdict B). Case "broken": ens.csv of one ensemble changed by 1e-6 (KV-1 STOP).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kfold_x import B_REF, S_LAST  # noqa: E402

TERMS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")


def build(work: Path, case: str, rng: np.random.Generator) -> None:
    if work.exists():
        shutil.rmtree(work)
    (work / "kfold").mkdir(parents=True)
    n = 96
    dip = np.where(np.arange(n) < 48, "azide", "nitrone")
    core = np.array([f"{d}/{'ABCD'[k % 4]}" for k, d in enumerate(dip)])
    fold = np.array(["E1", "T1", "E2", "T2"])[np.arange(n) % 4]
    half = np.array([f[0] for f in fold])
    jobs = [f"TX{k:06d}" for k in range(n)]
    mids = 3000000 + np.arange(n)
    y = rng.normal([5.0, -20.0, 3.0], [3.0, 4.0, 1.5], size=(n, 3))
    lab = pd.DataFrame(dict(job_id=jobs, meta_rxn_id=mids, dipole=dip, core=core, strain=y[:, 0], inter=y[:, 1],
                            solv=y[:, 2], barrier=y.sum(1), split=np.where(half == "E", "eval", "train")))
    lab.to_parquet(work / "labels.parquet", index=False)
    xh, hy = 1000000 + 2 * np.arange(n), 1000001 + 2 * np.arange(n)
    pd.DataFrame(dict(job_id=jobs, rxn_XH=xh, rxn_HY=hy, rxn_HH=1999999)).to_csv(work / "anchors.csv", index=False)
    ax_ids = np.concatenate([xh, hy, [1999999]])
    ax = pd.DataFrame(rng.normal(0, 3, size=(len(ax_ids), 9)), columns=TERMS)
    ax.insert(0, "rxn_id", ax_ids)
    ax["barrier"] = ax[list(TERMS)].sum(axis=1)
    ax.to_csv(work / "axis.csv", index=False)
    e_ax = {int(r.rxn_id): np.array([r.d1 + r.d2, r.elst + r.pauli + r.oi + r.disp + r.ghost, r.cpcm + r.cds])
            for r in ax.itertuples()}
    F = pd.DataFrame(dict(job_id=jobs, dipole=dip, half=half, fold=fold, evaluated=True, eligible=True))
    F.to_csv(work / "kfold" / "folds.csv", index=False)
    sizes = {"K2_E": 60, "K2_T": 62, "K4_E1": 90, "K4_E2": 91, "K4_T1": 92, "K4_T2": 90, "K1_all": 120}
    pd.DataFrame([dict(ens=e, job_id=f"Z{e}{k}") for e, s in sizes.items() for k in range(s)]) \
        .to_csv(work / "kfold" / "k_sets.csv", index=False)
    n2 = np.array([sizes[f"K2_{h}"] for h in half])
    n4 = np.array([sizes[f"K4_{f}"] for f in fold])
    hf, hl = B_REF * float(np.log(n4 / n2).mean()), S_LAST * float((n4 - n2).mean())
    (work / "kfold" / "K0_report.json").write_text(json.dumps(dict(reference=dict(
        B_REF=B_REF, S_LAST=S_LAST, h_flat=hf, h_lin=hl, midpoint=(hf + hl) / 2))))
    base = rng.normal(0, 1.4, size=(n, 3))                         # row error of K2
    err = {"lam0": base * 1.3, "K2": base}
    err["K4"] = base * 0.9 if case == "falling" else base
    pairs = pd.DataFrame(dict(pair_id=np.arange(1, 2 * n + 1), i_rxn=np.repeat(mids, 2),
                              j_rxn=np.ravel(np.column_stack([xh, hy]))))
    for arm, nets in (("lam0", 5), ("K2", 10), ("K4", 10)):
        ens_names = {"lam0": ["lam0"], "K2": ["K2_E", "K2_T"], "K4": ["K4_E1", "K4_E2", "K4_T1", "K4_T2"]}[arm]
        for ens in ens_names:
            d = work / "pred" / ens
            d.mkdir(parents=True)
            per = []
            for m in range(nets):
                noise = rng.normal(0, 0.05, size=(n, 3))
                vals = np.empty((2 * n, 3))
                for k in range(n):
                    for q, j in enumerate((xh[k], hy[k])):
                        vals[2 * k + q] = y[k] - e_ax[int(j)] + err[arm][k] + noise[k]
                p = pairs.copy()
                p["strain"], p["inter"], p["solv"] = vals[:, 0], vals[:, 1], vals[:, 2]
                p["barrier"] = vals.sum(1)
                p.to_csv(d / f"seed{m}.csv", index=False)
                per.append(p)
            e = pairs.copy()
            for t in ("strain", "inter", "solv", "barrier"):
                e[t] = np.mean([q[t].to_numpy() for q in per], axis=0)
            if case == "broken" and ens == "K4_T2":
                e["inter"] += 1e-6
            e.to_csv(d / "ens.csv", index=False)


def run(work: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "kfold_eval.py"), "--labels", str(work / "labels.parquet"),
                           "--anchors", str(work / "anchors.csv"), "--axis", str(work / "axis.csv"),
                           "--folds", str(work / "kfold" / "folds.csv"), "--ref", str(work / "kfold" / "K0_report.json"),
                           "--pred", str(work / "pred"), "--out", str(work / "out"), "--B", "4000"],
                          capture_output=True, text=True)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_test_kfold"
    rng = np.random.default_rng(20261220)
    ok = []
    for case, want in (("falling", "A"), ("flat", "B")):
        w = root / case
        build(w, case, rng)
        r = run(w)
        print(r.stdout, r.stderr[-2000:], sep="")
        s = json.loads((w / "out" / "summary.json").read_text())
        v = s.get("verdict", {})
        t = pd.read_csv(w / "out" / "per_reaction.csv")
        direct = {arm: float(t[f"{arm}_ae_barrier"].mean()) for arm in ("lam0", "K2", "K4")}
        same = all(abs(direct[arm] - s["MAE"][arm]["barrier"]) < 1e-12 for arm in direct)
        inside = v["L90"] <= v["D"] <= v["U90"]
        kv = all(c["kv1_max_diff"] <= 1e-9 and c["kv2_max_diff"] <= 1e-9 for c in s["checks"].values())
        good = r.returncode == 0 and v.get("verdict") == want and same and inside and kv
        print(f"case {case}: exit {r.returncode}, verdict {v.get('verdict')} (want {want}), MAE table = direct "
              f"{same}, point inside 90% {inside}, KV-1/KV-2 {kv} -> {'PASS' if good else 'FAIL'}")
        ok.append(good)
    w = root / "broken"
    build(w, "broken", rng)
    r = run(w)
    good = r.returncode == 3 and "KV-1 K4_T2" in r.stdout
    print(f"case broken: exit {r.returncode} (want 3), KV-1 K4_T2 reported {'KV-1 K4_T2' in r.stdout} -> "
          f"{'PASS' if good else 'FAIL'}")
    ok.append(good)
    print("ALL PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
````

### `analysis/d1x/surrogate/jobs/kfold.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1xk
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/kfold.slurm — D1XK (docs/specs/D1XK.md): runs analysis/d1x/surrogate/kfold_x.py in the
# pairgnn env (same environment block as jobs/train_x.slurm and pairgnn-share pipeline/model/jobs/run.slurm).
#   prep    (CPU): sbatch -p cpu1,cpu2 -J d1xk_prep analysis/d1x/surrogate/jobs/kfold.slurm prep
#   train   (GPU): sbatch -p <gpu partition> --gres=gpu:1 --array=0-<n-1>%<free_run> -J d1xk_L \
#                  analysis/d1x/surrogate/jobs/kfold.slurm train --ntasks <n>        (task = SLURM_ARRAY_TASK_ID)
#   predict (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xk_pred analysis/d1x/surrogate/jobs/kfold.slurm predict
#   runs    (CPU): sbatch -p cpu1,cpu2 -J d1xk_runs analysis/d1x/surrogate/jobs/kfold.slurm runs
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
export D1XK_SCRATCH=${D1XK_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xk] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
echo "=== kfold_x.py $*"
"$PY" "$WT/analysis/d1x/surrogate/kfold_x.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
````
