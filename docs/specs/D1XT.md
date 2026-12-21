# D1XT — 전이학습(D1으로 사전학습 → D1X로 미세조정)으로 안쪽칸 모델 만들기 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XK의 마지막 commit `95660e1` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XT.md`로 commit한다.
**새 코드:** `analysis/d1x/surrogate/transfer_x.py`, `transfer_eval.py`, `test_transfer.py`, `jobs/transfer.slurm` · **결과:** `analysis/d1x/surrogate/results/transfer/` · **scratch:** `$ST=/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer`
**모델 코드:** pairgnn-share **rel2 `116f38a`**, D1XK가 clone한 `$PGS = $SK/pairgnn-share`를 그대로 쓴다. import만 하고 고치지 않는다.
**읽기만 하는 것 (수정·삭제 금지):** D1XK가 만든 것 전부(`$SK`의 데이터 폴더·망·예측·토큰, `results/kfold/`), D1XS가 만든 것 전부(`results/`의 기존 파일, `$SS`), `analysis/d1x/results/`의 등록 파일, `$PGS`, `$PGTOK`, `$XG`, D1 데이터와 실행 트리. D1XK·D1XS 스크립트(`kfold_x.py`, `evaluate_d1x.py` 등)는 고치지 않는다(새 스크립트가 import만 한다).
**순서:** 단계 0 점검 → 1 결정 기록·스크립트·시험 commit·push(**새 망을 하나라도 학습하기 전**) → 2 준비 → 3 학습(관문 → 칸 고르기 두 가지 → 선택 → 시험 망 F와 최종 망 TL) commit·push → 4 예측·판정 commit·push → **멈춤**

- 11절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 하고, 로그인 노드에서는 제출·조회·git만 한다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. MaxJobs 10, MaxSubmit 20이며 배열 원소 하나가 한 칸이다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- **사용자 연구 계획 (2026-12-21 15:52 KST).** (1) D1을 라벨링한다(H로 치환되어 계산이 훨씬 빨라 싼 라벨). (2) D1X(D1보다 비싼 라벨)를 소규모로 라벨링한다. (3) 이것으로 모델을 만든다. (4) 그 모델로 표의 안쪽을 채운다. (5) 채운 자료로 숨은 꺾임을 찾는다: 5-1 모델로 후보를 고르고, 5-2 DFT로 검증하고, 5-3 규칙을 주장한다. (6) 실험(다른 프로젝트). **이 지시서는 (3)을 전이학습으로 한다.**
- **사용자 요청:** "d1x를 통해서 transfer learning을 하겠다는 계획에 대한 실행 claude code 명령 md파일을 작성해줘". → **D1XT 결정(12절).** DFT는 더 돌리지 않는다.
- **이름.** 데이터셋은 D1(라벨 8,591개)과 D1X(안쪽칸 자격 행 229개, 평가 행 190개)다. 모델은 셋이다. **rel2(λ0)** = D1만으로 학습한 rel2 최종 망 5개, **K4** = D1과 D1X를 처음부터 함께 학습한 D1XK 망, **TL** = rel2 망에서 출발해 D1X로 미세조정한 망(이 지시서).
- **방법.** 미리 학습한 망을 적은 고품질 자료로 다시 맞추는 전이학습(Pan & Yang 2010; Smith 2019). 반응 장벽에서는 같은 계산 수준의 새 영역으로 옮기는 "수평" 전이학습(Espley 2023)과 Spiekermann 2022가 있다. 미세조정 때 D1 짝을 계속 섞어 이미 배운 것을 잊지 않게 한다(rehearsal, Robins 1995; 망각 문제, Kirkpatrick 2017). 학습률·epoch·섞는 비율은 평가 행을 쓰지 않는 안쪽 교차검증으로 고른다(중첩 교차검증; 고른 값의 오차를 그 선택에 쓴 자료로 재면 낙관적으로 치우친다, Varma & Simon 2006).
- **지금 값 (D1XK `95660e1`, 190행, barrier MAE kcal/mol).** λ0 1.951, K4(망 10개) 1.800, K4 망 0…4 (K4_5) 1.787. 같은 rel2의 D1 교차검증에서 X–H 짝 오차는 para 0.365, meta 0.341이다(안쪽칸 오차는 그 약 5배).
- **5단계를 위한 목표 (실행 전에 정함; 12절 (4)).** 네 값 모두 T_t = 0.4 × MAE(K4, 망 10개, t): **barrier 0.720, strain 0.930, inter 0.785, solv 0.442 kcal/mol**. 넷 모두 닿아야 "reached"다. 근거는 사용자에게 보고한 분석이다(`/mnt/project-files/paper-model-review/kink-accuracy/interior_scaled_screen.csv`, `channel_sensitivity_screen.csv`). D1 para 계열 89개(DFT 숨은 꺾임 16개)에 rel2 오차를 채널별 안쪽칸 배수만큼 키워 넣고 같은 꺾임 규칙으로 판정했다(오차의 σ 방향 모양은 rel2 그대로라는 가정). 네 값이 지금 K4 수준이면 16개 중 5개를 찾고 상위 5개 중 1개만 진짜였다(무작위 수준). 네 값이 모두 0.4배이면 11개를 찾고 상위 5개 중 4개가 진짜였다(D1에서 rel2가 보인 수준). 한 값씩 바꿔 보면 찾기 성능은 solv가 좌우했다: 목표 지점에서 solv만 K4 수준으로 되돌리면 5개(상위 5개 중 1개)로 떨어지고, barrier·strain·inter 하나만 되돌리면 11개 그대로였다. 지금 K4에서 barrier만 0.72로 낮추면 5개 그대로, solv만 0.44로 낮추면 11개였다. DFT 숨은 꺾임 16개 중 14개에서 solv가 꺾여 있다(7개는 solv만). strain·inter는 꺾임을 찾는 데보다 5-3에서 어느 채널이 꺾였는지 말하는 데 필요하다(목표 지점에서 strain 꺾임 29개 중 11개를 맞히고, strain만 K4 수준이면 4개). rel2의 barrier 예측은 세 채널 예측의 합이어서(차이 3e-15) 채널 오차가 상쇄되면 barrier MAE만 작을 수 있으므로 barrier 하나로는 판정하지 않는다. barrier 0.72는 우리 D1 X–H 짝 오차의 약 2배로, Espley 2023에서 전이학습 오차가 같은 분포 오차의 1.9–3.2배였던 범위의 좋은 쪽 끝이다.
- **이 지시서가 하지 않는 것.** (a) 안쪽칸 전체 채우기: 칸마다 xTB 구조·토큰이 있어야 하므로 따로 정한다. (b) D1XM의 W(가중 학습)·Afam(앵커 확장). (c) D1 망각 검사: 연구 계획에서 D1 반응은 DFT 라벨이 있어 모델이 예측할 일이 없다. 대신 D1 짝을 섞는 비율 ρ를 칸으로 고른다.
- **D1XM과의 관계.** D1XM(`docs/specs/D1XM.md`, 아직 실행 전)의 F 방법과 학습 방식·칸·안쪽 선택이 같다. D1XT는 F만 떼어 최종 TL 모델과 5단계 목표 판정을 더한다. D1XM의 F가 이미 돌았다면 겹치므로 STOP하고 묻는다(4절).
- **비용 (추정).** GPU 약 14 h(A10, rel2 한 epoch 약 13.7 s = D1XK `K_runs.csv`의 1,327 s / 97 epoch): 안쪽 선택 144회 약 7 h, 최종 칸 선택 96회 약 4.7 h, F 망 최대 20개 약 1.7 h, TL 망 5개 0.4 h 이하, 관문·예측 0.5 h 이하. DFT는 없다.

## 2. 이름

| 이름 | 값 |
|---|---|
| `$ST` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer` (새로 만든다; job 파일의 `D1XT_SCRATCH`) |
| `$SK`, `$PGS` | D1XK scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold`, rel2 사본 `$SK/pairgnn-share` (`116f38a`; 읽기만) |
| `results/` | `analysis/d1x/surrogate/results/` (`results/transfer/`가 이 지시서의 결과 폴더) |
| fold E1, E2, T1, T2 | D1XK의 4분의 1 분할(`results/kfold/folds.csv`, 그대로) |
| 자격 행, 평가 행 | D1XK와 같다(229행, 190행) |
| K4_f, K1_all | D1XK 데이터 폴더: K4_f = rel2 데이터 + fold f 밖의 자격 행, K1_all = rel2 데이터 + 자격 행 229개 전부 |
| λ0, K4, K4_5 | rel2 최종 망 m = 0…4, D1XK K4_f 망 m = 0…9, 그중 m = 0…4 |
| S_q1_q2 | 안쪽 선택용 데이터 폴더: rel2 데이터 + 4분의 1 q1, q2의 자격 행 (`$ST/data`) |
| 칸 c | 미세조정 설정 하나(3.2절). c0 = 미세조정 없음(rel2 그대로) |
| c_f, c* | 바깥 fold f의 칸(시험용), 최종 모델의 칸 |
| F_f, TL | 시험 망(K4_f 데이터, 칸 c_f), 최종 TL 망(K1_all 데이터, 칸 c*). 각각 m = 0…4 |
| ρ, η, n_ft | 안쪽칸 짝 비율, 학습률, 미세조정 epoch 수 |
| m | 망 번호. seed = 20261019 + m. 출발 망 = rel2 `final_seed<m>.pt` |

## 3. 방법 (12절 (1)–(5))

### 3.1 미세조정 한 번

- **출발.** rel2 `final_seed<m>.pt`의 가중치와 그 망의 표준화(Scaler)를 그대로 쓴다(새로 맞추지 않는다).
- **학습.** n_ft epoch, AdamW(lr η, weight decay는 rel2 값), 학습률은 cosine으로 n_ft epoch 동안 0까지(T_max = n_ft), batch·dropout·손실은 rel2 그대로. seed 20261019 + m.
- **짝 뽑기.** epoch마다 n_pick = 학습 반응 수만큼 짝을 뽑는다(rel2와 같은 수). 안쪽칸 짝 = 안쪽칸 반응을 가진 짝. round(ρ × n_pick)개를 안쪽칸 짝에서 뽑고(그 수가 안쪽칸 짝 수보다 많으면 복원 추출), 나머지를 D1 짝에서 비복원으로 뽑아 섞은 뒤 64개씩 묶는다. round는 가장 가까운 정수다.

### 3.2 칸 (GRID_F)

학습률은 작은 쪽, epoch는 적은 쪽, ρ는 작은 쪽이 먼저다(더 약한 조정이 작은 번호). D1XM 3.2절과 같다.

| c | η | n_ft | ρ | c | η | n_ft | ρ |
|---|---|---|---|---|---|---|---|
| 0 | 미세조정 없음(λ0 그대로) | – | – | | | | |
| 1 | 1e-4 | 5 | 0.01 | 7 | 3.33e-4 | 5 | 0.01 |
| 2 | 1e-4 | 5 | 0.05 | 8 | 3.33e-4 | 5 | 0.05 |
| 3 | 1e-4 | 5 | 0.2 | 9 | 3.33e-4 | 5 | 0.2 |
| 4 | 1e-4 | 20 | 0.01 | 10 | 3.33e-4 | 20 | 0.01 |
| 5 | 1e-4 | 20 | 0.05 | 11 | 3.33e-4 | 20 | 0.05 |
| 6 | 1e-4 | 20 | 0.2 | 12 | 3.33e-4 | 20 | 0.2 |

(3.33e-4 = 1e-3 / 3. rel2 학습률 1e-3의 1/10과 1/3이다. 참고로 rel2 그대로의 균일 추출에서 안쪽칸 짝의 비율은 약 0.0011이다: K4_E1 312 / 277,494.)

### 3.3 시험용 칸 c_f — 중첩 교차검증 (Fsel)

바깥 fold f마다, 나머지 세 4분의 1 g 각각에 대해, f와 g를 뺀 두 4분의 1을 S라 하자. S_q1_q2 폴더에서 rel2 망 m = 0, 1을 칸 c로 미세조정하고, 두 망 평균의 A2 추정(3.6절)으로 g의 평가 행을 예측한다. 세 g의 행을 합친 barrier MAE가 가장 작은 칸이 c_f다. 같으면 번호가 작은 칸이다. c0은 rel2 망 0, 1의 D1XK 예측(`$SK/pred/lam0/seed<m>.csv`)을 쓴다. **바깥 fold f의 행은 c_f를 고르는 데 쓰지 않는다.** 폴더 S 하나의 망은 나머지 두 4분의 1을 모두 예측하므로 바깥 fold 둘에 함께 쓰인다. 미세조정 횟수 = 폴더 6 × 칸 12 × 망 2 = 144. 바깥 fold별 안쪽 검증 행: E1 140, E2 144, T1 146, T2 140.

**안쪽 폴더의 예상값** (D1XM 3.2절과 같음; rel2 `pipeline/model/data` + Add 행):

| 폴더 | Add 행 | 축 앵커 짝 | 반응 수 | 짝 수 | `reactions.csv` sha256 앞 12자리 | 검증 행 |
|---|---|---|---|---|---|---|
| S_E1_E2 | 116 | 212 | 8,707 | 277,394 | `69b02623b947` (= K2_T) | 94 (T1, T2) |
| S_E1_T1 | 113 | 207 | 8,704 | 277,389 | `33363791dec5` | 96 (E2, T2) |
| S_E1_T2 | 114 | 214 | 8,705 | 277,396 | `8801a979891d` | 90 (E2, T1) |
| S_E2_T1 | 115 | 205 | 8,706 | 277,387 | `b1572a46e4aa` | 100 (E1, T2) |
| S_E2_T2 | 116 | 212 | 8,707 | 277,394 | `eb2ed55980dd` | 94 (E1, T1) |
| S_T1_T2 | 113 | 207 | 8,704 | 277,389 | `3a46965a60bd` (= K2_E) | 96 (E1, E2) |

### 3.4 최종 모델의 칸 c* — 4-fold 교차검증 (Fcv)

칸 c마다, fold f마다 K4_f 데이터에서 rel2 망 m = 0, 1을 미세조정해 f의 평가 행을 A2로 예측한다. 190행을 합친 barrier MAE가 가장 작은 칸이 c*다(같으면 작은 번호; c0은 λ0 망 0, 1의 예측). 미세조정 횟수 = 칸 12 × fold 4 × 망 2 = 96. **c*는 최종 모델(TL)에만 쓰고, 성능 판정에는 쓰지 않는다**(c*의 MAE는 같은 행으로 고른 값이라 낙관적이다; Varma & Simon 2006).

### 3.5 시험 망 F와 최종 망 TL

- **F (시험):** fold f마다 K4_f 데이터에서 rel2 망 m = 0…4를 칸 c_f로 미세조정한다. c_f = c0이면 학습하지 않고 rel2 망을 그대로 쓴다. 망은 최대 20개다.
- **TL (최종):** K1_all 데이터(자격 행 229개 전부, 반응 8,820, 짝 277,601)에서 rel2 망 m = 0…4를 칸 c*로 미세조정한다. c* = c0이면 학습하지 않는다(TL = rel2). TL은 평가 행까지 모두 보므로 따로 남은 평가 행이 없다. **TL의 오차는 F의 판정값으로 보고한다**(D1XK가 K1_all의 오차를 K4 값으로 보고한 것과 같은 방식).

### 3.6 추정과 판정 (12절 (4))

평가 행 r, 축 앵커 j ∈ {XH, HY}, 앵커의 DFT 채널 값 e_j, 망의 짝 예측 ŷ_rj(r에서 j를 뺀 차의 예측)에 대해 망 하나의 추정은

  A2:   ê_r = ½ Σ_{j ∈ {XH, HY}} (e_j + ŷ_rj)   (strain, inter, solv 각각; barrier = 세 채널의 합)

이다(D1XS·D1XK와 같음). Σ는 두 앵커에 대한 합, ½은 평균이다. 앙상블 추정 = 그 앙상블 망들의 ê_r 평균, AE_r = |앙상블 추정 − DFT 라벨|, MAE = 190행 AE의 평균. 평가 행은 그 행의 fold를 본 적 없는 망으로만 추정한다(K4_f, F_f; λ0은 안쪽칸 행을 본 적이 없다).

## 4. 단계 0 — 점검

0. 셸에서 `export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x SK=/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold ST=/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer`를 먼저 정한다. 아래 `sbatch`는 모두 `cd $WT`에서 낸다.
1. `cd $WT && git fetch origin && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor 95660e1 HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 35여야 한다). **이 지시서의 결정 번호는 D-(N+1)이다.** 12절 행과 commit 메시지의 `D-<n>`을 그 번호로 바꿔 쓴다. 표에 "D1XT"라는 말이 이미 있으면 STOP. (D1XM이 아직 commit되지 않았다면 D1XT가 D-37을 쓰게 되며, D1XM을 나중에 돌리려면 그 지시서의 번호 검사를 고쳐야 한다. 이것은 STOP이 아니라 보고 사항이다.)
3. `results/transfer/`나 `$ST`가 이미 있으면 STOP. `results/improve/F_choice.json`이 있으면(D1XM의 F가 이미 돌았음) STOP하고 다시 쓸지 묻는다.
4. D1XK 산출물이 있는지 본다: `results/kfold/K_prep.json`(`stop` 비어 있음), `per_reaction.csv`, `folds.csv`, `$SK/data/K4_{E1,E2,T1,T2}`, `$SK/data/K1_all`, `$SK/pred/lam0/seed0…4.csv`, `$SK/pred/K4_*/seed0…9.csv`, `$SK/pairs_d1x.csv`, `$SK/tokens_all/`. `git -C $SK/pairgnn-share rev-parse HEAD`가 `116f38a9194ae17b50a8884f30d311742bd3f1b8`이고 추적 파일 변경이 없어야 한다. 하나라도 없거나 다르면 STOP(sha256은 단계 2 prep가 다시 검사한다).
5. job 자리: `squeue -u $USER`로 실행 중 수와 전체 수를 세어 `free_run = 10 − 실행 중`, `free_submit = 20 − 전체`를 적는다. 모든 제출은 이 안에서 한다. GPU 파티션은 `sinfo -p gpu3,gpu4,gpu5 -o "%.9P %.6t %.10G %C"`로 본다.

## 5. 단계 1 — 결정 기록·스크립트·시험 (새 망을 학습하기 전)

**이 단계의 push가 끝나기 전에는 어떤 망도 학습하지 않는다.**

1. `analysis/d1x/results/DECISIONS.md` 끝(마지막 행 바로 뒤, 같은 표 안)에 12절의 행을 번호만 바꿔 그대로 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
2. 13절의 네 파일을 글자 그대로 옮긴다(`analysis/d1x/surrogate/transfer_x.py`, `transfer_eval.py`, `test_transfer.py`, `analysis/d1x/surrogate/jobs/transfer.slurm`). sha256이 13절 표와 같아야 한다(다르면 STOP).
3. 가짜 자료 시험: `sbatch -p cpu1,cpu2 -J d1xt_test --export=ALL,ENVN=reactot,SCRIPT=surrogate/test_transfer.py,ARGS=/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer_test analysis/d1x/jobs/py.slurm`. 마지막 줄이 `ALL PASS`가 아니면 STOP. (시험: ρ별 안쪽칸 짝 개수와 D1 짝 중복 없음, 안쪽 집합이 바깥 fold와 검증 4분의 1을 빼는지와 동점 규칙, 판정이 better/unclear/worse와 목표 reached/not reached를 맞게 내는지, 네 값 모두 규칙, 짝 하나가 빠지면 exit 3, 안쪽 오차 계산이 손 계산과 같은지, 위치 분류.)
4. 이 파일을 `docs/specs/D1XT.md`로 둔다. commit `D1XT 1: D-<n> (before any new network is trained), scripts` → push. push한 commit을 `results/transfer/T1_commit.txt`에 적어 다음 commit에 넣는다.

## 6. 단계 2 — 준비 (CPU)

1. `mkdir -p $ST /gpfs/tmp_cpu2/yeseo1ee/d1x/logs && sbatch -p cpu1,cpu2 -J d1xt_prep analysis/d1x/surrogate/jobs/transfer.slurm prep`. exit 0, `results/transfer/T_prep.json`의 `stop`이 비어 있어야 한다(exit 3이면 STOP).
2. 스크립트가 검사하는 것(STOP): D1XK `K_prep.json`의 K4_f 네 폴더와 K1_all 폴더 파일 sha256, `$SK/pairs_d1x.csv` sha256 `af3ad4da…1214`, rel2 최종 망 5개 sha256이 D1XK 때와 같음, `$SK/pred`의 λ0·K4 예측 파일이 있음, 안쪽 폴더 6개의 K-1 (a)–(c)(D1XK와 같은 검사)와 3.3절 표의 값(Add 행, 축 앵커 짝, 반응 수, 짝 수, sha256 앞 12자리, 검증 행).
3. `T_prep.json`의 `inner`를 3.3절 표와 직접 비교해 보고한다.

## 7. 단계 3 — 학습 (GPU)

되도록 한 GPU 종류(D1XK와 같은 A10이 있으면 A10)에서 돌린다. 섞이면 `T_runs.csv`의 `gpu` 열로 보고한다(STOP 아님). 이미 끝난 망·예측은 건너뛰므로 잘린 task는 같은 명령으로 다시 내면 이어진다. task에 GPU가 보이지 않으면 스크립트가 멈춘다(STOP 아님, 파티션을 고쳐 다시 낸다). antisymmetry 검사가 실패하면 STOP.

1. **관문 T-0:** `sbatch -p <GPU 파티션> --gres=gpu:1 -J d1xt_gate analysis/d1x/surrogate/jobs/transfer.slurm train --arm gate`. `results/transfer/T_gate.json`의 `pass`가 true여야 한다(아니면 STOP). 검사: rel2 `final_seed0.pt`에서 0 epoch 미세조정은 같은 가중치(최대 차 0), 표준화 그대로; K4_E1에서 ρ = 0.05로 1 epoch를 돌리면 안쪽칸 비율이 정확히 438 / 8,763 = 0.0499829이고 손실이 유한하며 가중치가 움직인다. 예상: `n_reactions` 8,763, `n_interior` 172, `n_interior_pairs` 312, `n_pairs` 277,494.
2. **칸 고르기 두 가지 (Fsel 144회, Fcv 96회):** 서로 독립이므로 자리가 있으면 함께 낸다.
   - `sbatch -p <GPU 파티션> --gres=gpu:1 --array=0-<n-1>%<k> -J d1xt_Fsel analysis/d1x/surrogate/jobs/transfer.slurm train --arm Fsel --ntasks <n>`
   - `sbatch -p <GPU 파티션> --gres=gpu:1 --array=0-<n'-1>%<k'> -J d1xt_Fcv analysis/d1x/surrogate/jobs/transfer.slurm train --arm Fcv --ntasks <n'>`
   - n + n' ≤ free_submit, k + k' ≤ free_run. 각 task는 목록의 연속된 덩어리를 맡는다(같은 데이터 폴더를 한 번만 읽도록). 예: n = 6이면 Fsel task마다 24회(약 1.2 h), n' = 4이면 Fcv task마다 24회(약 1.2 h).
   - 둘 다 망을 저장하지 않고 `$ST/fsel/S_<q1>_<q2>/c<c>_m<m>/pred.csv`, `$ST/fcv/K4_<f>/c<c>_m<m>/pred.csv`(검증 행의 축 짝 예측)와 `run.json`만 남긴다.
3. **선택 (CPU, reactot):** `sbatch -p cpu1,cpu2 -J d1xt_sel --export=ALL,ENVN=reactot,SCRIPT=surrogate/transfer_x.py,ARGS=select analysis/d1x/jobs/py.slurm`. `results/transfer/T_select.csv`(바깥 fold 4 × 칸 13 = 52행, `n_rows` E1 140, E2 144, T1 146, T2 140; 최종 13행, `n_rows` 190)와 `T_choice.json`(`outer`: fold별 c_f, `final`: c*). 두 표(칸 × fold MAE, 칸별 190행 MAE)와 고른 칸을 보고한다. 예측이 빠졌거나 행 수가 다르면 스크립트가 멈춘다(STOP).
4. **F와 TL:**
   - `sbatch -p <GPU 파티션> --gres=gpu:1 --array=0-<n-1>%<k> -J d1xt_F analysis/d1x/surrogate/jobs/transfer.slurm train --arm F --ntasks <n>` (c0을 고른 fold는 건너뛴다. 모든 fold가 c0이면 이 줄을 건너뛰고 보고한다.)
   - `sbatch -p <GPU 파티션> --gres=gpu:1 -J d1xt_TL analysis/d1x/surrogate/jobs/transfer.slurm train --arm TL --ntasks 1` (c* = c0이면 학습할 것이 없다.)
5. **runs (CPU):** `sbatch -p cpu1,cpu2 -J d1xt_runs analysis/d1x/surrogate/jobs/transfer.slurm runs` → `results/transfer/T_runs.csv`. 확인: Fsel 144행, Fcv 96행, F = (c0이 아닌 fold 수) × 5행, TL = 5행(c* ≠ c0일 때). n_reactions·n_pairs: Fsel은 3.3절 표, Fcv·F는 D1XK K4(E1 8,763/277,494, E2 8,761/277,496, T1 8,764/277,501, T2 8,763/277,494), TL은 8,820/277,601. `x_share_mean`은 round(ρ × n_pick) / n_pick과 같아야 한다. 다르면 STOP.
6. commit `D1XT 3: fine-tune choices (nested and final), test networks F, final TL networks` → push(`results/transfer/`의 `T_prep.json`, `T_gate.json`, `T_select.csv`, `T_choice.json`, `T_runs.csv`, `T1_commit.txt`. 망은 scratch에 둔다).

## 8. 단계 4 — 예측과 판정

1. **예측 (GPU):** `sbatch -p <GPU 파티션> --gres=gpu:1 -J d1xt_pred analysis/d1x/surrogate/jobs/transfer.slurm predict`. rel2 `predict.py`와 같은 단계(load_model → 그 망의 표준화 → predict)를 망 하나씩 부르며 축 짝 419개(`$SK/pairs_d1x.csv`)를 예측한다: λ0 5(KV-0), F 20(c_f = c0인 fold는 rel2 망), TL 5 → `$ST/pred/{lam0,F/F_<f>,TL}/seed<m>.csv` 30개(`results/transfer/T_pred.csv`에 sha256). **KV-0:** λ0 예측이 D1XK가 `predict.py`로 만든 `$SK/pred/lam0/seed<m>.csv`와 1e-4 kcal/mol 안에서 같아야 한다(`T_pred_KV0.json`). exit 3이면 STOP.
2. **판정 (CPU, reactot):** `sbatch -p cpu1,cpu2 -J d1xt_E --export=ALL,ENVN=reactot,SCRIPT=surrogate/transfer_eval.py,ARGS="--labels $WT/analysis/d1x/surrogate/results/labels_d1x_3ch_f.parquet --anchors $WT/analysis/d1x/surrogate/results/anchors_d1x_p4.csv --axis $SK/pairgnn-share/pipeline/model/data/reactions.csv --folds $WT/analysis/d1x/surrogate/results/kfold/folds.csv --pred-sk $SK/pred --pred $ST/pred --d1xk $WT/analysis/d1x/surrogate/results/kfold/per_reaction.csv --choice $WT/analysis/d1x/surrogate/results/transfer/T_choice.json --out $WT/analysis/d1x/surrogate/results/transfer" analysis/d1x/jobs/py.slurm` (변수는 제출 셸에서 펼쳐진다). 공백이 든 `ARGS`가 `--export`로 넘어가지 않으면, `py.slurm`과 같은 머리말(ENVN=reactot)에 이 명령 한 줄만 바꾼 임시 job 파일을 `$ST/jobs/`에 만들어 내도 된다(저장소에는 넣지 않는다). exit 3이면 STOP(KV-1: λ0·K4의 A2 앙상블 barrier 추정이 D1XK `per_reaction.csv`와 1e-6 안에서 같음, KV-2: 필요한 짝이 모두 있음).
3. `results/transfer/summary.json`, `per_reaction.csv`, `T_select.csv`, `T_choice.json`의 sha256을 `results/transfer/T_sha256.txt`에 적는다.
4. 보고서 `results/transfer/REPORT_D1XT.md`(한국어, 표 위주, 10절 항목).
5. commit `D1XT 4: transfer learning (F) against joint training (K4_5) and the step-5 target (sha256 in T_sha256.txt)` → push. **여기서 멈춘다.** `transfer_eval.py`가 찍은 마지막 여섯 줄과 보고서를 사용자에게 보여 준다. 최종 모델을 TL로 바꿀지, 안쪽칸 채우기로 갈지는 사용자가 정한다.

## 9. 판정 규칙 (12절 (4))

**1차 비교 (barrier).** D = MAE(F) − MAE(K4_5). D < 0이면 전이학습이 처음부터 함께 학습한 것보다 낫다. 두 앙상블 모두 망 5개이고 같은 seed 번호(망 m은 같은 seed 20261019 + m)를 쓴다.

**구간과 p.** 2단 bootstrap B = 10,000(seed 20261221): 한 번 뽑을 때마다 ① core 16개를 복원 추출하고(한 core의 행은 함께 움직임; Field & Welsh 2007), ② 망 번호를 복원 추출한다. 망 5개짜리 앙상블(λ0, K4_5, F)은 같은 망 번호 뽑기를 함께 쓴다. 양측 p = 2 × min(P*(d ≤ 0), P*(d ≥ 0))(d는 bootstrap 차, P*는 그 비율; 최소 1/B).

| 판정 | 조건 | 뜻 |
|---|---|---|
| better | p < 0.05 그리고 D < 0 | 전이학습이 함께 학습(K4)보다 안쪽칸 오차를 줄인다 |
| worse | p < 0.05 그리고 D > 0 | 전이학습이 오차를 늘린다 |
| unclear | 그 밖 | 이 행 수로는 가릴 수 없다 |

**5단계 목표 (네 값 모두).** t = barrier, strain, inter, solv마다 T_t = 0.4 × MAE(K4, 망 10개, t)(KV-1로 K4가 D1XK 값과 같음을 확인한 뒤 계산; 지금 값으로 0.720, 0.930, 0.785, 0.442). 같은 bootstrap에서 MAE(F, t)의 95 % 구간 [L_t, U_t]를 구한다. 값마다 U_t ≤ T_t이면 reached, L_t > T_t이면 not reached, 그 밖은 unclear이고, 전체 판정은 아래 표다. 넷 모두 넘어야 하는 규칙이므로 넷을 함께 봐도 잘못 "reached"라 할 확률이 하나를 볼 때보다 커지지 않는다(교집합-합집합 검정, Berger 1982). 따라서 다중 비교 보정을 하지 않는다.

| 전체 목표 판정 | 조건 |
|---|---|
| reached | 네 값 모두 U_t ≤ T_t |
| not reached | 하나라도 L_t > T_t |
| unclear | 그 밖 |

**대략의 검출 한계 (미리 추정; 측정이 아님).** D1XK에서 2단 bootstrap 표준오차는 0.035였다. 망 5개 비교이므로 80 % 검정력으로 잡히는 D는 약 0.10–0.15 kcal/mol이다(제 추정; D1XM의 P2와 같은 크기).

**보고만 하는 것 (검정 아님).** F − λ0, K4_5 − λ0(95 % 구간), 채널별 D, 쌍극자별 D(core를 쌍극자 안에서 재추출), 두 치환기의 위치 분류(둘 다 m/p, 하나, 없음; `ts_id`에서 읽음)별 MAE, 망 하나씩의 MAE와 SD, 90 % split-conformal 반폭, 고른 칸 c_f와 c*, 안쪽 선택 표에서 c0 대비 가장 좋은 칸의 차.

## 10. 보고서 `results/transfer/REPORT_D1XT.md`

- 실제 학습 표(종류별 망·실행 수, GPU, 평균 seconds, 실제 안쪽칸 비율), 관문 T-0 값
- 칸 고르기: 칸 × fold MAE 표(안쪽), 칸별 190행 MAE 표(최종), 고른 c_f와 c*, c0을 고른 fold
- barrier·채널 MAE: λ0, K4, K4_5, F
- **판정:** D, 95 % 구간, p, 판정; **목표:** 네 값의 T_t, MAE(F)와 95 % 구간, 값별 판정, 전체 판정(넷 모두)
- 쌍극자별·위치 분류별 결과, 망 하나씩의 MAE SD, conformal 반폭
- 최종 TL 망 5개의 위치(`$ST/models/TL/seed<m>/final_seed0.pt`)와 sha256, "TL의 오차 = F의 판정값" 문장
- 한계: 190행·16 core라는 크기; 안쪽 선택은 4분의 1 두 개(Add 113–116개)로 학습한 망에서 했으나 F는 세 개(170–173개)로 학습함; c*의 MAE는 낙관적이라 판정에 쓰지 않음; 목표 네 값은 D1 para 계열에서 오차 모양을 rel2와 같다고 가정해 얻은 값이라 안쪽칸 계열을 DFT로 끝까지 계산해 보기 전에는 확인되지 않음

## 11. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `95660e1`의 후손이 아님, 마지막 결정 번호 < 35, "D1XT"가 이미 DECISIONS에 있음, `results/transfer/`나 `$ST`가 이미 있음, D1XM의 F가 이미 돎(`results/improve/F_choice.json`), D1XK 산출물이 없거나 rel2 사본이 `116f38a`가 아님 |
| 1 | 스크립트 sha256 불일치, `test_transfer.py` 실패 |
| 2 | prep exit 3(D1XK 파일·망 sha256, 예측 파일, K-1, 3.3절 표와 다른 값) |
| 3 | 관문 T-0 실패, antisymmetry 실패, 선택의 예측 누락·행 수 불일치, `T_runs.csv`의 수·비율이 예상과 다름 |
| 4 | KV-0(예측), KV-1·KV-2(판정) 실패(exit 3) |
| 언제든 | pairgnn 코드·설정·손실·표준화를 3절 밖으로 바꾸고 싶어짐; 칸 표·선택 규칙·판정 규칙·목표를 결과를 본 뒤 바꾸고 싶어짐; 분할·자격·평가 행을 바꾸게 됨; D1XK·D1XS 결과나 등록 파일을 고쳐야 함; 사용자의 다른 잡을 건드려야 함; force push가 필요함; fast-forward 불가 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 12. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 요청(2026-12-21 15:52 KST, "d1x를 통해서 transfer learning을 하겠다는 계획에 대한 실행 claude code 명령 md파일을 작성해줘"; 새 망을 학습하기 전). 연구 계획: D1(싼 라벨)과 소규모 D1X(비싼 라벨)로 모델을 만들고, 그 모델로 안쪽칸을 채워 숨은 꺾임 후보를 고르고 DFT로 검증한다. D1XK(D-35)에서 190행 barrier MAE는 λ0 1.951, K4 1.800, K4 망 0…4 1.787이었다. 실행 지시서 `docs/specs/D1XT.md`. | (1) **TL 미세조정.** rel2 최종 망 m(m = 0…4)과 그 표준화에서 출발해 n_ft epoch, AdamW lr η(cosine으로 0까지), epoch마다 학습 반응 수만큼의 짝 중 round(ρ n_pick)개를 안쪽칸 반응을 가진 짝에서(부족하면 복원), 나머지를 D1 짝에서 비복원으로 뽑는다. seed 20261019 + m. 칸은 c0(미세조정 없음)과 {1e-4, 3.33e-4} × {5, 20} × {0.01, 0.05, 0.2}의 13칸. (2) **시험용 칸 c_f (중첩).** 바깥 fold f마다, f와 검증 4분의 1 g를 뺀 두 4분의 1의 자격 행만 더한 데이터에서 망 m = 0, 1을 미세조정해 g의 평가 행을 A2로 예측하고, 세 g를 합친 barrier MAE가 가장 작은 칸(같으면 작은 번호). 바깥 fold의 행은 쓰지 않는다. (3) **최종 칸 c*와 최종 망.** K4_f 데이터에서 망 m = 0, 1을 미세조정해 fold f를 예측한 190행 barrier MAE가 가장 작은 칸(같으면 작은 번호)을 c*로 하고, 자격 행 229개 전부(K1_all)에서 망 m = 0…4를 c*로 미세조정한 것을 최종 TL 모델로 둔다. c*의 MAE는 판정에 쓰지 않는다. TL의 오차는 (4)의 F 값으로 보고한다. (4) **판정(barrier).** F_f = K4_f 데이터에서 망 m = 0…4를 c_f로 미세조정한 망(c_f = c0이면 rel2 망). D = MAE(F, A2) − MAE(K4_5, A2). 2단 bootstrap(core 16개와 망 번호를 함께 복원 추출, 망 5개 앙상블은 같은 뽑기; B = 10,000, seed 20261221), 양측 p. better ⟺ p < 0.05 그리고 D < 0, worse ⟺ p < 0.05 그리고 D > 0, 그 밖은 unclear. **5단계 목표:** t = barrier, strain, inter, solv마다 T_t = 0.4 × MAE(K4, A2, 망 10개, t)(지금 값 0.720, 0.930, 0.785, 0.442 kcal/mol; D1 para 계열 89개에서 오차를 키워 본 숨은 꺾임 판정에서 정함, 찾기는 solv가 좌우); MAE(F, t)의 95 % 상한 ≤ T_t이면 그 값은 reached, 하한 > T_t이면 not reached. 넷 모두 reached이면 reached, 하나라도 not reached이면 not reached, 그 밖은 unclear(교집합-합집합 규칙, 보정 없음). (5) **보고만.** F − λ0, 채널·쌍극자·위치 분류별 결과, 망별 MAE 퍼짐, conformal 반폭, 고른 칸. (6) **범위.** D-35의 분할·자격·평가 행·K4 망·판정과 D1XK·D1XS 결과는 바꾸지 않는다. 최종 모델을 TL로 바꿀지(D-36의 K1_all 대신)는 결과를 본 뒤 사용자가 정한다. 코드 `surrogate/transfer_x.py`, `surrogate/transfer_eval.py`(가짜 자료 시험 `surrogate/test_transfer.py` 통과). |

## 참고문헌 (DOI는 Crossref에서 확인)

- Pan, S. J. & Yang, Q. A survey on transfer learning. *IEEE Trans. Knowl. Data Eng.* **22**, 1345–1359 (2010). https://doi.org/10.1109/TKDE.2009.191
- Smith, J. S. et al. Approaching coupled cluster accuracy with a general-purpose neural network potential through transfer learning. *Nat. Commun.* **10**, 2903 (2019). https://doi.org/10.1038/s41467-019-10827-4
- Espley, S. G., Farrar, E. H. E., Buttar, D., Tomasi, S. & Grayson, M. N. Machine learning reaction barriers in low data regimes: a horizontal and diagonal transfer learning approach. *Digit. Discov.* **2**, 941–951 (2023). https://doi.org/10.1039/D3DD00085K
- Spiekermann, K. A., Pattanaik, L. & Green, W. H. Fast predictions of reaction barrier heights: toward coupled-cluster accuracy. *J. Phys. Chem. A* **126**, 3976–3986 (2022). https://doi.org/10.1021/acs.jpca.2c02614
- Robins, A. Catastrophic forgetting, rehearsal and pseudorehearsal. *Connect. Sci.* **7**, 123–146 (1995). https://doi.org/10.1080/09540099550039318
- Kirkpatrick, J. et al. Overcoming catastrophic forgetting in neural networks. *Proc. Natl. Acad. Sci. USA* **114**, 3521–3526 (2017). https://doi.org/10.1073/pnas.1611835114
- Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* **7**, 91 (2006). https://doi.org/10.1186/1471-2105-7-91
- Berger, R. L. Multiparameter hypothesis testing and acceptance sampling. *Technometrics* **24**, 295–300 (1982). https://doi.org/10.1080/00401706.1982.10487790
- Field, C. A. & Welsh, A. H. Bootstrapping clustered data. *J. R. Stat. Soc. B* **69**, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x

## 13. 스크립트 (글자 그대로 쓴다)

| 파일 | sha256 |
|---|---|
| `analysis/d1x/surrogate/transfer_x.py` | `afefbe134303ea85a62df3a36dce1800e977d677a3dc66e1bcab51bed6f0e1f7` |
| `analysis/d1x/surrogate/transfer_eval.py` | `89ad2992622ec03dd7a9c8483cfc2ad52a7b2f4eb12090b66ac29e7cf8fa344d` |
| `analysis/d1x/surrogate/test_transfer.py` | `66757ef90683e78b6ee96a9a9237ef174c01c272e11089d2327b342b02c942ab` |
| `analysis/d1x/surrogate/jobs/transfer.slurm` | `6a89f663a0cb4e0ff73dfe2c3dd9ce30b1afa25b0cd1f8fedf8a8e4098784171` |

각 파일은 아래 코드 블록의 내용 그대로다(블록 안의 마지막 줄 뒤에 줄바꿈 하나). 옮긴 뒤 sha256을 위 표와 비교한다.

### `analysis/d1x/surrogate/transfer_x.py`

````python
#!/usr/bin/env python3
"""transfer_x.py — D1XT (docs/specs/D1XT.md; the D1XT row of DECISIONS.md): transfer learning for the interior cells.
Pretrained network = rel2 final network m (trained on D1 only, unchanged). Fine-tuning = a few more epochs on D1 + D1X
with a fixed share rho of interior pairs per epoch (D1 pairs kept in every epoch against forgetting).

    python transfer_x.py prep                                  # pairgnn env, CPU: checks, six inner data folders
    python transfer_x.py train --arm gate                      # pairgnn env, GPU: T-0 (start = rel2 net, planned share)
    python transfer_x.py train --arm Fsel --task i --ntasks n  # pairgnn env, GPU: share i of the 144 inner fine-tunes
    python transfer_x.py train --arm Fcv  --task i --ntasks n  # pairgnn env, GPU: share i of the 96 fine-tunes for c*
    python transfer_x.py select                                # reactot (py.slurm), CPU: c_f per outer fold, and c*
    python transfer_x.py train --arm F    --task i --ntasks n  # pairgnn env, GPU: test networks (<= 20)
    python transfer_x.py train --arm TL   --task i --ntasks n  # pairgnn env, GPU: the final TL model (5 networks)
    python transfer_x.py predict                               # pairgnn env, GPU: axis pairs of F, TL and lam0 (KV-0)
    python transfer_x.py runs                                  # any env: results/transfer/T_runs.csv

Data folders (all read only, from D1XK): K4_f = rel2 data + the eligible rows outside fold f; K1_all = rel2 data + all
229 eligible rows. Inner folders S_<q1>_<q2> = rel2 data + the eligible rows of quarters q1 and q2 (built here, $ST/data).
Fine-tune (one network): start from rel2 final_seed<m>.pt with its own standardisation; E epochs on the folder, AdamW
  lr eta (weight decay as rel2), cosine to 0 over the E epochs, batch, dropout and loss as rel2; each epoch draws
  n_pick = number of training reactions pairs, round(rho n_pick) of them from the pairs that hold an interior
  reaction (with replacement only if more than there are) and the rest from the D1 pairs (without replacement).
  seed 20261019 + m. Cells (eta, E, rho): GRID_F, c = 0 = no fine-tuning (rel2 itself).
Fsel (nested choice, the test): outer fold f, validation quarter g != f, S = the other two quarters: networks m = 0, 1
  fine-tuned on S_<q1>_<q2> predict the evaluated rows of g; c_f = the cell with the lowest barrier MAE over the three g
  (A2 estimate of the mean of the two networks; ties -> lower c). The rows of f are never used to choose c_f.
Fcv (choice for the final model): networks m = 0, 1 fine-tuned on K4_f predict the evaluated rows of f; c* = the cell
  with the lowest barrier MAE over all 190 evaluated rows (ties -> lower c). c* is used only for TL, never to score.
F: networks m = 0..4 fine-tuned on K4_f with c_f (none if c_f = 0: rel2 itself) -> scored on fold f (transfer_eval.py).
TL: networks m = 0..4 fine-tuned on K1_all with c* (the final transfer-learning model; no held-out row is left).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kfold_x as KX  # noqa: E402

RES = HERE / "results"
KRES = RES / "kfold"
TRES = RES / "transfer"
D1XRES = HERE.parent / "results"
SK = KX.SK                                                          # D1XK scratch (read only here)
ST = Path(os.environ.get("D1XT_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer"))
PGS, BASE, FINAL_DIR, TOK_ALL = KX.PGS, KX.BASE, KX.FINAL_DIR, KX.TOK_ALL
FOLDS = KX.FOLDS
SEED0 = 20261019
N_NETS, CHOICE_SEEDS = 5, (0, 1)
INNER = list(itertools.combinations(FOLDS, 2))                      # the two training quarters of an inner fine-tune
PAIRS_D1X_SHA = "af3ad4da304628436bcc361b8c82943a45a6c17399c70a4be1800ac927bc1214"
TOL_KV0 = 1e-4
ETA0 = 1e-3
# cell 0 = no fine-tuning; then eta (small first) x epochs (few first) x rho (small first): ties go to the earlier cell
GRID_F = [dict(c=0, eta=None, epochs=0, rho=None)] + [
    dict(c=k, eta=eta, epochs=e, rho=r) for k, (eta, e, r) in
    enumerate(itertools.product((ETA0 / 10, ETA0 / 3), (5, 20), (0.01, 0.05, 0.2)), start=1)]
INNER_EXPECT = {                                                    # D1XM 3.2 (same construction, same rows)
    "S_E1_E2": dict(n_add=116, n_anchor_pairs=212, n_reactions=8707, n_pairs=277394, sha12="69b02623b947", n_val=94),
    "S_E1_T1": dict(n_add=113, n_anchor_pairs=207, n_reactions=8704, n_pairs=277389, sha12="33363791dec5", n_val=96),
    "S_E1_T2": dict(n_add=114, n_anchor_pairs=214, n_reactions=8705, n_pairs=277396, sha12="8801a979891d", n_val=90),
    "S_E2_T1": dict(n_add=115, n_anchor_pairs=205, n_reactions=8706, n_pairs=277387, sha12="b1572a46e4aa", n_val=100),
    "S_E2_T2": dict(n_add=116, n_anchor_pairs=212, n_reactions=8707, n_pairs=277394, sha12="eb2ed55980dd", n_val=94),
    "S_T1_T2": dict(n_add=113, n_anchor_pairs=207, n_reactions=8704, n_pairs=277389, sha12="3a46965a60bd", n_val=96),
}


# ------------------------------------------------------------------ pure helpers (tested in test_transfer.py)
def mixed_batches(rng: np.random.Generator, d_idx: np.ndarray, x_idx: np.ndarray, n_pick: int, rho: float,
                  batch_size: int = 64):
    """One epoch: round(rho n_pick) pairs from x_idx (with replacement only if more than len(x_idx)), the rest from
    d_idx without replacement, shuffled together, in mini-batches. Yields index arrays into the training pairs."""
    n_x = int(round(rho * n_pick))
    n_d = min(n_pick - n_x, len(d_idx))
    take_x = rng.choice(x_idx, size=n_x, replace=n_x > len(x_idx)) if n_x else np.zeros(0, int)
    take_d = rng.choice(d_idx, size=n_d, replace=False)
    order = rng.permutation(np.concatenate([take_d, take_x]))
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


def split_runs(runs: list, task: int, ntasks: int) -> list:
    """Contiguous blocks, so that one task loads few data folders."""
    return [runs[k] for k in np.array_split(np.arange(len(runs)), ntasks)[task]]


def inner_set(f: str, g: str) -> tuple:
    """The two quarters an inner fine-tune for outer fold f and validation quarter g is trained on."""
    return tuple(q for q in FOLDS if q not in (f, g))


def choose_cell(table: pd.DataFrame) -> pd.DataFrame:
    """table: rows (fold, c, mae). Per fold the lowest mae; ties -> the lower c (the milder cell)."""
    t = table.sort_values(["fold", "mae", "c"], kind="mergesort")
    return t.groupby("fold", sort=True).head(1).reset_index(drop=True)


def choose_global(table: pd.DataFrame) -> int:
    """table: rows (c, mae) over all evaluated rows. Lowest mae; ties -> the lower c."""
    t = table.sort_values(["mae", "c"], kind="mergesort")
    return int(t.iloc[0].c)


# ------------------------------------------------------------------ inputs
def fold_table() -> pd.DataFrame:
    return pd.read_csv(KRES / "folds.csv", dtype={"job_id": str})


def write_json(path: Path, obj) -> None:
    KX.write_json(path, obj)


def sha(p) -> str:
    return KX.sha(p)


# ------------------------------------------------------------------ prep
def cmd_prep() -> int:
    KX.rel2_imports()
    import make_tables as MT
    stop = []
    kprep = json.loads((KRES / "K_prep.json").read_text())
    if kprep["stop"]:
        stop.append(f"D1XK K_prep.json has stop entries: {kprep['stop']}")
    for ens in [f"K4_{f}" for f in FOLDS] + ["K1_all"]:              # D1XK data folders, unchanged
        for name, h in kprep["ensembles"][ens]["sha256"].items():
            if sha(SK / "data" / ens / name) != h:
                stop.append(f"$SK/data/{ens}/{name} differs from K_prep.json")
    if sha(KX.PAIRS) != PAIRS_D1X_SHA:
        stop.append("$SK/pairs_d1x.csv sha256 differs")
    lam0 = {p.name: sha(p) for p in sorted(FINAL_DIR.glob("final_seed*.pt"))}
    if lam0 != kprep["lam0_sha256"]:
        stop.append("rel2 final networks differ from K_prep.json")
    for f in FOLDS:
        for m in range(10):
            if not (SK / "pred" / f"K4_{f}" / f"seed{m}.csv").is_file():
                stop.append(f"missing $SK/pred/K4_{f}/seed{m}.csv")
    for m in range(N_NETS):
        if not (SK / "pred" / "lam0" / f"seed{m}.csv").is_file():
            stop.append(f"missing $SK/pred/lam0/seed{m}.csv")
    if stop:
        write_json(TRES / "T_prep.json", dict(stop=stop))
        print("\n".join(stop))
        return 3
    F = fold_table()
    lab = {r["job_id"]: r for r in json.load(open(D1XRES / "labels_d1x.json"))}
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    tm_x = pd.read_csv(RES / "T_manifest_all.csv")
    tm_x = tm_x[tm_x.rxn_id >= 3000000].set_index("rxn_id", drop=False)
    three = pd.read_parquet(D1XRES / "labels_d1x_3ch.parquet").set_index("meta_rxn_id")
    el = F[F.eligible]
    rep = dict(spec="docs/specs/D1XT.md", written=time.strftime("%F %T"), rel2=KX.REL2, inner={}, stop=[])
    sk_saved = KX.SK
    KX.SK = ST                                                      # build_folder writes to KX.SK / data / <name>
    try:
        for q1, q2 in INNER:
            name = f"S_{q1}_{q2}"
            jobs = sorted(el[el.fold.isin([q1, q2])].job_id)
            info = KX.build_folder(name, jobs, lab, Q, Ap, tm_x, MT)
            chk = KX.k1_checks(name, info, three)
            val = sorted(F[F.evaluated & ~F.fold.isin([q1, q2])].job_id)
            got = dict(n_add=info["n_add"], n_anchor_pairs=info["n_anchor_pairs"], n_reactions=chk["n_reactions"],
                       n_pairs=chk["n_pairs"], sha12=info["sha256"]["reactions.csv"][:12], n_val=len(val))
            rep["inner"][name] = dict(info, K1=chk, n_val=len(val), expected=INNER_EXPECT[name], got=got)
            for k in ("a_ok", "b_ok", "c_ok"):
                if chk.get(k) is False:
                    rep["stop"].append(f"{name}: K-1 {k[0]} failed")
            if got != INNER_EXPECT[name]:
                rep["stop"].append(f"{name}: {got} != expected {INNER_EXPECT[name]}")
            print(json.dumps(dict(name=name, **got)), flush=True)
    finally:
        KX.SK = sk_saved
    write_json(TRES / "T_prep.json", rep)
    return 3 if rep["stop"] else 0


# ------------------------------------------------------------------ training
def setting() -> dict:
    return json.loads((FINAL_DIR / "final.json").read_text())["setting"]


def interior_ids(ds) -> np.ndarray:
    base = set(pd.read_csv(BASE / "reactions.csv", usecols=["rxn_id"]).rxn_id.astype(int))
    return np.array(sorted(set(int(r) for r in ds.rxn_ids) - base), dtype=int)


def fine_tune(ds, start_pt: Path, seed: int, n_epochs: int, rho: float, lr: float, log_every: int = 5):
    """Fine-tune rel2 network start_pt (its weights and its own standardisation) on ds: n_epochs epochs of
    mixed_batches(rho), AdamW(lr, rel2 weight decay), cosine to 0 over n_epochs, rel2 batch size and loss.
    Returns (pairgnn Fit, record)."""
    import torch
    from pairgnn import constants as K
    from pairgnn import training as T
    from pairgnn.model import pair_batch
    T.seed_everything(seed)
    rng = np.random.default_rng(seed)
    ids = ds.rxn_ids
    train = ds.pairs(ids)
    model, scaler, _ = T.load_model(Path(start_pt), T.DEVICE)
    tensors = scaler.tensors(ds.reactions, T.DEVICE)
    s = torch.tensor(scaler.target_scale, dtype=torch.float32, device=T.DEVICE)
    y = torch.tensor(train.y, dtype=torch.float32, device=T.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=K.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
    xs = interior_ids(ds)
    is_x = np.isin(train.ids[:, 0], xs) | np.isin(train.ids[:, 1], xs)
    d_idx, x_idx = np.flatnonzero(~is_x), np.flatnonzero(is_x)
    history, start = [], time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses, n_x, n_all = [], 0, 0
        for chosen in mixed_batches(rng, d_idx, x_idx, len(ids), rho, K.BATCH_SIZE):
            batch, index_i, index_j = pair_batch(tensors, train.rows_i[chosen], train.rows_j[chosen])
            loss = T.loss_fn(model(batch, index_i, index_j), y[torch.as_tensor(chosen, device=T.DEVICE)], s)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
            n_x += int(is_x[chosen].sum())
            n_all += len(chosen)
        schedule.step()
        rec = dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - start, x_share=n_x / n_all)
        if not np.isfinite(rec["loss"]):
            raise RuntimeError(f"loss not finite at epoch {epoch}")
        history.append(rec)
        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"    epoch {epoch}: loss {rec['loss']:.4f} interior share {rec['x_share']:.4f}", flush=True)
    model.eval()
    fitted = T.Fit(model, scaler, tensors, dict(setting()["cell"]), n_epochs, float("inf"), history, time.time() - start)
    record = dict(n_reactions=int(len(ids)), n_pairs=int(len(train)), n_interior=int(len(xs)),
                  n_interior_pairs=int(len(x_idx)),
                  x_share_mean=float(np.mean([h["x_share"] for h in history])) if history else None)
    return fitted, record


def save_net(out: Path, fitted, seed: int, extra: dict, record: dict, ds) -> None:
    from pairgnn import training as T
    check = T.antisymmetry(fitted, ds.pairs(ds.rxn_ids), seed=seed)
    if not check["ok"]:
        raise SystemExit(f"STOP: antisymmetry check failed for {out}: {check}")
    info = dict(seed=seed, cell=fitted.cell, epochs=int(fitted.best_epoch), seconds=fitted.seconds,
                target_scale=fitted.scaler.target_scale.tolist(), antisymmetry=check,
                loss_tail=[h["loss"] for h in fitted.history[-3:]], **extra, **record)
    T.save_model(out / "final_seed0.pt", fitted, dict(fold="all", seed=seed, epochs=int(fitted.best_epoch), **extra))
    T.write_json(out / "final_seed0.json", info)
    T.write_json(out / "final.json", dict(setting=dict(cell=fitted.cell, epochs=int(fitted.best_epoch)),
                                          n_reactions=record["n_reactions"], n_pairs=record["n_pairs"], seeds=[info],
                                          environment=T.environment()))


def run_list(arm: str) -> list:
    if arm == "Fsel":
        return [dict(arm="Fsel", S=(q1, q2), m=m, cell=c, data=ST / "data" / f"S_{q1}_{q2}",
                     out=ST / "fsel" / f"S_{q1}_{q2}" / f"c{c['c']}_m{m}")
                for q1, q2 in INNER for c in GRID_F[1:] for m in CHOICE_SEEDS]
    if arm == "Fcv":
        return [dict(arm="Fcv", f=f, m=m, cell=c, data=SK / "data" / f"K4_{f}",
                     out=ST / "fcv" / f"K4_{f}" / f"c{c['c']}_m{m}")
                for f in FOLDS for c in GRID_F[1:] for m in CHOICE_SEEDS]
    choice = json.loads((TRES / "T_choice.json").read_text())
    if arm == "F":
        return [dict(arm="F", f=f, m=m, cell=choice["outer"][f], data=SK / "data" / f"K4_{f}",
                     out=ST / "models" / f"F_{f}" / f"seed{m}")
                for f in FOLDS for m in range(N_NETS) if choice["outer"][f]["c"] != 0]
    if arm == "TL":
        if choice["final"]["c"] == 0:
            return []
        return [dict(arm="TL", m=m, cell=choice["final"], data=SK / "data" / "K1_all",
                     out=ST / "models" / "TL" / f"seed{m}") for m in range(N_NETS)]
    raise SystemExit(f"unknown arm {arm}")


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU visible to this task")
    return torch.cuda.get_device_name(0)


def state_diff(a, b) -> float:
    if list(a) != list(b):
        return float("inf")
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def cmd_gate() -> int:
    """T-0 on K4_E1 with rel2 final_seed0: (a) zero epochs give back the rel2 network exactly and keep its
    standardisation; (b) one epoch with rho = 0.05 draws exactly round(0.05 n_pick) interior pairs, the loss is
    finite and the weights move."""
    KX.rel2_imports()
    import torch
    from pairgnn import training as T
    from pairgnn.data import Dataset
    gpu = check_gpu()
    ds = Dataset(SK / "data" / "K4_E1", TOK_ALL)
    start = FINAL_DIR / "final_seed0.pt"
    ref, ref_scaler, _ = T.load_model(start, T.DEVICE)
    zero, _ = fine_tune(ds, start, SEED0, 0, 0.05, ETA0 / 10)
    one, rec = fine_tune(ds, start, SEED0, 1, 0.05, ETA0 / 10, log_every=1)
    d0 = state_diff(ref.state_dict(), zero.model.state_dict())
    d1 = state_diff(ref.state_dict(), one.model.state_dict())
    same_scale = bool(np.array_equal(np.asarray(ref_scaler.target_scale), np.asarray(one.scaler.target_scale)))
    n_pick = len(ds.rxn_ids)
    want = round(0.05 * n_pick) / n_pick
    loss1 = one.history[0]["loss"] if one.history else None
    out = dict(gpu=gpu, torch=torch.__version__, zero_epochs_max_diff=d0, one_epoch_max_diff=d1,
               same_standardisation=same_scale, x_share_epoch1=rec["x_share_mean"], x_share_planned=want,
               n_reactions=n_pick, n_interior=rec["n_interior"], n_interior_pairs=rec["n_interior_pairs"],
               n_pairs=rec["n_pairs"], loss_epoch1=loss1)
    out["pass"] = bool(d0 == 0.0 and d1 > 0.0 and same_scale and loss1 is not None and np.isfinite(loss1)
                       and abs(rec["x_share_mean"] - want) < 1e-12)
    write_json(TRES / "T_gate.json", out)
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 3


def predict_rows(fitted, job_ids: set, lab: pd.DataFrame, pairs_axis: pd.DataFrame) -> pd.DataFrame:
    """Axis-pair predictions (pairs_d1x.csv) of the rows job_ids with a fitted network."""
    from pairgnn.data import Reactions
    from pairgnn.model import predict
    mids = set(lab[lab.job_id.isin(job_ids)].meta_rxn_id.astype(int))
    pv = pairs_axis[pairs_axis.i_rxn.isin(mids)].reset_index(drop=True)
    if pv.i_rxn.nunique() != len(job_ids):
        raise SystemExit(f"STOP: {pv.i_rxn.nunique()} of {len(job_ids)} rows have axis pairs")
    Rv = Reactions(set(pv.i_rxn) | set(pv.j_rxn), TOK_ALL)
    tv = fitted.scaler.tensors(Rv, fitted.tensors["mask"].device)
    yhat = predict(fitted.model, fitted.scaler.target_scale, tv,
                   np.array([Rv.row_of[int(i)] for i in pv.i_rxn]), np.array([Rv.row_of[int(j)] for j in pv.j_rxn]))
    out = pv[["pair_id", "i_rxn", "j_rxn"]].copy()
    for k, t in enumerate(("strain", "inter", "solv", "barrier")):
        out[t] = yhat[:, k]
    return out


def cmd_train(arm: str, task: int, ntasks: int) -> int:
    if arm == "gate":
        return cmd_gate()
    KX.rel2_imports()
    from pairgnn.data import Dataset
    gpu = check_gpu()
    runs = run_list(arm)
    mine = split_runs(runs, task, ntasks) if runs else []
    print(f"[transfer_x] {arm} task {task}/{ntasks}: {len(mine)} of {len(runs)} runs on {gpu}", flush=True)
    cache = {}
    pairs_axis = pd.read_csv(KX.PAIRS)
    F = fold_table()
    lab = pd.read_parquet(RES / "labels_d1x_3ch_f.parquet", columns=["job_id", "meta_rxn_id"])
    for r in mine:
        pred_only = arm in ("Fsel", "Fcv")
        done = r["out"] / ("pred.csv" if pred_only else "final_seed0.pt")
        if done.is_file() and (r["out"] / ("run.json" if pred_only else "final_seed0.json")).is_file():
            print(f"[transfer_x] skip {r['out']}", flush=True)
            continue
        if str(r["data"]) not in cache:
            cache.clear()
            cache[str(r["data"])] = Dataset(r["data"], TOK_ALL)
        ds = cache[str(r["data"])]
        seed = SEED0 + r["m"]
        c = r["cell"]
        start = FINAL_DIR / f"final_seed{r['m']}.pt"
        t0 = time.time()
        fitted, rec = fine_tune(ds, start, seed, int(c["epochs"]), float(c["rho"]), float(c["eta"]))
        extra = dict(arm=arm, c=int(c["c"]), rho=float(c["rho"]), eta=float(c["eta"]), start=start.name)
        if not pred_only:
            save_net(r["out"], fitted, seed, extra, rec, ds)
        else:
            if arm == "Fsel":                                           # the two quarters outside S
                val = set(F[F.evaluated & ~F.fold.isin(r["S"])].job_id)
                tag = dict(S="_".join(r["S"]))
            else:                                                       # Fcv: the evaluated rows of fold f
                val = set(F[F.evaluated & (F.fold == r["f"])].job_id)
                tag = dict(f=r["f"])
            out = predict_rows(fitted, val, lab, pairs_axis)
            r["out"].mkdir(parents=True, exist_ok=True)
            KX.write_atomic(r["out"] / "pred.csv", out.to_csv(index=False))
            write_json(r["out"] / "run.json", dict(**tag, m=r["m"], seed=seed, gpu=gpu, seconds=fitted.seconds,
                                                   loss_tail=[h["loss"] for h in fitted.history[-3:]], **extra, **rec))
        del fitted
        print(f"[transfer_x] done {arm} {r['out']} {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------ choices
def cmd_select() -> int:
    import transfer_eval as TE
    F = fold_table()
    ctx = TE.load_ctx(RES / "labels_d1x_3ch_f.parquet", RES / "anchors_d1x_p4.csv", BASE / "reactions.csv")
    lam0 = [SK / "pred" / "lam0" / f"seed{m}.csv" for m in CHOICE_SEEDS]
    rows = []
    for f in FOLDS:                                                     # nested: c_f from the three other quarters
        for c in GRID_F:
            ae = []
            for g in FOLDS:
                if g == f:
                    continue
                val = F[F.evaluated & (F.fold == g)].job_id.tolist()
                if c["c"] == 0:
                    files = lam0
                else:
                    q1, q2 = inner_set(f, g)
                    files = [ST / "fsel" / f"S_{q1}_{q2}" / f"c{c['c']}_m{m}" / "pred.csv" for m in CHOICE_SEEDS]
                ae.append(TE.inner_abs_errors(val, files, ctx))
            ae = np.concatenate(ae)
            want = int((F.evaluated & (F.fold != f)).sum())
            if len(ae) != want:
                raise SystemExit(f"STOP: fold {f} cell {c['c']}: {len(ae)} inner rows, want {want}")
            rows.append(dict(level="outer", fold=f, c=c["c"], eta=c["eta"], epochs=c["epochs"], rho=c["rho"],
                             n_rows=len(ae), mae=float(ae.mean())))
    cv = []
    for c in GRID_F:                                                    # c* for the final model: plain 4-fold CV
        ae = []
        for f in FOLDS:
            val = F[F.evaluated & (F.fold == f)].job_id.tolist()
            files = lam0 if c["c"] == 0 else [ST / "fcv" / f"K4_{f}" / f"c{c['c']}_m{m}" / "pred.csv"
                                              for m in CHOICE_SEEDS]
            ae.append(TE.inner_abs_errors(val, files, ctx))
        ae = np.concatenate(ae)
        if len(ae) != int(F.evaluated.sum()):
            raise SystemExit(f"STOP: Fcv cell {c['c']}: {len(ae)} rows, want {int(F.evaluated.sum())}")
        cv.append(dict(level="final", fold="all", c=c["c"], eta=c["eta"], epochs=c["epochs"], rho=c["rho"],
                       n_rows=len(ae), mae=float(ae.mean())))
    T = pd.DataFrame(rows + cv)
    pick = choose_cell(T[T.level == "outer"])
    cstar = choose_global(T[T.level == "final"])

    def cell(c, mae):
        g = GRID_F[c]
        return dict(c=int(c), eta=g["eta"], epochs=int(g["epochs"]), rho=g["rho"], mae=float(mae))
    choice = dict(outer={r.fold: cell(r.c, r.mae) for r in pick.itertuples()},
                  final=cell(cstar, float(T[(T.level == "final") & (T.c == cstar)].mae.iloc[0])))
    TRES.mkdir(parents=True, exist_ok=True)
    KX.write_atomic(TRES / "T_select.csv", T.to_csv(index=False))
    write_json(TRES / "T_choice.json", choice)
    print(T[T.level == "outer"].pivot(index="c", columns="fold", values="mae").round(4).to_string())
    print(T[T.level == "final"][["c", "mae"]].round(4).to_string(index=False))
    print(json.dumps(choice, indent=1))
    return 0


# ------------------------------------------------------------------ predict
def cmd_predict() -> int:
    """Axis pairs ($SK/pairs_d1x.csv, 419 pairs) of every F and TL network and, as KV-0, of the rel2 networks with
    the same in-process steps (load_model, the network's own standardisation, predict): lam0 must equal the D1XK files
    made by rel2 predict.py ($SK/pred/lam0/seed<m>.csv) within 1e-4 kcal/mol."""
    KX.rel2_imports()
    from pairgnn import constants as K
    from pairgnn.data import Reactions
    from pairgnn.model import predict
    from pairgnn.training import DEVICE, load_model
    gpu = check_gpu()
    choice = json.loads((TRES / "T_choice.json").read_text())
    pairs = pd.read_csv(KX.PAIRS)
    R = Reactions(set(pairs.i_rxn) | set(pairs.j_rxn), TOK_ALL)
    ri = np.array([R.row_of[int(r)] for r in pairs.i_rxn])
    rj = np.array([R.row_of[int(r)] for r in pairs.j_rxn])
    nets = [("lam0", m, FINAL_DIR / f"final_seed{m}.pt", ST / "pred" / "lam0" / f"seed{m}.csv") for m in range(N_NETS)]
    for f in FOLDS:
        nets += [("F", m, FINAL_DIR / f"final_seed{m}.pt" if choice["outer"][f]["c"] == 0
                  else ST / "models" / f"F_{f}" / f"seed{m}" / "final_seed0.pt",
                  ST / "pred" / "F" / f"F_{f}" / f"seed{m}.csv") for m in range(N_NETS)]
    nets += [("TL", m, FINAL_DIR / f"final_seed{m}.pt" if choice["final"]["c"] == 0
              else ST / "models" / "TL" / f"seed{m}" / "final_seed0.pt",
              ST / "pred" / "TL" / f"seed{m}.csv") for m in range(N_NETS)]
    kv0 = {}
    for arm, m, pt, out in nets:
        if not pt.is_file():
            raise SystemExit(f"STOP: missing {pt}")
        if not out.is_file():
            model, scaler, _ = load_model(pt, DEVICE)
            yhat = predict(model, scaler.target_scale, scaler.tensors(R, DEVICE), ri, rj)
            frame = pairs[["pair_id", "i_rxn", "j_rxn"]].copy()
            for k, t in enumerate(K.TARGETS):
                frame[t] = yhat[:, k]
            out.parent.mkdir(parents=True, exist_ok=True)
            KX.write_atomic(out, frame.to_csv(index=False))
        if arm == "lam0":
            new = pd.read_csv(out).set_index(["i_rxn", "j_rxn"])
            ref = pd.read_csv(SK / "pred" / "lam0" / f"seed{m}.csv").set_index(["i_rxn", "j_rxn"])
            common = new.index.intersection(ref.index)
            d = float(np.abs(new.loc[common, list(K.TARGETS)].to_numpy() - ref.loc[common, list(K.TARGETS)].to_numpy()).max())
            kv0[f"lam0_seed{m}"] = dict(n_pairs=int(len(common)), max_diff=d)
    rows = [dict(arm=p.relative_to(ST / "pred").parts[0], file=str(p.relative_to(ST / "pred")), sha256=sha(p))
            for p in sorted((ST / "pred").rglob("*.csv"))]
    KX.write_atomic(TRES / "T_pred.csv", pd.DataFrame(rows).to_csv(index=False))
    worst = max(v["max_diff"] for v in kv0.values())
    n_ok = all(v["n_pairs"] == len(pairs) for v in kv0.values())
    write_json(TRES / "T_pred_KV0.json", dict(gpu=gpu, max_diff=worst, all_419_pairs=n_ok, detail=kv0))
    want = N_NETS * (1 + len(FOLDS) + 1)
    print(f"{len(rows)} prediction files (want {want}); KV-0 max diff {worst:.3g}, all pairs {n_ok}")
    return 0 if (len(rows) == want and worst <= TOL_KV0 and n_ok) else 3


# ------------------------------------------------------------------ runs
def cmd_runs() -> int:
    rows = []
    for d in sorted((ST / "models").glob("*/seed*")) if (ST / "models").is_dir() else []:
        if not (d / "final_seed0.json").is_file():
            continue
        s = json.loads((d / "final_seed0.json").read_text())
        env = json.loads((d / "final.json").read_text()).get("environment", {})
        rows.append(dict(arm=s["arm"], ens=d.parent.name, m=int(d.name[4:]), seed=s["seed"], c=s["c"], eta=s["eta"],
                         epochs=s["epochs"], rho=s["rho"], x_share_mean=s["x_share_mean"],
                         n_reactions=s["n_reactions"], n_pairs=s["n_pairs"], n_interior=s["n_interior"],
                         n_interior_pairs=s["n_interior_pairs"], seconds=round(float(s["seconds"]), 1),
                         antisymmetry_ok=bool(s["antisymmetry"]["ok"]), gpu=env.get("gpu"),
                         pt_sha256=sha(d / "final_seed0.pt")))
    for sub in ("fsel", "fcv"):
        for p in sorted((ST / sub).glob("*/*/run.json")) if (ST / sub).is_dir() else []:
            s = json.loads(p.read_text())
            rows.append(dict(arm=s["arm"], ens=p.parent.parent.name, m=s["m"], seed=s["seed"], c=s["c"], eta=s["eta"],
                             epochs=None, rho=s["rho"], x_share_mean=s["x_share_mean"], n_reactions=s["n_reactions"],
                             n_pairs=s["n_pairs"], n_interior=s["n_interior"], n_interior_pairs=s["n_interior_pairs"],
                             seconds=round(float(s["seconds"]), 1), gpu=s["gpu"]))
    L = pd.DataFrame(rows)
    KX.write_atomic(TRES / "T_runs.csv", L.to_csv(index=False))
    print(L.groupby("arm").size().to_string() if len(L) else "no runs")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "select", "predict", "runs"])
    ap.add_argument("--arm", choices=["gate", "Fsel", "Fcv", "F", "TL"], default=None)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "prep":
        sys.exit(cmd_prep())
    if a.cmd == "train":
        if a.arm is None:
            raise SystemExit("--arm is required")
        sys.exit(cmd_train(a.arm, int(os.environ.get("SLURM_ARRAY_TASK_ID", a.task)), a.ntasks))
    if a.cmd == "select":
        sys.exit(cmd_select())
    if a.cmd == "predict":
        sys.exit(cmd_predict())
    sys.exit(cmd_runs())
````

### `analysis/d1x/surrogate/transfer_eval.py`

````python
#!/usr/bin/env python3
"""transfer_eval.py — D1XT Phase E (docs/specs/D1XT.md): transfer learning (F) against joint training (K4_5) and rel2
(lam0) on the 190 evaluated interior rows, and the pre-registered target for step 5 of the research plan.

  python transfer_eval.py --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv \
      --axis $PGS/pipeline/model/data/reactions.csv --folds results/kfold/folds.csv --pred-sk $SK/pred \
      --pred $ST/pred --d1xk results/kfold/per_reaction.csv --choice results/transfer/T_choice.json \
      --out results/transfer

Rows: the evaluated rows of folds.csv. A row of fold f is scored only by networks that never saw it: K4_f and F_f
  (trained without fold f), lam0 (rel2, never saw an interior row).
Networks: lam0 m = 0..4 ($SK/pred/lam0/seed<m>.csv), K4 m = 0..9 ($SK/pred/K4_<f>/seed<m>.csv; K4_5 = m 0..4),
  F m = 0..4 ($ST/pred/F/F_<f>/seed<m>.csv). Each file holds the axis pairs of every row.
Estimate of one network m for row r (A2, as D1XS / D1XK): e^_r = 1/2 sum over j in {XH, HY} of (e_j + y^_rj) for
  strain, inter and solv (e_j = DFT channel value of the D1 anchor j, y^_rj = predicted difference r - j); barrier =
  sum of the three. Ensemble estimate = mean over its networks; AE = |estimate - DFT label|; MAE over the rows.
Primary (barrier): D = MAE(F) - MAE(K4_5). Two-level bootstrap, B draws (seed --seed): cores with replacement (a
  core's rows move together) and, in the same draw, network indices with replacement, one index draw shared by the
  arms with the same seed numbers (5: lam0, K4_5, F; 10: K4). p = 2 min(P*(d <= 0), P*(d >= 0)) (at least 1/B).
  better if p < 0.05 and D < 0; worse if p < 0.05 and D > 0; else unclear.
Target (step 5): T_t = TARGET_FRAC x MAE(K4, 10 networks) for t = barrier, strain, inter, solv (now 0.720, 0.930,
  0.785, 0.442 kcal/mol). Per t: reached if the 95 % upper bound of MAE(F) <= T_t; not reached if the 95 % lower bound
  > T_t; else unclear. Overall (the verdict): reached only if all four are reached; not reached if any is not reached;
  else unclear (all must pass: intersection-union rule, no multiplicity correction; Berger 1982).
Checks (exit 3): KV-1 the lam0 and K4 ensemble barrier estimates equal D1XK per_reaction.csv (<= 1e-6; same files);
  KV-2 every pair needed is in its file.
Reported only: F - lam0; channels; dipoles (cores resampled inside the dipole); position class of the two
  substituents (both m/p, one, neither; from ts_id); single-network MAE and SD; 90 % split-conformal half-width.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_d1x as EV  # noqa: E402

CH = EV.CHANNELS
TG = EV.TARGETS
FOLDS = ("E1", "E2", "T1", "T2")
NETS = {"lam0": 5, "K4": 10, "F": 5}
GROUP = {"lam0": 5, "K4": 10, "K4_5": 5, "F": 5}                    # which network-index draw an arm uses
TARGET_FRAC = 0.4
TOL_KV1 = 1e-6


# ------------------------------------------------------------------ estimators
def read_pred(path: Path) -> dict:
    p = pd.read_csv(path)
    return {(int(i), int(j)): np.array(v, float) for i, j, *v in p[["i_rxn", "j_rxn", *CH]].itertuples(index=False)}


def estimate_rows(rows: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: dict) -> np.ndarray:
    """rows: job_id, meta_rxn_id -> [n, 4] A2 estimates (strain, inter, solv, barrier)."""
    out = np.empty((len(rows), 4))
    for k, r in enumerate(rows.itertuples()):
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            if pd.isna(j):
                raise KeyError(f"{r.job_id} has no {v} anchor")
            key = (int(r.meta_rxn_id), int(j))
            if key not in pred:
                raise KeyError(f"no prediction for {r.job_id} anchor {v} {int(j)}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + pred[key])
        a2 = np.mean(est, axis=0)
        out[k, :3], out[k, 3] = a2, a2.sum()
    return out


def load_ctx(labels: Path, anchors: Path, axis: Path) -> dict:
    return dict(lab=EV.read_table(labels).set_index("job_id"), anc=EV.read_anchors(anchors), axis=EV.axis_channels(axis))


def inner_abs_errors(val_jobs: list, files: list, ctx: dict) -> np.ndarray:
    """Barrier AE of the A2 estimate of the mean of the networks in ``files`` (pred csv) for rows ``val_jobs``
    (transfer_x.py select)."""
    miss = [str(p) for p in files if not Path(p).is_file()]
    if miss:
        raise SystemExit(f"STOP: missing predictions {miss[:3]}")
    preds = [read_pred(p) for p in files]
    keys = set(preds[0])
    for q in preds[1:]:
        keys &= set(q)
    mean = {k: np.mean([q[k] for q in preds], axis=0) for k in keys}
    lab, anc, axis = ctx["lab"], ctx["anc"], ctx["axis"]
    out = []
    for job in val_jobs:
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[job, f"rxn_{v}"]
            key = (int(lab.at[job, "meta_rxn_id"]), int(j)) if not pd.isna(j) else None
            if key is None or key not in mean:
                raise SystemExit(f"STOP: no prediction for {job} anchor {v}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + mean[key])
        out.append(abs(float(np.mean(est, axis=0).sum()) - float(lab.at[job, "barrier"])))
    return np.array(out)


def position_class(ts_id: str) -> str:
    """'both m/p', 'one m/p' or 'neither m/p' from the two substituent tokens of a ts_id (CORE_sub1_sub2_...)."""
    parts = str(ts_id).split("_")
    pos = [p.split("-")[0] if "-" in p and p.split("-")[0] in ("o", "m", "p") else "direct" for p in parts[1:3]]
    k = sum(p in ("m", "p") for p in pos)
    return {2: "both m/p", 1: "one m/p", 0: "neither m/p"}[k]


# ------------------------------------------------------------------ statistics
def mae_draws(P: np.ndarray, y: np.ndarray, V: np.ndarray, Wr: np.ndarray) -> np.ndarray:
    ae = np.abs(V @ P - y)
    return (Wr * ae).sum(1) / Wr.sum(1)


def interval(d: np.ndarray) -> dict:
    q = np.quantile(d, [0.025, 0.05, 0.95, 0.975])
    return dict(lo95=float(q[0]), lo90=float(q[1]), hi90=float(q[2]), hi95=float(q[3]))


def p_two_sided(d: np.ndarray) -> float:
    return float(max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d)))


def verdict(D: float, p: float, alpha: float = 0.05) -> str:
    if p < alpha:
        return "better" if D < 0 else "worse"
    return "unclear"


def target_verdict(lo95: float, hi95: float, target: float) -> str:
    if hi95 <= target:
        return "reached"
    if lo95 > target:
        return "not reached"
    return "unclear"


def target_overall(verdicts: list) -> str:
    """All four must be reached (intersection-union); one 'not reached' decides 'not reached'."""
    if all(v == "reached" for v in verdicts):
        return "reached"
    if any(v == "not reached" for v in verdicts):
        return "not reached"
    return "unclear"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("labels", "anchors", "axis", "folds", "pred-sk", "pred", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--d1xk", type=Path, default=None, help="D1XK results/kfold/per_reaction.csv (KV-1)")
    ap.add_argument("--choice", type=Path, default=None, help="results/transfer/T_choice.json (reported)")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--conf-alpha", type=float, default=0.10)
    a = ap.parse_args()
    ctx = load_ctx(a.labels, a.anchors, a.axis)
    lab, anc, axis = ctx["lab"], ctx["anc"], ctx["axis"]
    F = pd.read_csv(a.folds, dtype={"job_id": str})
    ev = F[F.evaluated].merge(lab[["meta_rxn_id", "core", *TG]], left_on="job_id", right_index=True, how="left")
    if ev.meta_rxn_id.isna().any():
        raise SystemExit("STOP: evaluated rows missing from the labels file")
    ev = ev.sort_values(["fold", "job_id"]).reset_index(drop=True)
    ev["pos_class"] = [position_class(anc.at[j, "ts_id"]) if "ts_id" in anc.columns else "unknown" for j in ev.job_id]
    y = ev[list(TG)].to_numpy(float)
    stop = []
    P = {arm: np.full((n, len(ev), 4), np.nan) for arm, n in NETS.items()}
    for arm, n in NETS.items():
        for f in FOLDS:
            idx = np.flatnonzero((ev.fold == f).to_numpy())
            for m in range(n):
                path = {"lam0": a.pred_sk / "lam0" / f"seed{m}.csv", "K4": a.pred_sk / f"K4_{f}" / f"seed{m}.csv",
                        "F": a.pred / "F" / f"F_{f}" / f"seed{m}.csv"}[arm]
                try:
                    P[arm][m, idx, :] = estimate_rows(ev.iloc[idx], anc, axis, read_pred(path))
                except (KeyError, FileNotFoundError) as err:
                    stop.append(f"KV-2 {arm}_{f} seed{m}: {err}")
    kv1 = None
    if not stop and a.d1xk is not None and a.d1xk.is_file():
        old = pd.read_csv(a.d1xk, dtype={"job_id": str}).set_index("job_id").loc[ev.job_id]
        kv1 = {arm: float(np.abs(P[arm][:, :, 3].mean(0) - old[f"{arm}_est_barrier"].to_numpy()).max())
               for arm in ("lam0", "K4")}
        if max(kv1.values()) > TOL_KV1:
            stop.append(f"KV-1: estimates differ from D1XK per_reaction.csv: {kv1}")
    if stop:
        print("\n".join(stop))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.json").write_text(json.dumps(dict(stop=stop), indent=1))
        return 3
    P["K4_5"] = P["K4"][:5]
    rng = np.random.default_rng(a.seed)
    codes, cidx = np.unique(ev.core.to_numpy(str), return_inverse=True)
    nc = len(codes)
    Wr = rng.multinomial(nc, np.full(nc, 1 / nc), size=a.B).astype(float)[:, cidx]
    V = {10: rng.multinomial(10, np.full(10, 0.1), size=a.B) / 10, 5: rng.multinomial(5, np.full(5, 0.2), size=a.B) / 5}
    point = {arm: {t: float(np.abs(P[arm][:, :, k].mean(0) - y[:, k]).mean()) for k, t in enumerate(TG)} for arm in GROUP}
    draws = {arm: {t: mae_draws(P[arm][:, :, k], y[:, k], V[GROUP[arm]], Wr) for k, t in enumerate(TG)} for arm in GROUP}

    def compare(x, z):
        return {t: dict(D=point[x][t] - point[z][t], p=p_two_sided(draws[x][t] - draws[z][t]),
                        **interval(draws[x][t] - draws[z][t])) for t in TG}

    out = dict(spec="docs/specs/D1XT.md", settings=dict(B=a.B, seed=a.seed, conformal_alpha=a.conf_alpha,
                                                       target_frac=TARGET_FRAC),
               n_rows=int(len(ev)), n_cores=int(nc), checks=dict(KV1_max_diff=kv1), MAE=point,
               MAE_interval={arm: {t: interval(draws[arm][t]) for t in TG} for arm in GROUP})
    prim = compare("F", "K4_5")
    b = prim["barrier"]
    out["primary"] = dict(new="F", reference="K4_5", **b, verdict=verdict(b["D"], b["p"]),
                          channels={t: prim[t] for t in CH})
    out["F_vs_lam0"] = compare("F", "lam0")
    out["K4_5_vs_lam0"] = compare("K4_5", "lam0")
    targets = {t: TARGET_FRAC * point["K4"][t] for t in TG}
    out["target"] = {t: dict(T=targets[t], MAE_F=point["F"][t], lo95=out["MAE_interval"]["F"][t]["lo95"],
                             hi95=out["MAE_interval"]["F"][t]["hi95"],
                             verdict=target_verdict(out["MAE_interval"]["F"][t]["lo95"],
                                                    out["MAE_interval"]["F"][t]["hi95"], targets[t]),
                             ) for t in TG}
    out["target_overall"] = dict(rule="all of barrier, strain, inter, solv reached",
                                 verdict=target_overall([out["target"][t]["verdict"] for t in TG]))
    out["by_dipole"] = {}
    for dp in sorted(ev.dipole.unique()):
        msk = (ev.dipole == dp).to_numpy()
        cd, ci = np.unique(ev.core.to_numpy(str)[msk], return_inverse=True)
        Wd = rng.multinomial(len(cd), np.full(len(cd), 1 / len(cd)), size=a.B).astype(float)[:, ci]
        dx = mae_draws(P["F"][:, msk, 3], y[msk, 3], V[5], Wd)
        dz = mae_draws(P["K4_5"][:, msk, 3], y[msk, 3], V[5], Wd)
        mae = {arm: float(np.abs(P[arm][:, msk, 3].mean(0) - y[msk, 3]).mean()) for arm in GROUP}
        out["by_dipole"][dp] = dict(n=int(msk.sum()), n_cores=int(len(cd)), MAE=mae, D=mae["F"] - mae["K4_5"],
                                    **interval(dx - dz))
    out["by_position_class"] = {}
    for pc in sorted(ev.pos_class.unique()):
        msk = (ev.pos_class == pc).to_numpy()
        out["by_position_class"][pc] = dict(n=int(msk.sum()), MAE={arm: float(np.abs(P[arm][:, msk, 3].mean(0)
                                                                                      - y[msk, 3]).mean()) for arm in GROUP})
    out["single_network_MAE_barrier"] = {}
    for arm, n in NETS.items():
        v = [float(np.abs(P[arm][m, :, 3] - y[:, 3]).mean()) for m in range(n)]
        out["single_network_MAE_barrier"][arm] = dict(values=v, sd=float(np.std(v, ddof=1)))
    out["conformal_halfwidth_barrier"] = {arm: EV.conformal(np.abs(P[arm][:, :, 3].mean(0) - y[:, 3]), a.conf_alpha)
                                          for arm in GROUP}
    if a.choice is not None and a.choice.is_file():
        out["choice"] = json.loads(a.choice.read_text())
    tab = ev[["job_id", "dipole", "core", "fold", "pos_class"]].copy()
    for k, t in enumerate(TG):
        tab[f"y_{t}"] = y[:, k]
    for arm in GROUP:
        est = P[arm].mean(0)
        tab[f"{arm}_est_barrier"] = est[:, 3]
        for k, t in enumerate(TG):
            tab[f"{arm}_ae_{t}"] = np.abs(est[:, k] - y[:, k])
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "per_reaction.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(f"rows {out['n_rows']} cores {nc}")
    print("barrier MAE " + ", ".join(f"{k} {v['barrier']:.3f}" for k, v in point.items()))
    print(f"P F - K4_5 barrier {b['D']:+.4f} 95% [{b['lo95']:+.4f}, {b['hi95']:+.4f}] p {b['p']:.4f} -> {out['primary']['verdict']}")
    fl = out["F_vs_lam0"]["barrier"]
    print(f"F - lam0 barrier {fl['D']:+.4f} 95% [{fl['lo95']:+.4f}, {fl['hi95']:+.4f}]")
    print("target (" + str(TARGET_FRAC) + " x K4): " + "; ".join(
        f"{t} T {out['target'][t]['T']:.3f} MAE(F) {out['target'][t]['MAE_F']:.3f} "
        f"[{out['target'][t]['lo95']:.3f}, {out['target'][t]['hi95']:.3f}] {out['target'][t]['verdict']}" for t in TG))
    print(f"target overall (all four) -> {out['target_overall']['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
````

### `analysis/d1x/surrogate/test_transfer.py`

````python
#!/usr/bin/env python3
"""test_transfer.py - checks the parts of D1XT that need no GPU on made-up data whose answer is known (D1XT 1-3).

    python test_transfer.py WORKDIR        # reactot (pandas, pyarrow, scipy); prints ALL PASS at the end

T1 mixed_batches: the planned interior share is drawn exactly, D1 pairs without repeats, batches of <= 64.
T2 inner_set, choose_cell, choose_global: an inner fine-tune never holds the outer fold or the validation quarter;
   ties go to the lower (milder) cell.
T3 transfer_eval.py on made-up rows (2 dipoles x 4 cores, 4 folds): every network predicts the axis pair
   y^_rj = (label of r) - e_j + row error + network noise + small anchor error.
   case "better":  F row errors = 0.25 x K4 -> primary better, target (0.4 x MAE K4) reached for all four values.
   case "same":    F networks = K4 networks 0..4 exactly -> D = 0, unclear; target not reached.
   case "worse":   F row errors = 1.6 x K4 -> worse, target not reached.
   case "broken":  one pair missing from one F file -> KV-2 STOP (exit 3).
T4 inner_abs_errors = the A2 barrier error computed by hand.
T5 target_overall: reached only if all four are reached; one 'not reached' decides; else unclear.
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
import transfer_eval as TE  # noqa: E402
from transfer_x import FOLDS, choose_cell, choose_global, inner_set, mixed_batches  # noqa: E402

TERMS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")


def t1() -> bool:
    rng = np.random.default_rng(1)
    n_d, n_x, n_pick = 277182, 312, 8763
    ok = True
    for rho in (0.01, 0.05, 0.2):
        d_idx, x_idx = np.arange(n_d), np.arange(n_d, n_d + n_x)
        batches = list(mixed_batches(rng, d_idx, x_idx, n_pick, rho, 64))
        got = np.concatenate(batches)
        n_got_x = int((got >= n_d).sum())
        ok = ok and (len(got) == n_pick and n_got_x == round(rho * n_pick)
                     and len(np.unique(got[got < n_d])) == n_pick - n_got_x and got.max() < n_d + n_x
                     and all(len(b) <= 64 for b in batches))
        print(f"T1 rho {rho}: interior draws {n_got_x} (want {round(rho * n_pick)}), total {len(got)}")
    print(f"T1 -> {'PASS' if ok else 'FAIL'}")
    return ok


def t2() -> bool:
    ok = all(f not in inner_set(f, g) and g not in inner_set(f, g) and len(inner_set(f, g)) == 2
             for f in FOLDS for g in FOLDS if g != f)
    t = pd.DataFrame(dict(fold=["E1"] * 3 + ["E2"] * 3, c=[0, 1, 2, 0, 1, 2], mae=[2.0, 1.5, 1.5, 1.0, 1.2, 1.3]))
    pick = choose_cell(t).set_index("fold").c.to_dict()
    g = choose_global(pd.DataFrame(dict(c=[0, 3, 5, 7], mae=[1.9, 1.7, 1.7, 1.8])))
    ok = ok and pick == {"E1": 1, "E2": 0} and g == 3
    print(f"T2 inner sets exclude f and g; choice {pick} (want E1 1, E2 0); global {g} (want 3) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def build(work: Path, case: str, rng: np.random.Generator) -> None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    n = 96
    dip = np.where(np.arange(n) < 48, "azide", "nitrone")
    core = np.array([f"{d}/{'ABCD'[k % 4]}" for k, d in enumerate(dip)])
    fold = np.array(FOLDS)[np.arange(n) % 4]
    jobs = [f"TX{k:06d}" for k in range(n)]
    mids = 3000000 + np.arange(n)
    y = rng.normal([5.0, -20.0, 3.0], [3.0, 4.0, 1.5], size=(n, 3))
    pd.DataFrame(dict(job_id=jobs, meta_rxn_id=mids, core=core, strain=y[:, 0], inter=y[:, 1], solv=y[:, 2],
                      barrier=y.sum(1))).to_parquet(work / "labels.parquet", index=False)
    pd.DataFrame(dict(job_id=jobs, dipole=dip, fold=fold, eligible=True, evaluated=True)).to_csv(work / "folds.csv", index=False)
    xh, hy = 1000000 + np.arange(n), 2000000 + np.arange(n)
    pos = ["p-Me_m-Cl", "o-F_Br", "Br_I", "m-CN_p-OH"]
    pd.DataFrame(dict(job_id=jobs, ts_id=[f"AZ5-A_{pos[k % 4]}_r1_s1" for k in range(n)], rxn_XH=xh, rxn_HY=hy,
                      rxn_HH=1999999)).to_csv(work / "anchors.csv", index=False)
    ids = np.concatenate([xh, hy, [1999999]])
    ax = pd.DataFrame(rng.normal(0, 3, size=(len(ids), 9)), columns=TERMS)
    ax.insert(0, "rxn_id", ids)
    ax["barrier"] = ax[list(TERMS)].sum(axis=1)
    ax.to_csv(work / "axis.csv", index=False)
    e_ax = {int(r.rxn_id): np.array([r.d1 + r.d2, r.elst + r.pauli + r.oi + r.disp + r.ghost, r.cpcm + r.cds])
            for r in ax.itertuples()}
    pairs = pd.DataFrame(dict(i_rxn=np.repeat(mids, 2), j_rxn=np.column_stack([xh, hy]).ravel()))
    pairs.insert(0, "pair_id", np.arange(1, len(pairs) + 1))
    base = rng.normal(0, 1.0, size=(n, 3))
    f_scale = {"better": 0.25, "worse": 1.6, "same": 1.0, "broken": 0.5}[case]
    err = {"lam0": 1.3 * base, "K4": base, "F": f_scale * base}
    anchor_err = {int(j): rng.normal(0, 0.1, size=3) for j in ids}
    k4_noise = rng.normal(0, 0.05, size=(10, n, 3))
    est = {"lam0": np.zeros((5, n)), "K4": np.zeros((10, n))}

    def values(row_err, noise):
        return np.array([y[k] - e_ax[int(j)] + row_err[k] + noise[k] + anchor_err[int(j)]
                         for k, j in zip(np.repeat(np.arange(n), 2), pairs.j_rxn)])
    for arm, nets in (("lam0", 5), ("K4", 10), ("F", 5)):
        for m in range(nets):
            noise = k4_noise[m] if (arm == "K4" or (arm == "F" and case == "same")) else rng.normal(0, 0.05, size=(n, 3))
            vals = values(err["K4"] if (arm == "F" and case == "same") else err[arm], noise)
            p = pairs.copy()
            p["strain"], p["inter"], p["solv"] = vals[:, 0], vals[:, 1], vals[:, 2]
            p["barrier"] = vals.sum(1)
            if arm == "lam0":
                d = work / "pred_sk" / "lam0"
                d.mkdir(parents=True, exist_ok=True)
                p.to_csv(d / f"seed{m}.csv", index=False)
            for f in FOLDS:
                if arm == "lam0":
                    continue
                d = work / "pred_sk" / f"K4_{f}" if arm == "K4" else work / "pred" / "F" / f"F_{f}"
                d.mkdir(parents=True, exist_ok=True)
                q = p.drop(index=6) if (case == "broken" and arm == "F" and f == "T2" and m == 3) else p   # row 3 (T2), XH
                q.to_csv(d / f"seed{m}.csv", index=False)
            if arm in est:
                a2 = [np.mean([e_ax[int(xh[k])] + vals[2 * k], e_ax[int(hy[k])] + vals[2 * k + 1]], axis=0).sum()
                      for k in range(n)]
                est[arm][m] = a2
    pd.DataFrame(dict(job_id=jobs, K4_est_barrier=est["K4"].mean(0), lam0_est_barrier=est["lam0"].mean(0))) \
        .to_csv(work / "d1xk_per_reaction.csv", index=False)


def run(work: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "transfer_eval.py"), "--labels", str(work / "labels.parquet"),
                           "--anchors", str(work / "anchors.csv"), "--axis", str(work / "axis.csv"),
                           "--folds", str(work / "folds.csv"), "--pred-sk", str(work / "pred_sk"),
                           "--pred", str(work / "pred"), "--d1xk", str(work / "d1xk_per_reaction.csv"),
                           "--out", str(work / "out"), "--B", "4000"], capture_output=True, text=True)


def t3(root: Path) -> list:
    rng = np.random.default_rng(20261221)
    ok = []
    for case, want, want_t in (("better", "better", "reached"), ("same", "unclear", "not reached"),
                               ("worse", "worse", "not reached")):
        w = root / case
        build(w, case, rng)
        r = run(w)
        print(r.stdout, r.stderr[-2000:], sep="")
        if r.returncode != 0:
            print(f"T3 case {case}: exit {r.returncode} -> FAIL")
            ok.append(False)
            continue
        s = json.loads((w / "out" / "summary.json").read_text())
        got, got_t = s["primary"]["verdict"], s["target_overall"]["verdict"]
        t = pd.read_csv(w / "out" / "per_reaction.csv")
        same = all(abs(float(t[f"{a}_ae_barrier"].mean()) - s["MAE"][a]["barrier"]) < 1e-12
                   for a in ("lam0", "K4", "K4_5", "F"))
        T_ok = all(abs(s["target"][t]["T"] - 0.4 * s["MAE"]["K4"][t]) < 1e-12
                   for t in ("barrier", "strain", "inter", "solv"))
        inside = s["primary"]["lo95"] <= s["primary"]["D"] <= s["primary"]["hi95"]
        zero = case != "same" or (abs(s["primary"]["D"]) < 1e-12 and s["primary"]["p"] == 1.0)
        kv1 = s["checks"]["KV1_max_diff"]
        good = (got == want and got_t == want_t and same and T_ok and inside and zero
                and max(kv1.values()) <= 1e-9)
        print(f"T3 case {case}: verdict {got} (want {want}), target {got_t} (want {want_t}), MAE = direct {same}, "
              f"T = 0.4 x K4 {T_ok}, point inside 95% {inside}, D = 0 when same {zero}, KV-1 {kv1} -> "
              f"{'PASS' if good else 'FAIL'}")
        ok.append(good)
    w = root / "broken"
    build(w, "broken", rng)
    r = run(w)
    good = r.returncode == 3 and "KV-2 F_T2 seed3" in r.stdout
    print(f"T3 case broken: exit {r.returncode} (want 3), KV-2 F_T2 seed3 reported {'KV-2 F_T2 seed3' in r.stdout} -> "
          f"{'PASS' if good else 'FAIL'}")
    ok.append(good)
    return ok


def t4(root: Path) -> bool:
    w = root / "better"
    ctx = TE.load_ctx(w / "labels.parquet", w / "anchors.csv", w / "axis.csv")
    jobs = [f"TX{k:06d}" for k in range(0, 96, 4)]
    files = [w / "pred_sk" / "K4_E1" / f"seed{m}.csv" for m in (0, 1)]
    got = TE.inner_abs_errors(jobs, files, ctx)
    preds = [pd.read_csv(p).set_index(["i_rxn", "j_rxn"]) for p in files]
    want = []
    for job in jobs:
        mid = int(ctx["lab"].at[job, "meta_rxn_id"])
        e = []
        for v in ("XH", "HY"):
            j = int(ctx["anc"].at[job, f"rxn_{v}"])
            yh = np.mean([q.loc[(mid, j), ["strain", "inter", "solv"]].to_numpy(float) for q in preds], axis=0)
            e.append(ctx["axis"].loc[j, ["strain", "inter", "solv"]].to_numpy(float) + yh)
        want.append(abs(np.mean(e, axis=0).sum() - float(ctx["lab"].at[job, "barrier"])))
    pcs = {TE.position_class(s) for s in ("AZ5-A_p-Me_m-Cl_r1", "AZ5-A_o-F_Br_r1", "AZ5-A_Br_I_r1", "AZ5-A_m-CN_Br_r1")}
    ok = np.allclose(got, want, atol=1e-12, rtol=0) and pcs == {"both m/p", "neither m/p", "one m/p"}
    print(f"T4 inner_abs_errors = by hand ({len(got)} rows, max diff {np.abs(got - np.array(want)).max():.2g}); "
          f"position classes {sorted(pcs)} -> {'PASS' if ok else 'FAIL'}")
    return ok


def t5() -> bool:
    cases = [(["reached"] * 4, "reached"),
             (["reached", "reached", "reached", "unclear"], "unclear"),
             (["reached", "reached", "reached", "not reached"], "not reached"),
             (["unclear", "not reached", "reached", "reached"], "not reached"),
             (["unclear"] * 4, "unclear")]
    got = [TE.target_overall(v) for v, _ in cases]
    ok = got == [w for _, w in cases]
    print(f"T5 target_overall {got} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_test_transfer"
    ok = [t1(), t2()]
    ok += t3(root)
    ok.append(t4(root))
    ok.append(t5())
    print("ALL PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
````

### `analysis/d1x/surrogate/jobs/transfer.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1xt
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/surrogate/jobs/transfer.slurm — D1XT (docs/specs/D1XT.md): runs analysis/d1x/surrogate/transfer_x.py in
# the pairgnn env (the same environment block as jobs/kfold.slurm). select and the evaluation run in reactot via
# analysis/d1x/jobs/py.slurm instead (they import scipy through evaluate_d1x.py).
#   prep    (CPU): sbatch -p cpu1,cpu2 -J d1xt_prep analysis/d1x/surrogate/jobs/transfer.slurm prep
#   gate    (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xt_gate analysis/d1x/surrogate/jobs/transfer.slurm train --arm gate
#   Fsel, Fcv, F, TL (GPU): sbatch -p <gpu partition> --gres=gpu:1 --array=0-<n-1>%<k> -J d1xt_<arm> \
#                  analysis/d1x/surrogate/jobs/transfer.slurm train --arm <Fsel|Fcv|F|TL> --ntasks <n>  (task = SLURM_ARRAY_TASK_ID)
#   predict (GPU): sbatch -p <gpu partition> --gres=gpu:1 -J d1xt_pred analysis/d1x/surrogate/jobs/transfer.slurm predict
#   runs    (CPU): sbatch -p cpu1,cpu2 -J d1xt_runs analysis/d1x/surrogate/jobs/transfer.slurm runs
set -uo pipefail
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
export D1XK_SCRATCH=${D1XK_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold}
export D1XT_SCRATCH=${D1XT_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
gpu=$(command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[d1xt] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-} git=$(git -C "$WT" rev-parse --short HEAD) gpu=${gpu:-none} $(date '+%F %T')"
echo "=== transfer_x.py $*"
"$PY" "$WT/analysis/d1x/surrogate/transfer_x.py" "$@"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
````
