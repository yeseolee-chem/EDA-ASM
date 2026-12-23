# D1XEZ — E/Z형과 접근 방향을 맞춘 xTB 구조, 같은 것끼리의 NA, 다시 학습 — Claude Code 실행 지시서

> **상태: 사용자가 이 파일을 Claude Code에 건네야 시작된다. 이 파일은 이미 등록된 D1XEZ(D-39 `dde212e`, D-40 `a31e65f`)를 갈아끼운다.** 전체 점검에서 E/Z형 말고 오류가 두 가지 더 나왔기 때문이다(1절의 오류 2와 3). D-40에서 고친 것(OptTS 입력의 `modify_internal`)은 이 파일의 `ez_build.py`에 들어 있다.
>
> **누가 정했나.** 하는 일 세 가지(구조 다시 만들기, 같은 형끼리만 NA 계산, 다시 학습하며 접촉 연결 비교)는 사용자가 승인했다(2026-12-23 11:07 KST). A0의 숫자(2026-12-22 19:10 KST), H1의 주 판정을 E/Z형이 같은 행만으로 하는 것(2026-12-23 15:27 KST), **접근 방향도 같은 행만으로 하는 것(2026-12-23 16:05 KST)** 도 사용자가 정했다. **Claude의 제안은 네 가지다:** H3, 두 모델 가운데 고르는 규칙, A0·H3·단순 규칙에도 H1과 같은 행을 쓰는 것, 아조메타인 일라이드의 0점을 고치는 방법. 빼거나 바꾸려면 건네기 전에 고친다. commit한 뒤에는 바꾸지 않는다.
>
> **`D1XV2P.md` 초안은 쓰지 않는다.** 105행의 예측과 채점은 이 지시서가 대신한다.

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**. 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XEZ.md`로 commit한다.
**새 코드와 결과:** `analysis/d1x/ez/`, `analysis/d1x/ez/results/`
**scratch:** `$SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez` (새로 만든다. 이전 등록으로 만든 것이 있으면 4절에서 옮겨 둔다)
**읽기만 하는 것 (수정·삭제 금지):** 지금 도는 D1XV2의 코드·등록 파일·scratch(`analysis/d1x/v2/`, `/gpfs/tmp_cpu2/yeseo1ee/d1x_v2`), `/gpfs/tmp_cpu2/yeseo1ee/g2r`, `/gpfs/tmp_cpu2/yeseo1ee/d1x`의 기존 폴더(`g2`, `kfold`, `transfer` 등)와 그 안의 pairgnn-share clone, `analysis/deploy/`와 `analysis/d1x/`의 기존 코드. `DECISIONS.md`에 한 행을 더하는 것과 `REPORT_D1XV2.md`에 한 줄을 적는 것(6절)만 예외다.

| 차례 | 단계 | 언제 |
|---|---|---|
| 1차 | 0 점검과 이전 등록 치우기 → 1 **등록 commit(바로 push)** → 2 잡 제출 → 세션 끝 | 받은 날 바로 |
| 2차 | 3 모델 비교와 예측 commit → 멈춤 | 학습 잡이 끝난 뒤 |
| 3차 | 4 H1 판정과 채점 commit → 5 마지막 재학습 → 6 보고 commit → 멈춤 | D1XV2의 단계 5 commit 뒤 |

- 단계 0과 1은 **D1XV2의 라벨이 나오기 전(12월 26–28일 예상)에** 끝나야 뜻이 있다.
- 8절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 한다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고 python은 돌리지 않는다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. **사용자의 다른 잡, 특히 D1XV2의 `d1v2w`와 `d1v2_cyc`는 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.
- **라벨 값을 미리 보지 않는다.** 단계 4 전에는 `$X2`(`/gpfs/tmp_cpu2/yeseo1ee/d1x_v2`) 안의 계산 결과와 `analysis/d1x/v2/results/`의 라벨·판정 파일을 열지 않는다.

---

## 1. 무엇을, 왜

D1의 8,591행과 v1의 269행을 모두 점검했다. 원자 연결, 위치선택성, 생성물의 입체, 채널의 합, 알켄 쪽 기준 에너지에는 오류가 없었다. 고칠 것은 아래 세 가지다.

**오류 1. E/Z형이 섞여 있다.** 나이트론, 아조메타인 일라이드, 카보닐 일라이드의 치환기는 E와 Z 두 자리에 올 수 있고, 두 형은 전이상태와 장벽이 다르다. 그런데 두 형에서 나오는 생성물은 같다. 지금까지의 입체 검사(`stereo_check.py`)는 생성물만 비교하므로 형이 바뀐 것을 잡지 못했다.

- D1: 모델 입력(xTB 전이상태)의 형이 DFT 라벨과 다른 행이 **656행**이다(아조메타인 225, 카보닐 190, 나이트론 241. 형이 있는 행은 모두 3,954행이고 한 행은 읽히지 않는다). RDKit의 E/Z 표시와도 예외 없이 일치한다. DFT 전이상태를 xTB로 다시 풀면 형이 그대로 유지되므로, xTB의 오차가 아니라 다른 형을 계산한 것이다.
- rel2의 교차검증에서 형이 맞는 짝의 장벽 MAE는 0.83, 어긋난 짝은 1.33 kcal/mol이다.
- v1: 기준값 세 개가 다 있는 166행 가운데 **17행**은 (X,Y)와 (X,H) 라벨의 형이 다르다.

**오류 2. 접근 방향(endo/exo)이 섞여 있다.** 위의 세 쌍극자는 굽어 있어서, 전이상태에서 가운데 원자가 알켄의 치환기(골격 A, AppZ)나 고리(B, Bp) 쪽으로 접히거나(over) 반대쪽으로 접힌다(away). 쌍극자에 치환기가 있으면 형과 생성물이 방향을 정한다. **치환기가 없으면 두 방향의 생성물이 같아서** 형 검사로도 보이지 않는다.

- D1: 쌍극자에 치환기가 없고 방향이 있는 708행 가운데 **193행**(나이트론 151, 아조메타인 33, 카보닐 9)의 xTB 입력이 DFT 라벨과 반대 방향이다. 무거운 원자 RMSD의 중앙값은 방향이 같은 행 0.15 Å, 다른 행 0.87 Å이다.
- 이 행들의 장벽 오차는 2.02, 방향이 맞는 행은 1.37 kcal/mol이다. 모든 짝의 장벽 MAE 0.904는 형이 어긋난 짝을 빼면 0.866, 방향이 어긋난 짝까지 빼면 0.806이다.
- NA: (H,Y)와 (H,H) 라벨이 (X,Y)와 다른 방향일 수 있다. 골격 B에서 두 방향의 장벽 차이는 묶음 평균으로 1.1–3.9 kcal/mol이고, 이 차이가 NA에 끼어든다. 문헌에서도 고리형 나이트론은 endo, 고리형 아조메타인 일라이드는 exo 쪽 전이상태가 유리하다고 보고되어 있다(Cai 2026, 초록만 읽음).

**오류 3. 아조메타인 일라이드의 0점이 두 가지다.** 라벨의 장벽은 반응물에서부터 잰 값이다. 기준 반응물을 고르는 규칙(`make_reference.py`. Stuyver 2023의 절차를 옮긴 것)은 쌍극자의 결합을 xTB로 돌려 보아 돌 수 있다고 판정하면(장벽 2–20 kcal/mol) 더 안정한 반응물을, 아니면 전이상태와 같은 형의 반응물을 쓴다. 그래서 t형 920행 가운데 **216행**(전자를 끄는 치환기에 몰려 있다)은 다른 형의 반응물에서 잰 값이고, strain과 장벽이 평균 2.3 kcal/mol 높다. inter와 solv는 그대로다. 같은 분자 안에서도 두 0점이 섞여 있다. 나이트론과 카보닐 일라이드에는 이런 행이 없다.

- **208행**은 자기 형의 반응물 에너지가 이미 계산되어 있어 새 계산 없이 고친다. 나머지 **8행**(NO2와 CF3이 직접 붙은 것)은 그 값이 없어 학습에서 뺀다.

형이 섞인 NA에는 0점의 차이도 끼어든다. 장벽은 그 형 자신의 반응물에서부터 잰 값인데, 나이트론에서는 E형 반응물이 Z형보다 평균 4.2 kcal/mol 높다(v1 라벨의 쌍극자 13개, 1.5–8.9). **형과 접근 방향은 어떤 반응인지를 정하는 정보이고 라벨값이 아니다.** 그래서 이것을 맞추는 것은 라벨을 입력에 넣는 것이 아니다. 나중에 표를 채울 때는 가능한 형과 방향의 xTB 구조를 모두 만들어 각각 예측한다. **두 형의 장벽을 견줄 때는 먼저 반응물의 에너지 차이를 더해 한 기준으로 옮기고**, 그다음에 낮은 쪽을 고른다(다음 지시서). 이렇게 견줄 수 있는 것은 두 형이 반응보다 빨리 바뀔 때이다. 나이트론의 E/Z 전환 장벽은 계산값으로 25.8–29.9 kcal/mol이라(Roca-López 2014, 초록만 읽음) 상온에서는 느리지만 110 °C에서는 반감기가 1분 안쪽에서 약 3시간 사이로 어림되어(이 값을 자유에너지로 보고 Eyring 식으로 계산), 바뀔 수 있다. 접근 방향은 같은 반응물에서 갈라지므로 0점이 같고, 그대로 견줄 수 있다.

**하는 일**

1. **구조.** 형이나 접근 방향이 다른 D1 행, 형이 다른 v1 행과 새 105행의 xTB 전이상태를 맞게 다시 만든다.
2. **0점.** 아조메타인 일라이드의 strain과 장벽을 모두 자기 형의 반응물에서 잰 값으로 바꾼다. 표의 숫자만 바꾸고 원래 라벨 파일은 고치지 않는다.
3. **NA.** 형과 접근 방향이 모두 같은 행에서만 NA를 판정에 쓴다. 새 105행에도 같은 규칙을 **라벨을 열기 전에** 등록한다. D1XV2가 등록한 주 판정(H1)도 이 규칙에 맞게 고쳐 등록한다.
4. **다시 학습.** D1 학습부터 다시 하고, 두 반응물 사이의 접촉 연결이 없는 모델과 있는 모델을 같은 조건으로 비교한다. 105행을 시험으로 쓴 뒤 그 행까지 넣어 한 번 더 학습한다.

**하지 않는 것.** 새 DFT 계산, 표 채우기, 채널 추가(채널은 strain, inter, solv 셋뿐이다), 층 수나 폭의 재탐색. 논문에 실은 D1 5묶음 교차검증 표도 여기서 다시 내지 않는다. 입력이 바뀌면 그 숫자도 바뀌므로 pairgnn-share의 절차로 따로 다시 내야 한다.

## 2. 이름과 경로

| 이름 | 값 |
|---|---|
| `$SE`, `$SE/run` | `/gpfs/tmp_cpu2/yeseo1ee/d1x/ez`, 그 안의 xTB 계산 폴더 |
| `$P`, `$R` | `$WT/analysis/d1x/ez`, `$P/results` |
| 등록 파일 | `$P/prereg_d1xez.json`(숫자와 sha256), `$P/PREREG_D1XEZ.md`(같은 내용의 글. **D1XV2 등록의 수정**이 끝에 있다) |
| `$P/ez_graft.py`, `$P/ez_build.py` | 원하는 형이나 방향의 xTB 전이상태 만들기 |
| `$P/ez_side.py` | 전이상태의 좌표에서 접근 방향(`over`, `away`)을 재기 |
| `$P/d1_fix.csv` | D1 행의 DFT 접근 방향(`side`)과 0점 고침값(`zero_shift`, kcal/mol. `drop`은 빼는 행) |
| `$P/ez_run.py` | `check`, `selftest`, `prep`, `scan`(모든 행의 형과 방향 검사), `status`, `gate`, `h1`(H1 판정), `score`(H1 판정과 모델 채점) |
| `$P/ez_model.py` | `folders`(토큰과 학습 폴더), `first`(학습, 비교, 105행 예측), `last`(마지막 재학습) |
| `$P/jobs/build.slurm` | CPU 잡 하나: 등록 확인부터 학습 폴더까지. 끝나면 학습 잡을 스스로 낸다 (이름 `d1ez_build`) |
| `$P/jobs/train.slurm` | GPU 잡: `first` 또는 `last` (이름 `d1ez_train`) |
| `$P/expected_d1.txt` | 다시 만들 D1 850행의 번호(형 656, 읽히지 않음 1, 방향 193). 클러스터의 검사 결과와 견준다 |

모든 명령은 아래를 먼저 실행한 셸에서 낸다.

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x X2=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2 SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez
cd $WT
```

## 3. 방법과 판정 기준

**맞는 형과 방향.** D1 행은 그 행의 DFT 라벨의 형(가족 이름의 네 번째 칸), v1 행은 DFT 라벨의 형, 새 105행은 **(X,H) 기준 라벨의 형**이다. 105행의 라벨은 읽지 않는다. 쌍극자에 치환기가 없는 D1 행은 형 대신 DFT 전이상태의 접근 방향에 맞춘다. 쌍극자에 치환기가 있는 행은 형과 생성물이 맞으면 방향도 맞는다(D1의 형이 맞는 1,947행에서 예외 없음).

**방향 재기 (`ez_side.py`).** 새 결합을 만드는 네 원자의 평면에서 쌍극자의 가운데 원자가 어느 쪽으로 나왔는지, 알켄의 치환기(또는 고리)가 어느 쪽에 있는지를 재서 같은 쪽이면 `over`, 아니면 `away`이다. 결합은 원자 사이 거리가 공유 반지름 합(Cordero 2008)의 1.25배보다 짧은 것이다. RDKit으로 따로 짠 코드와 D1의 DFT와 xTB 전이상태 2,929행씩에서 모두 같은 답이 나왔다. 알카인(C, Cp, D, Dp)과 양쪽에 치환기가 있는 알켄(Ap, AppE)에는 이 방향이 없다.

**0점 고치기.** 아조메타인 일라이드의 t형 행에서 `고친 장벽 = 라벨의 장벽 − [E(자기 형의 반응물) − E(라벨이 쓴 반응물)]`이고 strain도 같다. 예를 들어 p-CO2Me 행은 1.98을 뺀다. E(자기 형의 반응물)은 치환기마다 하나이며(`prereg_d1xez.json`의 `own_form_reference_eh`, 22개) 같은 형의 반응물을 쓴 지금 라벨, 이전 라벨 파일, 기준 계산에 저장된 값의 순서로 가져왔다. 출처가 둘 이상인 치환기 12개 가운데 9개는 고침값이 서로 0.12 kcal/mol 안에서 같았다. m-Ts(0.7), o-Ac(1.3), o-NO2(4.1)는 출처에 따라 달랐고 지금 라벨의 값을 썼다. 이 세 치환기의 7행은 고침값이 덜 확실하다고 보고서에 적는다. v1과 새 105행에도 같은 계산을 한다.

**구조 만들기 (`ez_build.py`).** autodE(Young 2021)에는 형이나 방향을 지정하는 입력이 없다. 그래서 이미 있는 맞는 xTB 전이상태에서 출발한다.

1. 쌍극자와 골격이 같고 형(또는 방향)이 맞는 D1 전이상태를 공통 원자가 많은 순서로 3개 고른다. 없으면 골격의 치환 모양만 다른 것(A, Ap, AppE, AppZ)에서 고른다.
2. 거기에 이 행의 치환기를 옮겨 붙인다. 형, 방향, 생성물의 입체가 다른 것은 버린다.
3. 생기는 두 결합의 길이를 이 행의 이전 xTB 전이상태 값에 묶고 GFN2-xTB로 나머지를 푼다.
4. 에너지가 낮은 두 개에서 ORCA OptTS(D1G2와 같은 설정)를 한다. 통과한 것이 없으면 여섯 개까지, 그래도 없으면 본뜬 전이상태의 결합 길이에 묶고 한 번 더 한다.
5. D1G2와 같은 검사에 "형(또는 방향)이 맞는가"를 더해 통과한 것 가운데 가장 낮은 것을 쓴다. 그 뒤(입체 검사, 기준 구조, 특징, 토큰)는 D1XG2와 같은 길이다.

방향을 바꾸는 방법은 방향이 틀린 D1 행 42개(나이트론 23, 아조메타인 일라이드 12, 카보닐 일라이드 7)에 해 보았고, 41개가 맞는 방향의 전이상태로 끝났다(골격 B의 아조메타인 일라이드 한 행은 후보 12개가 모두 검사에서 떨어졌다). 출발 구조를 고르고 치환기를 붙이는 부분은 이 지시서의 코드 그대로이고, 안장점 찾기만 ORCA 대신 Sella로 했다.

형을 바꾸는 방법은 84행(형이 다른 60행, 형이 맞는 24행)에 해 보았고 모두 성공했다. 맞는 24행에서는 원래 전이상태로 돌아갔다(생기는 결합 길이 차이의 중앙값 0.002 Å). ORCA 대신 다른 최적화 프로그램(Sella)으로 한 시험이므로, 실제 ORCA에서의 성공률은 이 잡에서 처음 나온다. 그 뒤 이 지시서의 스크립트로 어려운 행만 골라 한 시험에서는 카보닐 일라이드가 실패했다(골격 Dp의 D1 3행과, 일부러 반대 형으로 만들게 한 골격 A의 v1 2행. 뒤의 두 행은 허수 진동수가 검사 기준보다 약했다). **실패한 행은 학습에서 뺀다.** 틀린 형이나 방향의 옛 구조로 되돌리지 않는다.

**두 모델.**

- `plain`: rel2의 PairGNN 그대로. 메시지는 결합한 원자 사이와 생기는 두 결합에서만 오간다.
- `contact`: 같은 망에 **두 반응물 사이에서 결합하지 않았고 4 Å 안에 있는 원자쌍**의 메시지를 더한다. 4 Å은 모델이 이미 쓰는 거리 함수의 끝(`RBF_MAX_ANGSTROM`)이라 새로 고른 숫자가 아니다. 이 메시지의 가중치는 따로 둔다(매개변수 264,196개에서 376,324개).

접촉을 넣는 근거: 두 분자 사이의 상호작용을 따로 계산하는 층을 넣자 수율 예측의 오차가 크게 줄었고(Li 2023), 공간 배치가 중요한 자료에서는 가까운 원자끼리 모두 이은 3차원 모델이 결합만 보는 모델보다 장벽을 훨씬 잘 맞혔다(van Gerwen 2024). 우리 v1에서 접촉 에너지로 보정해 본 시험에서는 inter가 1.63에서 1.42로 나아졌지만 장벽은 1.53에서 1.55로 그대로였다. 그래서 효과를 장담하지 않고 비교한다.

**학습 (두 모델에 똑같이).** 망 m = 0–4를 고친 D1로 처음부터 학습한다(6층 × 64, 97 epoch, seed 20261019 + m: rel2의 최종 설정). 이어서 D1 + 내부 행으로 20 epoch 더 학습한다(학습률 1e-4, 내부 짝 20 %: D1XT에서 네 묶음 모두가 고른 값). 시험은 D1XK와 같은 4묶음(E1, E2, T1, T2)이다.

**추정값.** ê_c = ½ Σ_j [E_c(j) + ŷ_c(r − j)], j = (X,H), (H,Y). E_c(j)는 0점을 고친 D1 라벨, ŷ_c(r − j)는 망이 낸 두 반응의 차이다. 망 5개의 평균을 쓰고 장벽은 세 채널의 합이다. NA는 여기서 E(X,H) + E(H,Y) − E(H,H)를 뺀 값이다(Kramer 2015).

**등록하는 규칙 (단계 1의 commit. 그 뒤에는 바꾸지 않는다)**

| 이름 | 규칙 | v1에서의 값 |
|---|---|---|
| **같은 형 규칙** (사용자 승인) | (X,Y)와 (X,H)의 DFT 라벨이 다른 형이면 그 행은 학습과 채점에서 뺀다 | 라벨이 있는 269행 중 30행, 학습에 쓰던 229행 중 26행, 채점하던 166행 중 17행이 빠진다 |
| **같은 방향 규칙** (H1은 사용자 결정, A0·H3·단순 규칙은 Claude의 제안) | NA에 들어가는 라벨 (X,Y), (X,H), (H,Y), (H,H) 가운데 방향이 있는 것이 모두 같은 쪽이 아니면 H1, A0, H3, 단순 규칙에서 뺀다. **학습에는 넣는다.** 입력 구조가 그 방향을 보여 주고, 견주는 두 라벨의 0점이 같기 때문이다 | 채점하던 166행 → 같은 형 149행 → 방향까지 같은 110행 |
| **H1의 주 판정** (D1XV2 등록의 수정, 사용자 결정 2026-12-23 15:27과 16:05 KST) | 새 행 가운데 형과 방향이 모두 같은 행만으로 가까운 쪽 − 먼 쪽을 판정한다. 형도 방향도 없는 행(아자이드와 니트릴 옥사이드는 모두)은 언제나 넣는다. 형만 같은 행의 값과 모든 행의 값을 나란히 적는다 | 주 판정 59행에서 −4.53 [−5.58, −3.25], 형만 같은 80행에서 −4.92 [−6.01, −3.86], 모든 행 94행에서 −5.14 [−6.47, −3.41]. 셋 다 확인 |
| **모델 고르기** (비교는 사용자 승인, 규칙은 Claude의 제안) | 4묶음 시험의 장벽 MAE가 낮은 쪽을 TL로 쓴다. 같으면 `plain` | 해 보아야 안다 |
| **A0** (주 지표, 숫자는 사용자 승인) | TL의 예측 장벽 NA ≤ −4이면 "깨짐", > −1이면 "깨지지 않음", 그 사이는 "보류". DFT NA ≤ −2이면 실제로 깨진 것이다. 보류를 뺀 판정의 **90 % 이상**이 DFT와 같으면 통과 | 110행에서 이전 망으로 69/72 = 0.96 [0.92, 1.00] |
| **H3** (Claude의 제안) | TL의 장벽 NA MAE − 단순 규칙의 장벽 NA MAE. 95 % 구간 [L, U]에서 U < 0이면 확인, L > 0이면 반대, 그 밖(core 5개 미만 포함)은 불분명 | 110행에서 이전 망 1.24와 단순 규칙 1.25, 차이 0.00 [−0.23, 0.29] |

- 단순 규칙(형과 방향이 모두 같은 110행에서 고정): 가까운 쪽 NA = −4.908 − 0.031·dX − 0.104·dY, 먼 쪽 NA = −0.152 − 0.031·dX − 0.104·dY. dX = E(X,H) − E(H,H), dY = E(H,Y) − E(H,H).
- 구간은 core(쌍극자 × 골격)를 통째로 복원 추출하는 bootstrap(10,000회, seed 20261222; Field & Welsh 2007)이고 D1XV2와 같은 코드다.
- **A0과 H3을 채점하는 행:** D1XV2의 판정에 쓰인 행(ok이고 두 표시가 없음) 가운데 형과 방향이 모두 같고 토큰이 있는 행 전부. 보충하지 않는다. 약 56행, 보류를 뺀 판정은 약 36개로 본다(v1 비율로 어림한 값).
- **H3의 한계.** 섞인 행을 빼면 v1에서 이전 망의 오차가 단순 규칙과 같다(차이 0.00). 고친 구조로 다시 학습해서 나아지는지는 이 지시서에서 처음 알게 된다. 새 행에서도 "불분명"이 가장 나오기 쉽고, 그때 TL이 단순 규칙과 같다고도, 낫다고도 쓰지 않는다.
- **H1에서 바뀌는 것은 "어느 행을 쓰는가"와 아조메타인 일라이드의 0점이다.** 장벽 NA의 식, core 안의 가중 평균, bootstrap(10,000회, seed 20261222), 판정 기준(U < 0 확인, L > 0 반대, 그 밖과 core 5개 미만은 불분명), 빼는 행의 기준은 D1XV2 그대로이고, 계산도 등록된 `v2_judge.py`의 함수로 한다.
  - 까닭: 두 형의 장벽은 0점이 다르고 두 방향은 전이상태가 다르므로(1절), 섞인 행의 NA에는 두 치환기가 서로 주는 영향이 아닌 것이 들어간다. 0점 고치기가 NA를 바꾸는 것은 (X,Y)와 (X,H)의 0점이 서로 다를 때뿐이다.
  - 처음 등록한 모든 행의 값과 판정, 형만 같은 행의 값, 뺀 행의 수(까닭별로, 쌍극자와 쪽마다)를 언제나 나란히 적는다. 판정이 다르면 다르다고 쓴다.
  - 새 행의 방향은 DFT 전이상태의 좌표(`geometries_d1x.tar.gz`)에서 잰다. 예측을 보고 행을 고르지 않는다.
  - 등록을 고쳐도 자료를 보기 전이고 고친 내용을 적어 두면 검정의 뜻은 줄지 않는다(Nosek 2018). 그래서 이 수정의 commit은 라벨보다 먼저여야 한다.
  - **D1XV2의 파일은 고치지 않는다.** 도는 잡이 매시간 그 파일들의 sha256을 확인하고, 다르면 멈춘다. 수정은 이 지시서의 등록 파일에만 있다.
  - v1의 비율로 어림하면 105행 가운데 약 59행(52–65)이 남고, 두 쪽이 다 있는 core는 8–9개다. 새 행의 형은 아직 정해지지 않았으므로 실제 수는 다를 수 있다.
- 기준과 예측을 라벨보다 먼저 고정하는 까닭은 결과를 보고 고른 것이 아님을 보이기 위해서다(Kriegeskorte 2009).
- 보고만 하는 것: 이전 TL, rel2, K1_all(D-38에서 등록한 망 15개)과 새 D1 망의 같은 값, 채널별·쪽별 MAE. 채널의 목표 오차(strain 1.0, inter 0.75, solv 0.5, 장벽 1.0)는 **사용자가 아직 확인하지 않은 제안**이므로 "확인 전"이라고 쓴다.
- 105행은 "처음 보는 방향"의 시험이고 "처음 보는 반응물"의 시험이 아니다. 반대 방향 짝 대부분이 TL의 학습에 들어 있다. 그 수를 보고서에 적는다.

## 4. 단계 0–1: 점검, 이전 등록 치우기, 등록 commit

**단계 0 (점검)**

1. `git fetch origin d1x && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x이고 추적 파일 변경이 없으며 `git merge-base --is-ancestor 234f4e5 HEAD`(D1XV2의 등록 commit)가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다. 표에 D-39(D1XEZ)와 D-40(D1XEZ의 `modify_internal`)이 있어야 하고, D1XEZ의 행은 그 둘뿐이어야 한다. **이 지시서의 결정 번호는 D-(N+1)이다.** 다르면 STOP. "D1XV2P"가 있거나 `analysis/d1x/v2/predict`가 있어도 STOP.
3. **이전 등록으로 낸 잡과 결과를 치운다.** 그 잡들은 두 오류를 고치지 않은 입력으로 돈다.

```bash
squeue -h -u $USER -o '%i %j %T' | grep ' d1ez_'
ls -d $SE
```

   - `d1ez_`로 시작하는 잡이 있으면 그 잡 번호만 `scancel`한다(이 지시서가 대신하는 잡이다). 이름이 다른 잡은 하나도 취소하지 않는다.
   - `$SE`가 있으면 지우지 말고 `mv $SE ${SE}_D39`로 옮긴다. 그 안의 결과는 쓰지 않는다. `${SE}_D39`가 이미 있으면 STOP.
   - 이전 등록의 결과가 이미 commit되어 있으면(`D1XEZ 2:`나 `D1XEZ 3:` commit) STOP.
4. **라벨이 아직 없는지 본다.** 아래 두 파일 모두 없다고 나와야 한다. 하나라도 있으면 STOP. "미리 등록했다"고 쓸 수 없게 된 것이므로 어떻게 할지는 사용자가 정한다.

```bash
ls analysis/d1x/v2/results/labels_d1x_3ch.parquet $X2/work/M/post_submitted
```

**단계 1 (등록 commit)**

1. 이 파일을 `docs/specs/D1XEZ.md`에 덮어쓴다. 이전 파일은 git 기록에 남으므로 따로 옮겨 두지 않는다. 11절의 파일은 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 모두 OK가 아니면 STOP.

```bash
git rm -r -q analysis/d1x/ez && rm -rf analysis/d1x/ez
mkdir -p analysis/d1x/ez/jobs
awk -v q='````' '/^### `analysis\/d1x\/ez\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XEZ.md
sha256sum -c analysis/d1x/ez/SHA256SUMS
```

2. D-39와 D-40의 행은 그대로 두고, 9절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XEZ 1c: D-<n> replaces D-39 and D-40, H1 on rows of one E/Z form and one side, zero of azomethine ylides, registered before the v2 labels` → **바로 push.** 이 commit이 등록이고, D1XV2 등록의 수정이다. 넣을 것은 `docs/specs/D1XEZ.md`, `analysis/d1x/ez/`, `DECISIONS.md`뿐이다.
4. push한 시각과 commit 번호를 사용자에게 알린다. **이 push가 끝나기 전에는 5절로 가지 않는다.** 두 잡은 등록 파일이 HEAD에 있고 적힌 sha256이 모두 맞을 때만 돈다(아니면 exit 3).

## 5. 단계 2–3: 잡 제출, 비교와 예측 commit

**단계 2 (제출)**

1. **빈자리를 센다.** 지금 도는 D1XV2는 평소 18개(도는 worker 10, 이어받을 worker 7, 다음 cycle 1)를 걸어 두고, cycle이 도는 몇 분 동안은 19개가 된다. cycle은 매시간 스스로 다시 예약된다. 자리가 없으면 예약에 실패해 D1XV2가 멈춘다. 그래서 이 지시서는 **잡을 한 번에 하나만** 내고, 아래 값이 **18 이하일 때만** 낸다.

```bash
squeue -h -u $USER -r | wc -l
```

   19 이상이면 몇 분 뒤 한 번 더 센다. 그래도 19 이상이면 내지 않고 보고한다.

2. 제출한다.

```bash
mkdir -p $SE/logs
sbatch --parsable -p cpu1,cpu2 --exclude=n116 analysis/d1x/ez/jobs/build.slurm
```

3. 사용자에게 잡 번호를 알리고 **세션을 끝낸다.** MaxJobs 10이 모두 worker로 차 있으면 worker 하나가 48시간 한도에 닿아 끝날 때(이르면 12월 24일 오전) 시작한다. 그동안 worker 한 자리를 빌려 쓰므로 D1XV2는 그만큼 늦어질 수 있다.

`d1ez_build`가 하는 일(순서대로): 등록 확인 → v1로 채점 코드 확인 → 목록과 이전 망의 sha256 확인 → 새 105행의 autodE → **모든 행의 형과 방향 검사** → 다른 행 다시 만들기 → 특징 → 토큰 → 게이트 → 고친 학습 폴더(0점을 고친 라벨) → `d1ez_train first` 제출(곧 끝날 자기 자신을 빼고 18개 이하일 때). 어느 단계든 어긋나면 `STOP:` 줄을 쓰고 끝난다.

- 검사가 찾은 D1 행이 `expected_d1.txt`와 5개 넘게 다르면 STOP한다. `other`가 849행(형 656, 방향 193), `not read`가 1행 나와야 한다. 이 850행을 모두 다시 만든다.
- v1 행의 xTB 구조는 클러스터에만 있어서 지금까지 검사하지 못했다. D1과 비슷하다면 형이 있는 행의 15 % 안팎이 나온다.
- autodE가 실패한 새 행은 예측 없이 남긴다.

비용은 약 440 core-h로 본다(105행 약 115, 다시 만드는 약 880행 290–360). 48코어 노드 하나에서 10시간 안팎이다. 학습 잡은 A10에서 약 9시간이다(rel2 망 하나 1,322초에서 어림, `contact`는 1.5배로 봄).

노드 고장이나 시간 한도로 끊겼으면 1번을 다시 확인하고 같은 명령으로 낸다. 끝난 행과 망은 다시 하지 않는다. 같은 이유로 두 번 끊기면 STOP.

**단계 3 (commit)**. 사용자가 이어서 하라고 했을 때 한다. D1XV2의 단계 5가 끝나 있어도 **이 단계를 먼저 한다.**

1. `ls -t $SE/logs/d1ez_*.out | head -4 | xargs tail -n 25`. 마지막 줄이 `BUILD OK`와 `TRAIN OK first`여야 한다. `BUILD OK` 뒤에 학습 잡이 제출되지 않았다고 적혀 있으면 빈자리를 센 뒤 직접 낸다.

```bash
sbatch --parsable -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/ez/jobs/train.slurm first
```

2. 로그와 `M_compare.json`에서 옮겨 적는다.
   - 형과 방향 검사 표(D1, v1, 새 행), 다시 만든 수와 실패한 수, 0점을 고친 수(`M_folders.json`의 `n_zero_repaired` = 208)와 뺀 D1 행(`dropped`: 실패한 행 + 0점을 모르는 8행).
   - 같은 v1 행에서의 채널별 MAE: 이전(`before` = D1XT의 F) → 구조를 고친 뒤(`plain`) → 접촉 연결을 더한 뒤(`contact`). 차이와 95 % 구간. 고른 모델.
   - 새 행의 예측 수(쪽별), 깨짐·보류·깨지지 않음 수, 재현 차이의 최댓값, `v2 labels exist` 값.
3. commit `D1XEZ 2: corrected structures, plain against contact, predictions (<n> rows, labels not opened)` → push. `$R` 전부를 넣는다.
4. `P_report.json`의 `v2_labels_exist`가 true면 그 사실을 commit 메시지와 보고서에 적는다. 잡은 그 파일을 열지 않고, 기준의 등록(단계 1)은 그대로 유효하다.
5. 사용자에게 2번의 표를 보여 주고 멈춘다. `before`와 `plain`의 차이는 구조를 고친 효과, 0점을 고친 효과, 형이 다른 행을 학습에서 뺀 효과를 합친 값이라고 적는다.

## 6. 단계 4: H1 판정과 채점

D1XV2의 단계 5가 끝나고(`POST OK`) `D1XV2 3: ...` commit이 push된 뒤에만 한다. 단계 3의 commit이 없으면 먼저 한다.

**D1XV2가 찍는 "주 판정" 줄은 모든 행의 값이다.** `v2_judge.py`는 고치지 않으므로 단계 5의 화면과 `V_verdict.json`에는 처음 등록한 판정이 나온다. 이 지시서의 등록 뒤에는 그 값이 나란히 적는 값이고, 주 판정은 아래 잡이 쓰는 `H1_clean.json`의 `primary_clean`이다. `REPORT_D1XV2.md`를 쓸 때 이 사실을 판정 바로 옆에 한 줄로 적는다(이미 썼으면 한 줄을 더한다). 사용자에게 보일 때도 세 값(주 판정, 형만 같은 행, 모든 행)을 함께 보인다.

1. 5절 1번처럼 잡 수를 센 뒤 낸다. 이 잡은 H1을 먼저 판정하고(`H1_clean.json`), 이어서 모델을 채점한다.

```bash
sbatch --parsable -p cpu1,cpu2 -J d1ez_score -o $SE/logs/%x_%j.out --export=ALL,ENVN=reactot,SCRIPT=ez/ez_run.py,ARGS=score analysis/d1x/jobs/py.slurm
```

   H1에는 모델의 예측이 들어가지 않는다. 학습이 늦어져 단계 3이 끝나지 않았으면 `ARGS=h1`로 H1만 먼저 낼 수 있다. 그때는 `H1_clean.json`과 `H1_rows.csv`를 `D1XEZ 3a: amended H1 on the new rows (<판정>)`로 commit하고, 채점은 단계 3 뒤에 한다.

2. commit `D1XEZ 3: registered tests on the new rows (H1 <판정>, A0 <판정>, H3 <판정>)` → push. `H1_clean.json`, `H1_rows.csv`, `S_score.json`, `S_score_rows.csv`를 넣는다. **이 commit 뒤에만 새 행을 학습에 쓴다.**
3. 사용자에게 로그의 H1 여섯 줄과 A0, H3을 보여 준다.

## 7. 단계 5–6: 마지막 재학습과 보고

1. 잡 수를 센 뒤 낸다(A10에서 약 5–8시간).

```bash
sbatch --parsable -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/ez/jobs/train.slurm last
```

   같은 형의 v1 행과 새 행을 모두 넣어 고른 모델을 다시 이어 학습한다. 한 칸의 두 방향은 언제나 같은 묶음에 둔다. 내부 짝의 비율은 20, 50, 100 % 세 가지를 4묶음 시험으로 비교해 장벽 MAE가 가장 낮은 것을 쓴다(계획서 5.6절). 고른 값의 MAE는 조금 좋게 나오므로(Varma & Simon 2006), 각 묶음의 비율을 다른 세 묶음에서 고른 값 `mae_chosen_on_other_folds`를 보고한다. 결과는 `L_final.json`, 망 5개는 `$SE/models/TL_final/`이다. **표를 채울 때 이 망을 쓴다.**

2. 보고서 `$R/REPORT_D1XEZ.md`(한국어, 표 위주)를 쓴다. 숫자는 json에서 옮긴다.
   - 형과 방향 검사, 다시 만들기: 집합별 행 수, 실패한 행. 0점을 고친 행과 뺀 행.
   - 구조를 고친 효과, 접촉 연결의 효과(5절 2번의 표).
   - 105행의 흐름: 105 → D1XV2가 쓴 행 → 같은 형 → 같은 방향 → 토큰이 있는 행(쪽별). 뺀 행의 목록, 까닭, NA.
   - H1: 주 판정(형과 방향이 같은 행), 형만 같은 행, 모든 행의 값을 한 표에 나란히(D, [L, U], core 수, 쪽별 행 수와 평균, 판정). 쌍극자와 쪽마다 뺀 행의 수. 처음 등록한 내용, 바꾼 날짜 두 번과 까닭.
   - A0, H3과 보고만 하는 값(3절).
   - 마지막 재학습: 비율별 MAE, 고른 비율, `mae_chosen_on_other_folds`.
   - 한계: 반대 방향 짝이 학습에 있었던 행 수, 경계 −4와 −1을 v1에서 정한 것, 전이상태를 하나씩만 쓴 것, 형과 방향이 아닌 다른 배좌의 차이는 재기만 하고 맞추지 않은 것.
3. commit `D1XEZ 4: final networks with the new rows (share <비율>)` → push. **여기서 멈춘다.** 사용자에게 보고서를 보여 준다. 표 채우기는 다음 지시서의 일이다.

## 8. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `234f4e5`의 후손이 아님, D-39나 D-40이 없거나 D1XEZ의 행이 더 있음, "D1XV2P"가 있음, 이전 등록의 결과가 commit되어 있음, `${SE}_D39`가 이미 있음, **D1XV2의 라벨 파일이나 `post_submitted`가 이미 있음** |
| 1 | 11절 파일의 sha256 불일치 |
| 2 | 잡 수가 두 번 다 19 이상 |
| 2–3 | 잡 로그의 `STOP:` 줄: 등록 불일치, v1 재계산 불일치, 이전 망의 sha256 불일치, D1의 형과 방향 검사 결과가 예상과 다름, 다시 만든 행이 90 % 미만, 토큰 게이트, 원자 순서 불일치, 고친 장벽이 두 코드에서 다름, 저장된 v1 예측을 재현하지 못함 |
| 4 | D1XV2의 게이트 미통과, 새 행의 전이상태 좌표 파일(`geometries_d1x.tar.gz`)이 없거나 방향을 잴 행이 그 안에 없음, `V_na.csv`로 다시 낸 모든 행의 값이 `V_verdict.json`과 다름, 예측 파일이 commit된 것과 다름, 두 표의 더하기 값이 다름 |
| 5 | `S_score.json`이 commit되지 않음 |
| 언제든 | 등록한 규칙이나 행 집합을 바꾸고 싶어짐, 실패한 행을 틀린 형이나 방향의 구조로 채우고 싶어짐, 기존 파일을 고쳐야 함, D1XV2의 잡을 취소하거나 줄여야 함, force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 9. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | **D-39와 D-40을 대신한다.** 전체 점검에서 E/Z형 말고 오류가 두 가지 더 나왔다. (가) 쌍극자에 치환기가 없는 D1 708행 가운데 193행의 xTB 입력이 DFT 라벨과 다른 접근 방향(endo/exo)이고, NA의 기준 라벨에도 방향이 섞여 있다. (나) 아조메타인 일라이드 t형 216행의 기준 반응물이 다른 형이라 strain과 장벽이 평균 2.3 kcal/mol 높다. 사용자가 2026-12-23 16:05 KST에 H1의 주 판정을 방향까지 같은 행으로 정했다. 실행 지시서 `docs/specs/D1XEZ.md`. | (1) **구조.** D1과 v1은 DFT 라벨의 형, 쌍극자에 치환기가 없는 D1 행은 DFT 전이상태의 방향, 새 105행은 (X,H) 기준 라벨의 형으로 xTB 전이상태를 만든다(`ez_build.py`, D-40의 `modify_internal` 포함). 실패한 행은 학습에서 뺀다. (2) **0점.** 208행의 strain과 장벽을 자기 형의 반응물 기준으로 바꾸고 8행은 뺀다(`d1_fix.csv`). 원래 라벨 파일은 고치지 않는다. (3) **행의 규칙.** 형이 다르면 학습과 채점에서 뺀다. 방향이 다르면 H1, A0, H3, 단순 규칙에서만 뺀다(H1은 사용자 결정, 나머지는 Claude의 제안). **D-38의 (3) 판정(H1)을 고친다(라벨을 열기 전):** 주 판정은 형과 방향이 모두 같은 새 행으로 하고, 형만 같은 행과 모든 행의 값을 나란히 적는다. 통계량과 판정 기준은 그대로다. D1XV2의 파일은 고치지 않는다. (4) **모델.** rel2 그대로인 망과 4 Å 안의 두 반응물 사이 접촉을 더한 망을 D1부터 다시 학습하고, v1 4묶음 시험의 장벽 MAE가 낮은 쪽을 TL로 쓴다(Claude의 제안). (5) **A0, H3.** A0의 숫자는 사용자 승인 그대로, H3은 Claude의 제안. 단순 규칙은 형과 방향이 같은 v1 110행에서 다시 고정. (6) **마지막 재학습.** 채점 commit 뒤에 새 행을 넣어 한 번. 내부 짝 비율은 20, 50, 100 % 중에서 4묶음 시험으로 고른다. (7) **운영.** 잡을 한 번에 하나만, 다른 잡이 18개 이하일 때만 낸다. |

## 10. 참고문헌

- Kramer, C., Fuchs, J. E. & Liedl, K. R. Strong nonadditivity as a key structure–activity relationship feature: distinguishing structural changes from assay artifacts. *J. Chem. Inf. Model.* **55**, 483–494 (2015). https://doi.org/10.1021/acs.jcim.5b00018
- Kriegeskorte, N., Simmons, W. K., Bellgowan, P. S. F. & Baker, C. I. Circular analysis in systems neuroscience: the dangers of double dipping. *Nat. Neurosci.* **12**, 535–540 (2009). https://doi.org/10.1038/nn.2303
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C. & Mellor, D. T. The preregistration revolution. *Proc. Natl Acad. Sci. USA* **115**, 2600–2606 (2018). https://doi.org/10.1073/pnas.1708274114
- Field, C. A. & Welsh, A. H. Bootstrapping clustered data. *J. R. Stat. Soc. B* **69**, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x
- Young, T. A., Silcock, J. J., Sterling, A. J. & Duarte, F. autodE: automated calculation of reaction energy profiles—application to organic and organometallic reactions. *Angew. Chem. Int. Ed.* **60**, 4266–4274 (2021). https://doi.org/10.1002/anie.202011941
- Stuyver, T., Jorner, K. & Coley, C. W. Reaction profiles for quantum chemistry-computed [3 + 2] cycloaddition reactions. *Sci. Data* **10**, 66 (2023). https://doi.org/10.1038/s41597-023-01977-8
- Cai, S. *et al.* Origins of diastereoselectivity of 1,3-dipolar cycloadditions of cyclic azomethine ylides and nitrones to cyclopentenes. *J. Org. Chem.* **91**, 6865–6872 (2026). https://doi.org/10.1021/acs.joc.6c00133 (초록만 읽음)
- Cordero, B. *et al.* Covalent radii revisited. *Dalton Trans.* 2832–2838 (2008). https://doi.org/10.1039/b801115j (공유 반지름 값만 씀)
- Roca-López, D., Tejero, T. & Merino, P. DFT investigation of the mechanism of E/Z isomerization of nitrones. *J. Org. Chem.* **79**, 8358–8365 (2014). https://doi.org/10.1021/jo501698y (초록만 읽음)
- Li, S.-W., Xu, L.-C., Zhang, C., Zhang, S.-Q. & Hong, X. Reaction performance prediction with an extrapolative and interpretable graph model based on chemical knowledge. *Nat. Commun.* **14**, 3569 (2023). https://doi.org/10.1038/s41467-023-39283-x
- van Gerwen, P. *et al.* 3DReact: geometric deep learning for chemical reactions. *J. Chem. Inf. Model.* **64**, 5771–5785 (2024). https://doi.org/10.1021/acs.jcim.4c00104
- Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* **7**, 91 (2006). https://doi.org/10.1186/1471-2105-7-91

## 11. 파일 (4절의 명령으로 꺼낸다)

### `analysis/d1x/ez/SHA256SUMS`

````text
9228e849eb2298fe7841b61ba6db88190ebfd3171bea0054d4c8f5c6f746e63b  analysis/d1x/ez/prereg_d1xez.json
f916d1d83de5a2e3044bd84e43bbf5fd4d957e206089c9d7a635878260efac70  analysis/d1x/ez/PREREG_D1XEZ.md
3f31d8c20bd8559f44b5747a1a8ce9d122d96722e0613682c4dfad554e6a22fc  analysis/d1x/ez/ez_run.py
bc157e2cebce7ae222f102468519a629f9920bccf79c106beaa28b74e2ef4fcf  analysis/d1x/ez/ez_model.py
cde5efae5b964a3c4d6e1c275936c86da0bb574014fea1f5ae5ccecccb6dae3c  analysis/d1x/ez/ez_build.py
e97c960390a7e84ac9e62ab7c1f3146c426a85b720161518c49f8731dfc3627b  analysis/d1x/ez/ez_graft.py
cbd5e9ded15e46269ec7635267628b3062b99b97b81c9b8f8118e42fad064113  analysis/d1x/ez/ez_side.py
c975716ff983c2af6049f7acd5a612e6be19d4ee4dc9ee61adc7aa211d7f2581  analysis/d1x/ez/jobs/build.slurm
5e5393b0019c5942cd76186f148d3af266e46dc9af0d6a099700a0351c7034da  analysis/d1x/ez/jobs/train.slurm
37f7fd9689af2d60c469c2fabfd611b6c84b74c64589cea8cc5f835160c44a5d  analysis/d1x/ez/v1_rows.csv
b98f6daf6e77d4df45775b810a369b7b186fc722e99c052e81fd267078f6e897  analysis/d1x/ez/d1_fix.csv
3cff69315d369fa1fedd0ba65ace60183b2859606a5aefa1c2442b592af3be43  analysis/d1x/ez/expected_d1.txt
````

### `analysis/d1x/ez/prereg_d1xez.json`

````json
{
 "spec": "docs/specs/D1XEZ.md",
 "registered": "이 파일이 origin/d1x에 commit된 때. D1X v2의 라벨 파일(analysis/d1x/v2/results/labels_d1x_3ch.parquet)이 생기기 전이어야 한다",
 "replaces": "D-39(dde212e)와 D-40(a31e65f)의 등록. 그 등록으로 제출한 잡의 결과는 쓰지 않는다",
 "same_form": {
  "text": "(X,Y)의 DFT 라벨과 (X,H) 기준 라벨의 E/Z형이 다르면 그 행은 학습과 채점에서 뺀다. (H,Y)와 (H,H)에는 형이 없다. 새 105행에도 같은 규칙을 쓴다",
  "origin": "사용자 승인 2026-12-23 11:07 KST"
 },
 "same_side": {
  "text": "굽은 쌍극자(나이트론, 아조메타인 일라이드, 카보닐 일라이드)와 골격 A, AppZ, B, Bp에서, NA에 들어가는 라벨 가운데 접근 방향이 있는 것이 모두 같은 쪽(over 또는 away, ez_side.py)이 아니면 그 행은 H1, A0, H3, 단순 규칙에서 뺀다. 학습에는 넣는다(입력 구조가 그 방향을 보여 주고, 견주는 두 라벨의 0점이 같다). 모델 입력(xTB)의 방향은 그 행의 DFT 라벨과 같게 만든다",
  "origin": "H1은 사용자 결정 2026-12-23 16:05 KST. A0, H3, 단순 규칙에도 같은 행을 쓰는 것은 Claude의 제안"
 },
 "zero": {
  "text": "쌍극자 결합이 돌 수 있다고 본 아조메타인 일라이드에서는 기준 반응물이 전이상태와 다른, 더 안정한 형으로 바뀌어 있다. D1의 t형 216행 가운데 208행의 strain과 장벽에서 두 형의 차이(d1_fix.csv의 zero_shift)를 빼고, 자기 형의 반응물 값이 없는 8행(drop)은 학습에서 뺀다. 새 행과 v1 행도 own_form_reference_eh로 똑같이 고친다",
  "origin": "사용자가 2026-12-23 16:05 KST에 알림을 받음. 고치는 방법은 Claude의 제안"
 },
 "own_form_reference_eh": {
  "Ac": -325.835224265,
  "Br": -2746.611640944,
  "CHO": -286.527645182,
  "CO2Me": -401.064674735,
  "Ts": -992.111636887,
  "m-CF3": -741.267403256,
  "m-NO2": -608.705733976,
  "m-Ts": -1223.122276385,
  "o-Ac": -556.82926671,
  "o-CF3": -741.264723416,
  "o-CHO": -517.52116168,
  "o-CN": -496.434672327,
  "o-CO2Me": -632.061764626,
  "o-NO2": -608.706629858,
  "o-Ts": -1223.123332478,
  "p-Ac": -556.840122344,
  "p-CF3": -741.27015179,
  "p-CHO": -517.52852299,
  "p-CN": -496.437452406,
  "p-CO2Me": -632.072611745,
  "p-NO2": -608.72174057,
  "p-Ts": -1223.126948237
 },
 "rows": "rows_v2.csv의 105행 가운데 DFT가 ok이고 D1XV2와 같은 표시(flag_short_forming, flag_regio_ambiguous)가 없으며, E/Z형과 접근 방향이 모두 같고(clean), 바른 xTB 토큰이 만들어진 행 전부. 보충 없음",
 "H1_amendment": {
  "amends": "D1XV2 등록(analysis/d1x/v2/results/prereg_d1xv2.json, commit 234f4e5, D-38)의 '주 판정'",
  "decided": "2026-12-23 15:27 KST(E/Z형)과 16:05 KST(접근 방향), 둘 다 사용자 결정",
  "before": "주 판정은 D1XV2가 쓰는 새 행 전부로 한다",
  "after": "주 판정은 그 가운데 E/Z형과 접근 방향이 모두 같은 행만으로 한다. E/Z형은 (X,Y)와 (X,H)의 DFT 라벨이 같아야 하고, 접근 방향은 (X,Y), (X,H), (H,Y), (H,H)의 DFT 라벨 가운데 방향이 있는 것끼리 모두 같아야 한다. 형도 방향도 없는 행(아자이드와 니트릴 옥사이드는 모두)은 언제나 넣는다",
  "zero": "아조메타인 일라이드의 strain과 장벽은 모두 자기 형의 반응물에서 잰 값으로 바꾼 뒤 NA를 계산한다(own_form_reference_eh, d1_fix.csv)",
  "unchanged": "장벽 NA, core 안의 (가까운 쪽 평균 - 먼 쪽 평균)을 n1 n2/(n1+n2)로 가중 평균한 D, core bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U], U < 0 '확인', L > 0 '반대', 그 밖 '불분명', 두 쪽이 다 있는 core가 5개 미만이면 '불분명', 표시(flag)로 빼는 행의 기준. 코드도 등록된 v2_judge.py 그대로다",
  "beside": "처음 등록한 대로 모든 행으로 낸 값과 판정(V_verdict.json), E/Z형만 같은 행의 값(D-39)을 늘 나란히 적고, 뺀 행의 수를 까닭별로 쌍극자와 쪽마다 적는다. 판정이 다르면 다르다고 쓴다",
  "reason": "장벽은 그 형 자신의 반응물에서 잰 값이라 두 형의 0점이 다르고(나이트론은 E형 반응물이 평균 4.2 kcal/mol 높다), 접근 방향이 다르면 전이상태 자체가 다르다. 섞인 행에서는 이 차이가 NA에 들어가 두 치환기가 서로 주는 영향과 구별되지 않는다",
  "known_when_decided": "새 105행은 계산 중이었고 라벨 파일은 없었다. 새 행의 값은 하나도 보지 않았다. v1에서 같은 세 계산을 한 값(아래)은 알고 있었다",
  "v1": {
   "primary_clean": {
    "verdict": "확인",
    "D": -4.531674628634889,
    "lo": -5.577738832820802,
    "hi": -3.2547626575167183,
    "cores": 8,
    "n": {
     "far": 25,
     "near": 34
    },
    "mean_NA": {
     "far": -0.5897512109123534,
     "near": -5.015036811374267
    }
   },
   "same_form": {
    "verdict": "확인",
    "D": -4.922047167790857,
    "lo": -6.012126128581908,
    "hi": -3.860618552311341,
    "cores": 10,
    "n": {
     "far": 33,
     "near": 47
    },
    "mean_NA": {
     "far": -0.7645713801556002,
     "near": -5.70735939045204
    }
   },
   "all_rows": {
    "verdict": "확인",
    "D": -5.14267057360455,
    "lo": -6.468443297087092,
    "hi": -3.405346823138566,
    "cores": 10,
    "n": {
     "far": 39,
     "near": 55
    },
    "mean_NA": {
     "far": -1.1794087144259509,
     "near": -6.157855225337352
    }
   }
  },
  "run": "ez_run.py h1 -> results/H1_clean.json"
 },
 "A0": {
  "model": "TL 5 networks (D1 and D1X v1 with corrected structures), mean",
  "broken_if_at_most": -4.0,
  "intact_if_above": -1.0,
  "dft_broken_if_at_most": -2.0,
  "pass_if_at_least": 0.9,
  "text": "예측한 장벽 NA가 -4 이하이면 '깨짐', -1보다 크면 '깨지지 않음', 그 사이는 '보류'. DFT 장벽 NA가 -2 이하이면 실제로 깨진 것으로 본다. 보류를 뺀 판정의 90 % 이상이 DFT와 같으면 '통과', 아니면 '불통과'",
  "origin": "숫자는 사용자 승인 2026-12-22 19:10 KST"
 },
 "H3": {
  "text": "MAE(TL의 장벽 NA) - MAE(단순 규칙의 장벽 NA). core를 복원 추출한 bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U]에서 U < 0이면 '확인'(TL이 더 정확), L > 0이면 '반대', 그 밖은 '불분명'. core가 5개 미만이면 '불분명'",
  "origin": "지시서 작성자(Claude)의 제안. 사용자가 이 지시서를 Claude Code에 건네 실행시키면 등록된다"
 },
 "arms": {
  "text": "접촉 연결이 없는 모델(plain)과 있는 모델(contact)을 v1의 같은 형 행에서 4묶음 교차검증으로 견주고, 장벽 MAE가 낮은 쪽을 TL로 쓴다. 같으면 plain",
  "origin": "비교는 사용자 승인 2026-12-23 11:07 KST, 고르는 규칙은 Claude의 제안"
 },
 "rule": {
  "text": "NA = b(가까운 쪽 또는 먼 쪽) + bX dX + bY dY, dX = E(X,H) - E(H,H), dY = E(H,Y) - E(H,H). E/Z형과 접근 방향이 모두 같은 v1 행의 최소제곱. 채널마다 그 채널의 값으로 따로 맞춤",
  "columns": [
   "near",
   "far",
   "one aryl",
   "no aryl",
   "dX",
   "dY"
  ],
  "coef": {
   "strain": [
    -0.274814,
    2.048903,
    0.934301,
    0.3149,
    -0.072615,
    -0.028288
   ],
   "inter": [
    -4.299715,
    -3.531748,
    -1.853969,
    -1.250579,
    -0.365629,
    -0.073111
   ],
   "solv": [
    -0.604142,
    0.610418,
    0.282649,
    -0.163036,
    -0.410103,
    -0.292442
   ],
   "barrier": [
    -4.907884,
    -0.151965,
    -0.194782,
    -0.596788,
    -0.030525,
    -0.103703
   ]
  }
 },
 "channel_targets_not_confirmed": {
  "strain": 1.0,
  "inter": 0.75,
  "solv": 0.5,
  "barrier": 1.0
 },
 "v1_reference": {
  "n_all": 166,
  "n_same_form": 149,
  "n_clean": 110,
  "tl_calls": [
   69,
   72
  ],
  "tl_interval": [
   0.921,
   1.0
  ],
  "rule_calls": [
   97,
   105
  ],
  "tl_mae": 1.242,
  "rule_mae": 1.246,
  "tl_minus_rule": [
   -0.003,
   -0.229,
   0.288
  ],
  "near": [
   33,
   -5.045
  ],
  "far": [
   23,
   -0.189
  ]
 },
 "v1_counts": {
  "cross_form": 30,
  "same_form_cross_side": 52,
  "shifted_zero": 11,
  "unknown_zero": 0,
  "NA_changed": 15
 },
 "v1_cross_form_eligible": 26,
 "sha256": {
  "analysis/d1x/ez/ez_run.py": "3f31d8c20bd8559f44b5747a1a8ce9d122d96722e0613682c4dfad554e6a22fc",
  "analysis/d1x/ez/ez_model.py": "bc157e2cebce7ae222f102468519a629f9920bccf79c106beaa28b74e2ef4fcf",
  "analysis/d1x/ez/ez_build.py": "cde5efae5b964a3c4d6e1c275936c86da0bb574014fea1f5ae5ccecccb6dae3c",
  "analysis/d1x/ez/ez_graft.py": "e97c960390a7e84ac9e62ab7c1f3146c426a85b720161518c49f8731dfc3627b",
  "analysis/d1x/ez/ez_side.py": "cbd5e9ded15e46269ec7635267628b3062b99b97b81c9b8f8118e42fad064113",
  "analysis/d1x/ez/v1_rows.csv": "37f7fd9689af2d60c469c2fabfd611b6c84b74c64589cea8cc5f835160c44a5d",
  "analysis/d1x/ez/d1_fix.csv": "b98f6daf6e77d4df45775b810a369b7b186fc722e99c052e81fd267078f6e897",
  "analysis/d1x/ez/expected_d1.txt": "3cff69315d369fa1fedd0ba65ace60183b2859606a5aefa1c2442b592af3be43",
  "analysis/d1x/ez/jobs/build.slurm": "c975716ff983c2af6049f7acd5a612e6be19d4ee4dc9ee61adc7aa211d7f2581",
  "analysis/d1x/ez/jobs/train.slurm": "5e5393b0019c5942cd76186f148d3af266e46dc9af0d6a099700a0351c7034da",
  "analysis/d1x/v2/rows_v2.csv": "4a83623fbbebeb2ec6c432cd05087182bd38221ae7a22ca3211d2574bc430d3d",
  "analysis/d1x/v2/v2_judge.py": "d73a051068ef79eb6585bd4612c872894eb6a0f04388040446421831b190e492",
  "analysis/d1x/v2/results/prereg_d1xv2.json": "6424a66224092ee2994bd47010e7fed957656b612307b3287fff8d5e1887764e",
  "analysis/d1x/x_common.py": "bd893d0db98e4f4bc4eafc661f58c2fc9a9c26be350194612631ed677e76107c",
  "analysis/d1x/results/interior_manifest.csv.gz": "5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d",
  "analysis/d1x/results/labels_d1x.json": "16dc080ce1de87d113d73c3c0fb49ad9fd05158a5a2e39f8a3939574fb1d8374",
  "analysis/d1x/results/labels_d1x_3ch.parquet": "a1afa8b73e1ddb5cdc4b291aa8489af186cbbe6af28897221f98dbfc27a8061e",
  "analysis/d1x/results/geometries_d1x.tar.gz": "a41b6b50abfb1590b2407e45b33d471b0684ffc3c3a09e7db39223231a4e3be5",
  "analysis/espb/results/P_reactions.csv": "085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e",
  "analysis/d1x/surrogate/results/anchors_d1x_p4.csv": "621c92a8de70b179aa43c4e705d197d94e6b603156446672ee939c0fe9bb9385",
  "analysis/d1x/surrogate/results/Q_rows.csv": "b1cfb4d5aa80014ff44fef40194cfb7a4c90c0cf5cddc1942a667d5f3346b86c",
  "analysis/d1x/surrogate/results/T_manifest_all.csv": "fb99804d53638d70942fafb8b53fed54838eeedcd0a3f3cebaddc7a241c185e2",
  "analysis/d1x/surrogate/results/transfer/per_reaction.csv": "8ec9f5c8f875131dca6529280ab6dbe20d460ff83ac32a020ef9db07a5ff4b19",
  "analysis/d1x/surrogate/results/transfer/T_choice.json": "b369678efefbe1527c5df5ad32549dd326e297a66f948c5756484ff48a4442d7",
  "analysis/d1x/surrogate/results/kfold/folds.csv": "9c9e43c23c63306c1de09457a9cfa3eb3710976bfad66d95a2c33dcabe2f867d",
  "analysis/d1x/surrogate/kfold_x.py": "192c7d358ca05cf60a78a31ac790702c6649a293e7c511aea72da1e758df829d",
  "analysis/d1x/surrogate/transfer_x.py": "afefbe134303ea85a62df3a36dce1800e977d677a3dc66e1bcab51bed6f0e1f7",
  "analysis/d1x/g2/m_x.py": "8dfb0efba3bfb0941ada59e3bf5d7140202d6b187cea496ffa95788f1c97ac40",
  "analysis/d1x/g2/f_preflight.py": "1a92f586de414118aa3178e177d7a14251919da7518984b202b6121815607ef0",
  "analysis/d1x/g2/site_g2r/sitecustomize.py": "cc551aed4350402650b4469da0efd5e4d31b49a6b21c20aa753cdd5c76efd756",
  "analysis/d1x/g2/jobs/gx.slurm": "7550dbe09aa3bdf361461716cd2fcd6763646f4780b2084e8bd32ea9385c3cb5",
  "analysis/deploy/g2_deploy.py": "cc0cc09f2f427ec464c944b6a0a252fb6546d40236da6d96cda091929bdc069a",
  "analysis/deploy/finalize_lf.py": "7bf79b8d5670e255146a2834e76c5405b74cc9ee430a1859e4b29f38d2240ead",
  "analysis/deploy/dep_common.py": "27d77566871d0e838345e92067d689c47d8459a9087c42cb79aafb5bc87f5f8a",
  "analysis/deploy/meta_lf.py": "cb48851329f0855e5bcc45574ffe19eccb73dc3e0c01faeb3a2622148cd80bc9",
  "analysis/deploy/feat_lf.py": "28be59794a476a362c80babe92cd60c6457138b70ca1a58a6d3f4051e7c00a2a",
  "analysis/deploy/tokens_lf.py": "a24995927746c4c9fe7dd26ce78aa3aadf0269e9a4cc4f33105bec1354111815"
 }
}
````

### `analysis/d1x/ez/PREREG_D1XEZ.md`

````markdown
# PREREG_D1XEZ: 같은 형과 같은 방향 규칙, 0점, 모델 선택, 새 105행 채점의 기준 (라벨을 열기 전 등록)

지시서 `docs/specs/D1XEZ.md`. 숫자와 sha256은 `prereg_d1xez.json`에 있고 `ez_run.py`가 그 파일을 읽어 판정한다. **이 두 파일의 commit이 등록이다.** 대신하는 것: D-39(dde212e)와 D-40(a31e65f)의 등록. 그 등록으로 제출한 잡의 결과는 쓰지 않는다.

- **같은 형 규칙 (사용자 승인 2026-12-23 11:07 KST):** (X,Y)의 DFT 라벨과 (X,H) 기준 라벨의 E/Z형이 다르면 그 행은 학습과 채점에서 뺀다. (H,Y)와 (H,H)에는 형이 없다. 새 105행에도 같은 규칙을 쓴다.
- **같은 방향 규칙 (H1은 사용자 결정 2026-12-23 16:05 KST. A0, H3, 단순 규칙에도 같은 행을 쓰는 것은 Claude의 제안):** 굽은 쌍극자(나이트론, 아조메타인 일라이드, 카보닐 일라이드)와 골격 A, AppZ, B, Bp에서, NA에 들어가는 라벨 가운데 접근 방향이 있는 것이 모두 같은 쪽(over 또는 away, ez_side.py)이 아니면 그 행은 H1, A0, H3, 단순 규칙에서 뺀다. 학습에는 넣는다(입력 구조가 그 방향을 보여 주고, 견주는 두 라벨의 0점이 같다). 모델 입력(xTB)의 방향은 그 행의 DFT 라벨과 같게 만든다.
- **0점 (사용자가 2026-12-23 16:05 KST에 알림을 받음. 고치는 방법은 Claude의 제안):** 쌍극자 결합이 돌 수 있다고 본 아조메타인 일라이드에서는 기준 반응물이 전이상태와 다른, 더 안정한 형으로 바뀌어 있다. D1의 t형 216행 가운데 208행의 strain과 장벽에서 두 형의 차이(d1_fix.csv의 zero_shift)를 빼고, 자기 형의 반응물 값이 없는 8행(drop)은 학습에서 뺀다. 새 행과 v1 행도 own_form_reference_eh로 똑같이 고친다.
- **채점하는 행:** rows_v2.csv의 105행 가운데 DFT가 ok이고 D1XV2와 같은 표시(flag_short_forming, flag_regio_ambiguous)가 없으며, E/Z형과 접근 방향이 모두 같고(clean), 바른 xTB 토큰이 만들어진 행 전부. 보충 없음.
- **모델 선택 (비교는 사용자 승인 2026-12-23 11:07 KST, 고르는 규칙은 Claude의 제안):** 접촉 연결이 없는 모델(plain)과 있는 모델(contact)을 v1의 같은 형 행에서 4묶음 교차검증으로 견주고, 장벽 MAE가 낮은 쪽을 TL로 쓴다. 같으면 plain. 고른 뒤 같은 형의 v1 행 전부로 다시 학습한 망 5개의 평균이 TL이고, 105행의 라벨을 연 뒤에는 바꾸지 않는다.
- **A0 (주 지표, 숫자는 사용자 승인 2026-12-22 19:10 KST):** 예측한 장벽 NA가 -4 이하이면 '깨짐', -1보다 크면 '깨지지 않음', 그 사이는 '보류'. DFT 장벽 NA가 -2 이하이면 실제로 깨진 것으로 본다. 보류를 뺀 판정의 90 % 이상이 DFT와 같으면 '통과', 아니면 '불통과'.
- **H3 (지시서 작성자(Claude)의 제안. 사용자가 이 지시서를 Claude Code에 건네 실행시키면 등록된다):** MAE(TL의 장벽 NA) - MAE(단순 규칙의 장벽 NA). core를 복원 추출한 bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U]에서 U < 0이면 '확인'(TL이 더 정확), L > 0이면 '반대', 그 밖은 '불분명'. core가 5개 미만이면 '불분명'.
- **단순 규칙 (E/Z형과 접근 방향이 모두 같은 v1 110행에서 고정):** 가까운 쪽 NA = −4.908 −0.031·dX −0.104·dY, 먼 쪽 NA = −0.152 −0.031·dX −0.104·dY. dX = E(X,H) − E(H,H), dY = E(H,Y) − E(H,H) (장벽, kcal/mol).
- **보고만 하는 것 (판정에 쓰지 않음):** 이전 TL, rel2, K1_all과 새 D1 망의 같은 값, 단순 규칙의 판정 일치율, 상수 규칙과 더하기 예측(NA = 0)의 MAE, 채널별 MAE, 쪽별 MAE, 주 판정 행의 채널별 가까운 쪽 − 먼 쪽. 채널의 목표 오차(strain 1.0, inter 0.75, solv 0.5, 장벽 1.0)는 **사용자가 아직 확인하지 않은 제안**이다.

## D1XV2 등록의 수정: H1의 주 판정 (2026-12-23 15:27 KST(E/Z형)과 16:05 KST(접근 방향), 둘 다 사용자 결정)

고치는 것은 D1XV2 등록(analysis/d1x/v2/results/prereg_d1xv2.json, commit 234f4e5, D-38)의 '주 판정'이다. D1XV2의 파일은 도는 잡이 매시간 sha256과 HEAD로 확인하므로 고치지 않고, 수정은 여기에만 적는다.

- **처음 등록:** 주 판정은 D1XV2가 쓰는 새 행 전부로 한다.
- **바꾼 뒤:** 주 판정은 그 가운데 E/Z형과 접근 방향이 모두 같은 행만으로 한다. E/Z형은 (X,Y)와 (X,H)의 DFT 라벨이 같아야 하고, 접근 방향은 (X,Y), (X,H), (H,Y), (H,H)의 DFT 라벨 가운데 방향이 있는 것끼리 모두 같아야 한다. 형도 방향도 없는 행(아자이드와 니트릴 옥사이드는 모두)은 언제나 넣는다.
- **0점:** 아조메타인 일라이드의 strain과 장벽은 모두 자기 형의 반응물에서 잰 값으로 바꾼 뒤 NA를 계산한다(own_form_reference_eh, d1_fix.csv).
- **그대로인 것:** 장벽 NA, core 안의 (가까운 쪽 평균 - 먼 쪽 평균)을 n1 n2/(n1+n2)로 가중 평균한 D, core bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U], U < 0 '확인', L > 0 '반대', 그 밖 '불분명', 두 쪽이 다 있는 core가 5개 미만이면 '불분명', 표시(flag)로 빼는 행의 기준. 코드도 등록된 v2_judge.py 그대로다.
- **함께 적는 것:** 처음 등록한 대로 모든 행으로 낸 값과 판정(V_verdict.json), E/Z형만 같은 행의 값(D-39)을 늘 나란히 적고, 뺀 행의 수를 까닭별로 쌍극자와 쪽마다 적는다. 판정이 다르면 다르다고 쓴다.
- **까닭:** 장벽은 그 형 자신의 반응물에서 잰 값이라 두 형의 0점이 다르고(나이트론은 E형 반응물이 평균 4.2 kcal/mol 높다), 접근 방향이 다르면 전이상태 자체가 다르다. 섞인 행에서는 이 차이가 NA에 들어가 두 치환기가 서로 주는 영향과 구별되지 않는다.
- **정할 때 알고 있던 것:** 새 105행은 계산 중이었고 라벨 파일은 없었다. 새 행의 값은 하나도 보지 않았다. v1에서 같은 세 계산을 한 값(아래)은 알고 있었다.
- **v1에서의 값:** 형과 방향이 같은 행 −4.53 [−5.58, −3.25] (가까운 쪽 34행, 먼 쪽 25행, core 8개, 확인), 형만 같은 행 −4.92 [−6.01, −3.86] (가까운 쪽 47행, 먼 쪽 33행, core 10개, 확인), 모든 행 −5.14 [−6.47, −3.41] (가까운 쪽 55행, 먼 쪽 39행, core 10개, 확인).
````

### `analysis/d1x/ez/ez_run.py`

````python
#!/usr/bin/env python3
"""ez_run.py - D1XEZ (docs/specs/D1XEZ.md): E/Z form and approach side of every row, the zero of the azomethine ylides,
the tables around the rebuild, and the score.

    python ez_run.py check      # any env: registration committed at HEAD, sha256 of code and inputs (exit 3 otherwise)
    python ez_run.py selftest   # reactot: clean rows of v1, the simple rule and the reference score, as registered
    python ez_run.py prep       # reactot: manifest, template and column references, sha256 of the earlier networks
    python ez_run.py scan       # reactot: form and side of the xTB structure of every row -> todo.csv, donors.csv
    python ez_run.py status     # reactot: result of the rebuild -> results/forms.csv
    python ez_run.py gate       # reactot: gates of the token stage
    python ez_run.py h1         # reactot, only after D1XV2 step 5: the amended primary test H1, no prediction used
                                # -> results/H1_clean.json, H1_rows.csv
    python ez_run.py score      # reactot, only after D1XV2 step 5: h1, then results/S_score.json, S_score_rows.csv

form = c or t = stereo_utils.config_tags on the dipole of a transition state (run_ts.analyse writes it as ts_dipole_config, for
DFT labels and xTB structures alike); empty for dipoles without a substituent that can be E or Z. form of a D1 row = field 3 of
its family key = form of its DFT label. Same-form rule: NA = E(X,Y) - E(X,H) - E(H,Y) + E(H,H) is computed only when (X,Y) and
(X,H) have the same form; (H,Y) and (H,H) have none.
side = over or away = ez_side.side on the transition state of a bent dipole on skeletons A, AppZ, B, Bp (the endo/exo question);
the wanted side of a D1 row whose dipole has no substituent = side of its DFT transition state (d1_fix.csv). Same-side rule:
H1, A0, H3 and the simple rule use only clean rows = same form, and the labels (X,Y), (X,H), (H,Y), (H,H) that have a side all
have the same one; training keeps the other same-form rows.
zero = strain and barrier of an azomethine ylide label count from the reactant of its own form (d1_fix.csv zero_shift for D1,
zero_shift() for the interior rows); rows whose own-form reactant energy is not known are left out.
No label of the D1X v2 rows is read before `h1` and `score`.
Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/ez
D1X, REPO = HERE.parent, HERE.parents[2]
V2, SUR = D1X / "v2", D1X / "surrogate"
sys.path[:0] = [str(HERE), str(V2), str(SUR)]
import ez_side  # noqa: E402                                 over / away: the endo/exo side of a bent dipole
import kfold_x as KX  # noqa: E402                          places of the networks, tokens and tables of D1XK
import v2_judge as J  # noqa: E402                          D1 table, NA, core bootstrap: the registered D1XV2 code

BASE, SK = KX.BASE, KX.SK                                 # rel2 tables and D1XK scratch
RES, V2RES, SRES = HERE / "results", V2 / "results", SUR / "results"
SE = Path(os.environ.get("D1XEZ_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/ez"))
ROOT = SE / "run"                                         # DEP_SCRATCH of the rebuild
WRONG = ROOT / "wrong_form"                               # autodE structures of new rows in the wrong form
G2R = Path(os.environ.get("D1XEZ_G2R", "/gpfs/tmp_cpu2/yeseo1ee/g2r"))        # xTB structures of D1
XG = Path(os.environ.get("D1XEZ_XG", "/gpfs/tmp_cpu2/yeseo1ee/d1x/g2"))       # xTB structures of D1X v1
ST = Path(os.environ.get("D1XT_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer"))
REG, REG_MD = HERE / "prereg_d1xez.json", HERE / "PREREG_D1XEZ.md"
CH3 = ("strain", "inter", "solv")
CH = J.CH                                                 # strain, inter, solv, barrier
GROUPS = ("near", "far", "one", "none")                   # both aryl near / far, one aryl, no aryl next to the ring
FORMS, SIDES = ("c", "t"), ("over", "away")
SHIFTED = ("strain", "barrier")                           # the two values that hold the energy of the separate dipole
KCAL = 627.5094740631                                     # kcal/mol per Eh, as in the label files
FROZEN = {"TL_old": "TL (D1 then D1X v1)", "rel2": "rel2 (D1 only)", "K1_all": "K1_all (D1 + D1X v1, joint)"}   # D-38
SETS = ("TL", "D1", *FROZEN)                              # TL is judged; D1 = its start networks; the others: D-38
ID3 = 3000000                                             # interior rows have rxn_id above this


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    raise SystemExit(3)


def reg():
    return J.C.read_json(REG)


def write_csv(path, df):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    J.C.write_atomic(path, lambda p: df.to_csv(p, index=False))


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)


def committed(path):
    rel = str(Path(path).relative_to(REPO))
    return Path(path).is_file() and git("cat-file", "-e", f"HEAD:{rel}").returncode == 0 and git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def labels_exist():
    return (V2RES / "labels_d1x_3ch.parquet").exists()


def cmd_check():
    for p in (REG, REG_MD):
        if not committed(p):
            stop(f"{p.name} is not committed at HEAD")
    bad = [r for r, s in reg()["sha256"].items() if not (REPO / r).is_file() or J.C.sha256(REPO / r) != s]
    if bad:
        stop("sha256 differs from the registration: " + ", ".join(bad))
    print("registration ok, HEAD", git("rev-parse", "HEAD").stdout.strip(), "| v2 labels exist:", labels_exist())


# ------------------------------------------------------------------ forms
def family_forms():
    """rxn_id -> c, t or '' (no form, or the H/H reference of both series)"""
    F = pd.read_csv(BASE / "families.csv")
    f = F.family.str.split("/").str[3]
    return {int(r): next(iter(s)) if len(s) == 1 else "" for r, s in f.groupby(F.rxn_id).agg(set).items()}


# ------------------------------------------------------------------ the two repairs of the labels: side and zero
@lru_cache(None)
def d1_fix():
    """per D1 row: side = over / away of the DFT transition state (rows with a bare bent dipole, and the (X,H) references on
    B and Bp); zero_shift = kcal/mol to take off strain and barrier, NaN = unknown, the row is dropped"""
    F = pd.read_csv(HERE / "d1_fix.csv", dtype=str, keep_default_na=False)
    F.index = F.pop("rxn_id").astype(int)
    F["zero_shift"] = [float("nan") if v == "drop" else float(v or 0) for v in F.zero_shift]
    F["bare_dipole"] = F.bare_dipole == "1"
    return F


@lru_cache(None)
def d1_table():
    """D1 labels (four values), every azomethine ylide measured from the reactant of its own form"""
    D, z = J.d1_table(), d1_fix().zero_shift
    for c in SHIFTED:
        D[c] = D[c] - z.reindex(D.index).where(D.index.isin(z.index), 0.0)
    return D


def unknown_zero():
    """D1 rows whose own-form reactant was never calculated"""
    z = d1_fix().zero_shift
    return set(z.index[z.isna()])


def zero_shift(rec):
    """the same correction for an interior label: energy of the own form's reactant minus the energy that the label used"""
    if rec["dipole"] != "azomethine ylide" or rec.get("ts_dipole_config") != "t":
        return 0.0
    own = reg()["own_form_reference_eh"].get(rec["R1"])
    if own is None:                                       # constrained = the reactant was kept in the form of the transition state
        return 0.0 if rec["ref_port"]["constrained"] else float("nan")
    z = (own - rec["e_frag1_rel_eh"]) * KCAL
    return z if z > 0.5 else 0.0                          # smallest real shift 0.85, spread of one form's energy below 0.1


@lru_cache(None)
def label_facts(folder):
    """job_id -> form, side and zero shift of the interior labels of one result folder (DFT transition states)"""
    lab = {r["job_id"]: r for r in J.C.read_json(Path(folder) / "labels_d1x.json")}
    bent = {j for j, r in lab.items() if r["dipole"] in ez_side.BENT and r["skeleton"] in ez_side.KIND}
    side = {}
    if bent:
        with tarfile.open(Path(folder) / "geometries_d1x.tar.gz") as t:
            for m in t:
                j, name = m.name.split("/")[-2:]
                if name == "ts.xyz" and j in bent:
                    r = lab[j]
                    side[j] = ez_side.side(*ez_side.read_xyz(t.extractfile(m).read().decode()), r["formed_pairs_ts"], r["dipole"], r["skeleton"])
    if bent - set(side):
        stop(f"no transition state in {folder}/geometries_d1x.tar.gz for {sorted(bent - set(side))[:5]}")
    return pd.DataFrame([dict(job_id=j, form=r.get("ts_dipole_config") or "", side=side.get(j, ""), zero_shift=zero_shift(r)) for j, r in lab.items()]).set_index("job_id")


def anchors_v1():
    """rxn ids of the three references of the 269 v1 rows ('' = none)"""
    A = pd.read_csv(SRES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    return A.loc[pd.read_csv(SRES / "Q_rows.csv").job_id]


def compare(L, A):
    """L = label_facts, A = rxn ids of the references (rxn_XH, rxn_HY, rxn_HH, '' = none), same index.
    same_form = the (X,Y) and (X,H) labels have the same E/Z form (True without an (X,H) reference or without a form);
    same_side = all labels of the row that have a side have the same one; clean = both, and both zeros known"""
    T, fam, side, z = L.loc[A.index].copy(), family_forms(), d1_fix().side, d1_fix().zero_shift
    ref = {k: [int(v) if v not in ("", None) else None for v in A[k]] for k in ("rxn_XH", "rxn_HY", "rxn_HH")}
    T["form_XH"] = ["" if r is None else fam[r] for r in ref["rxn_XH"]]
    T["same_form"] = [r is None or f == g for r, f, g in zip(ref["rxn_XH"], T.form, T.form_XH)]
    for k, v in ref.items():
        T[k.replace("rxn", "side")] = ["" if r is None else side.get(r, "") for r in v]
    T["same_side"] = [len({v for v in q if v}) <= 1 for q in T[["side", "side_XH", "side_HY", "side_HH"]].itertuples(index=False)]
    T["dNA"] = np.array([0.0 if r is None else z.get(r, 0.0) for r in ref["rxn_XH"]]) - T.zero_shift    # to add to a strain or barrier NA
    T["clean"] = T.same_form & T.same_side & T.dNA.notna()
    return T


def v1_facts():
    return compare(label_facts(D1X / "results"), anchors_v1())


# ------------------------------------------------------------------ simple rule, calls, errors
def rule_x(T):
    """design matrix per value c: [near, far, one, none, dX_c, dY_c]"""
    G = np.column_stack([(T.group == g).to_numpy(float) for g in GROUPS])
    return {c: np.column_stack([G, T[f"dX_{c}"], T[f"dY_{c}"]]) for c in CH}


def anchors_table(D1, anc):
    """per row: additive value and the two single-substitution steps dX = E(XH) - E(HH), dY = E(HY) - E(HH)"""
    xh, hy, hh = (D1.loc[[a[k] for a in anc]].reset_index(drop=True) for k in range(3))
    out = {}
    for c in CH:
        out[f"add_{c}"], out[f"dX_{c}"], out[f"dY_{c}"] = xh[c] + hy[c] - hh[c], xh[c] - hh[c], hy[c] - hh[c]
    return pd.DataFrame(out)


def call(x):
    a = reg()["A0"]
    return np.where(x <= a["broken_if_at_most"], "broken", np.where(x > a["intact_if_above"], "intact", "hold"))


def score_calls(na_dft, pred, core):
    k = call(np.asarray(pred))
    truth = np.where(np.asarray(na_dft) <= reg()["A0"]["dft_broken_if_at_most"], "broken", "intact")
    T = pd.DataFrame(dict(core=np.asarray(core), use=k != "hold", right=(k == truth) & (k != "hold"), k=k, truth=truth))
    g = T.groupby("core")
    r = J.interval(g.right.sum(), g.use.sum())
    n = {f"{a}_dft_{b}": int(((T.k == a) & (T.truth == b)).sum()) for a in ("broken", "intact", "hold") for b in ("broken", "intact")}
    return dict(n=len(T), n_calls=int(T.use.sum()), n_right=int(T.right.sum()), agreement=r["D"], lo=r["lo"], hi=r["hi"],
                hold_share=float(1 - T.use.mean()), counts=n)


def score_error(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(n=len(y), mae=float(np.abs(p - y).mean()), bias=float((p - y).mean()), r=float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else None)


def mae_diff(y, a, b, core):
    """mean(|a - y| - |b - y|) with the registered core bootstrap; below 0 = a is better"""
    y = np.asarray(y, float)
    g = pd.Series(np.abs(np.asarray(a) - y) - np.abs(np.asarray(b) - y)).groupby(np.asarray(core))
    return J.interval(g.sum(), g.size())


def v1_table():
    """the v1 rows with all three references: NA of DFT and of the D1XT networks that had not seen the row"""
    R = pd.read_csv(HERE / "v1_rows.csv").set_index("job_id")
    A = anchors_v1().loc[R.index]
    L = pd.read_parquet(D1X / "results" / "labels_d1x_3ch.parquet").set_index("job_id").loc[R.index]
    F = pd.read_csv(SRES / "transfer" / "per_reaction.csv").set_index("job_id").loc[R.index]
    T, C = anchors_table(d1_table(), [tuple(map(int, t)) for t in A[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)]), v1_facts().loc[R.index]
    T["job_id"], T["group"], T["core"], T["fold"] = R.index, R.group.to_numpy(), A.core.to_numpy(), F.fold.to_numpy()
    for c in CH:
        T[f"NA_{c}"] = L[c].to_numpy() - (C.zero_shift.to_numpy() if c in SHIFTED else 0.0) - T[f"add_{c}"]
    T["NA_TL"] = T.NA_barrier + (F.F_est_barrier - L.barrier).to_numpy()    # its error; label and references had one common zero
    T["same_form"], T["clean"] = C.same_form.to_numpy(), C.clean.to_numpy()
    return T


def reference(T):
    """simple rule fitted on the rows of one form and one side, and the score of the networks and of the rule on them"""
    n_all, n_form, T = len(T), int(T.same_form.sum()), T[T.clean].reset_index(drop=True)
    X = rule_x(T)
    coef = {c: [round(float(v), 6) for v in np.linalg.lstsq(X[c], T[f"NA_{c}"], rcond=None)[0]] for c in CH}
    rule = np.empty(len(T))
    for f in T.fold.unique():                                       # rule fitted without the row's fold
        te = (T.fold == f).to_numpy()
        rule[te] = X["barrier"][te] @ np.linalg.lstsq(X["barrier"][~te], T.NA_barrier[~te], rcond=None)[0]
    tl, ru = score_calls(T.NA_barrier, T.NA_TL, T.core), score_calls(T.NA_barrier, rule, T.core)
    m = mae_diff(T.NA_barrier, T.NA_TL, rule, T.core)
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    H = T[T.group.isin(["near", "far"])]
    return coef, dict(n_all=n_all, n_same_form=n_form, n_clean=len(T), tl_calls=[tl["n_right"], tl["n_calls"]], tl_interval=[r3(tl["lo"]), r3(tl["hi"])],
                      rule_calls=[ru["n_right"], ru["n_calls"]], tl_mae=r3(np.abs(T.NA_barrier - T.NA_TL).mean()),
                      rule_mae=r3(np.abs(T.NA_barrier - rule).mean()), tl_minus_rule=[r3(m["D"]), r3(m["lo"]), r3(m["hi"])],
                      near=[int((H.group == "near").sum()), r3(H.NA_barrier[H.group == "near"].mean())],
                      far=[int((H.group == "far").sum()), r3(H.NA_barrier[H.group == "far"].mean())])


def v1_counts():
    C = v1_facts()
    return dict(cross_form=int((~C.same_form).sum()), same_form_cross_side=int((C.same_form & ~C.same_side).sum()),
                shifted_zero=int((C.zero_shift > 0).sum()), unknown_zero=int(C.zero_shift.isna().sum()), NA_changed=int((C.dNA.abs() > 1e-6).sum()))


def cmd_selftest():
    coef, ref = reference(v1_table())
    w = reg()
    flat = lambda d: np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in d.values()])  # noqa: E731
    h1, h1_reg, n = v1_h1(), w["H1_amendment"]["v1"], v1_counts()
    if ref.keys() != w["v1_reference"].keys() or np.abs(flat(ref) - flat(w["v1_reference"])).max() > 0.011 \
            or np.abs(flat(coef) - flat(w["rule"]["coef"])).max() > 1e-4 or n != w["v1_counts"]:
        stop(f"selftest {ref}, {n} != registered {w['v1_reference']}, {w['v1_counts']}")
    for s in H1_SETS:
        if any(h1[s][k] != h1_reg[s][k] for k in ("verdict", "cores", "n")) or max(abs(h1[s][k] - h1_reg[s][k]) for k in ("D", "lo", "hi")) > 0.011:
            stop(f"selftest H1 on v1, {s}: {h1[s]} != registered {h1_reg[s]}")
    print("selftest ok", json.dumps(ref), "v1 rows", json.dumps(n), "| H1 on v1", json.dumps(h1, ensure_ascii=False))


# ------------------------------------------------------------------ inputs of the rebuild
def link(dst, src):
    if not Path(src).exists():
        stop(f"{src} missing")
    if dst.is_symlink():
        if os.readlink(dst) != str(src):
            stop(f"{dst} -> {os.readlink(dst)} != {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src), str(dst))


def old_paths():
    return {"rel2": [KX.FINAL_DIR / f"final_seed{m}.pt" for m in range(5)],
            "TL_old": [ST / "models" / "TL" / f"seed{m}" / "final_seed0.pt" for m in range(5)],
            "K1_all": [SK / "models" / "K1_all" / f"seed{m}" / "final_seed0.pt" for m in range(5)]}


def old_networks():
    pt = old_paths()
    want = J.C.read_json(V2RES / "prereg_d1xv2.json")["frozen_models"]
    for s in FROZEN:
        if [J.C.sha256(p) if p.is_file() else None for p in pt[s]] != list(want[FROZEN[s]].values()):
            stop(f"networks {s} differ from prereg_d1xv2.json or are missing")
    return pt


def interior_manifest():
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    return M.set_index("job_id", drop=False)


def d1_rows():
    return pd.read_csv(BASE / "reactions.csv", usecols=["rxn_id", "job_id"])


def cmd_prep():
    new, I = pd.read_csv(V2 / "rows_v2.csv"), interior_manifest()
    old = anchors_v1().index
    D = pd.read_csv(J.C.D1_MANIFEST, keep_default_na=False, dtype=str)
    D = D[D.job_id.isin(set(d1_rows().job_id))]
    M = pd.concat([D, I.loc[old], I.loc[new.job_id]], ignore_index=True).fillna("")
    rid = dict(zip(M.job_id, M.meta_rxn_id.astype(int)))
    if len(D) != len(d1_rows()) or any(rid[j] != r for r, j in d1_rows().itertuples(index=False)):
        stop("D1 manifest and reactions.csv differ")
    N = M[M.job_id.isin(set(new.job_id))]
    if len(N) != 105 or set(N.charge) != {"0"} or [int(x) for x in N.meta_rxn_id] != [J.C.META0 + int(j[2:]) for j in N.job_id]:
        stop("manifest rows of the 105 new reactions")
    M["kind"] = "D1"                                                # g2_deploy accepts kind D1 only (D1XG2 X-2)
    write_csv(ROOT / "inputs" / "d1x_g2_manifest.csv", M)
    moved = {p.name for p in (WRONG / "jobs").glob("*")}             # set aside by an earlier scan: not searched again
    write_csv(ROOT / "inputs" / "ids_v2.csv", new.loc[~new.job_id.isin(moved), ["job_id"]])
    link(ROOT / "g2ref" / "ts_templates", G2R / "ts_templates")
    link(ROOT / "g2ref" / "X182_d1_g2.parquet", G2R / "lf" / "X182_lf.parquet")
    (ROOT / "prof_empty").mkdir(parents=True, exist_ok=True)
    if any((ROOT / "prof_empty").iterdir()):
        stop(f"{ROOT}/prof_empty is not empty")
    old_networks()
    J.C.write_json(RES / "E_prep.json", dict(at=time.strftime("%F %T"), head=git("rev-parse", "HEAD").stdout.strip(), n_manifest=len(M),
                   v2_labels_exist=labels_exist(), v2_label_values_read=False, networks="15 sha256 = prereg_d1xv2.json"))
    print("prep ok", len(M), "manifest rows | v2 labels exist:", labels_exist())


def tag_of(folder, dipole="", skeleton=""):
    """(form, side) of an xTB transition state: form c, t, '' (none) or None (no file, or RDKit could not read it); side over,
    away, '' (none) or None"""
    try:
        r = json.loads((Path(folder) / "ts_result.json").read_text())
        form = r.get("ts_dipole_config")
    except (OSError, ValueError):
        return None, None
    try:
        side = ez_side.side(*ez_side.read_xyz((Path(folder) / "ts.xyz").read_text()), r["formed_pairs_ts"], dipole, skeleton)
    except (OSError, ValueError, KeyError):
        side = None
    return form, side


def wanted():
    """D1 rxn_id -> what the xTB structure must share with the DFT label: the side for a bare bent dipole, else the form; '' = nothing"""
    w = dict(family_forms())
    F = d1_fix()
    w.update(F.side[F.bare_dipole].to_dict())
    return w


def cmd_scan():
    fam, want_d1 = family_forms(), wanted()
    I = pd.read_csv(ROOT / "inputs" / "d1x_g2_manifest.csv", keep_default_na=False, dtype=str).set_index("job_id")
    rows = [dict(set="D1", job_id=j, rxn_id=int(r), want=want_d1[int(r)], src=str(G2R / "jobs" / j)) for r, j in d1_rows().itertuples(index=False)]
    has = set(pd.read_csv(SRES / "T_manifest_all.csv").rxn_id)
    F = pd.read_csv(SRES / "kfold" / "folds.csv").set_index("job_id")
    for j, v in v1_facts().iterrows():
        if v.same_form and v.zero_shift == v.zero_shift and F.at[j, "eligible"] and int(I.at[j, "meta_rxn_id"]) in has:
            src = next((p for p in (XG / "jobs" / j, XG / "add1" / "jobs" / j) if (p / "ts_result.json").is_file()), None)
            if src is None:
                stop(f"no xTB folder of the v1 row {j} under {XG}")
            rows.append(dict(set="v1", job_id=j, rxn_id=int(I.at[j, "meta_rxn_id"]), want=v.form, src=str(src)))
    for r in pd.read_csv(V2 / "rows_v2.csv").itertuples():
        d, rid = ROOT / "jobs" / r.job_id, int(I.at[r.job_id, "meta_rxn_id"])
        if (WRONG / "jobs" / r.job_id).is_dir():
            d = WRONG / "jobs" / r.job_id
        elif not (ROOT / "g2lf_final" / str(rid) / ".done").is_file():
            continue                                                # no autodE structure: no prediction for this row
        rows.append(dict(set="v2", job_id=r.job_id, rxn_id=rid, want=fam[int(r.rxn_XH)], src=str(d)))
    T = pd.DataFrame(rows)
    T["dipole"], T["skeleton"] = I.dipole.loc[T.job_id].to_numpy(), I.skeleton.loc[T.job_id].to_numpy()
    with ThreadPoolExecutor(16) as ex:
        T["form_xtb"], T["side_xtb"] = zip(*ex.map(tag_of, T.src, T.dipole, T.skeleton))
    got = np.where(T.want.isin(SIDES), T.side_xtb, T.form_xtb)
    T["state"] = np.where(~T.want.isin(FORMS + SIDES), "nothing to check", np.where(pd.isna(got) | (got == ""), "not read", np.where(got == T.want, "same", "other")))
    miss = T[(T.set == "D1") & T.form_xtb.isna() & ~T.src.map(lambda p: (Path(p) / "ts_result.json").is_file())]
    if len(miss):
        stop(f"{len(miss)} D1 rows without ts_result.json: {miss.job_id.tolist()[:5]}")
    want = set(int(x) for x in (HERE / "expected_d1.txt").read_text().split())
    got = set(T[(T.set == "D1") & (T.state == "other")].rxn_id)
    n = T.groupby(["set", "state"]).size().unstack(fill_value=0)
    print(n.to_string(), "\nD1: expected", len(want), "found", len(got), "only expected", sorted(want - got)[:10], "only found", sorted(got - want)[:10])
    if len(want ^ got) > 5 or ((T.set == "D1") & (T.state == "not read")).sum() > 20:
        stop("the D1 rows in the other form or on the other side are not the registered ones")
    todo = T[T.state.isin(["other", "not read"])]
    for r in todo[(todo.set == "v2") & ~todo.src.str.startswith(str(WRONG))].itertuples():
        for a, b in ((ROOT / "g2lf_final" / str(r.rxn_id), WRONG / "g2lf_final" / str(r.rxn_id)), (Path(r.src), WRONG / "jobs" / r.job_id)):
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(a), str(b))                             # out of the folders that the later stages read
    todo = todo.assign(src=[str(WRONG / "jobs" / j) if s == "v2" else p for j, s, p in zip(todo.job_id, todo.set, todo.src)])
    write_csv(SE / "todo.csv", todo[["job_id", "dipole", "skeleton", "want", "src", "set"]])
    T["bare"] = T.want.isin(SIDES)
    don = T[(T.set == "D1") & (T.form_xtb.isin(FORMS) | T.side_xtb.isin(SIDES))]
    write_csv(SE / "donors.csv", don[["job_id", "dipole", "skeleton", "form_xtb", "side_xtb", "bare", "src"]].rename(columns=dict(form_xtb="form", side_xtb="side", src="folder")))
    write_csv(RES / "forms.csv", T[["set", "job_id", "rxn_id", "dipole", "skeleton", "want", "form_xtb", "side_xtb", "state"]])
    print("to rebuild:", {f"{a}, {b}": int(k) for (a, b), k in todo.groupby(["set", np.where(todo.want.isin(SIDES), "side", "form")]).size().items()}, "| donors", len(don))


def cmd_status():
    T, todo = pd.read_csv(RES / "forms.csv", keep_default_na=False), set(pd.read_csv(SE / "todo.csv").job_id)

    def one(r):
        if r.job_id not in todo:
            return "kept"
        d = ROOT / "g2lf_final" / str(r.rxn_id)
        if (d / ".done").is_file():
            return "rebuilt" if r.want in tag_of(ROOT / "jobs" / r.job_id, r.dipole, r.skeleton) else "wrong"
        return "failed" if any(d.glob(".fail_*")) else "no_result"
    T["result"] = [one(r) for r in T.itertuples()]
    write_csv(RES / "forms.csv", T)
    n = T.groupby(["set", "result"]).size().unstack(fill_value=0)
    print(n.to_string())
    r = T[T.job_id.isin(todo)].result.value_counts()
    if r.get("no_result", 0) or r.get("wrong", 0):
        stop("rows without a result (submit build.slurm again: finished rows are skipped) or in the wrong form or on the wrong side")
    if r.get("rebuilt", 0) < 0.9 * len(todo):
        stop(f"only {r.get('rebuilt', 0)} of {len(todo)} rows rebuilt")


def cmd_gate():
    """The token stage stops when the run does not hold all 9 elements; that alone is no error (D1XG2 X-6)."""
    t = J.C.read_json(RES / "T_lf_check.json")
    a, b = t.get("gate", {}), t.get("tokens", {})
    ok = a.get("stop") is False and a.get("gate_rc") == 0 and bool(b) and b.get("tokens_rc") == 0 \
        and set(b.get("stop_reasons") or []) <= {"elements", "d_in"} and set(b.get("elements") or [0]) <= {1, 6, 7, 8, 9, 14, 16, 17, 35}
    n = len(pd.read_csv(RES / "fu2_lf" / "T_manifest.csv")) if ok else 0
    J.C.write_json(RES / "E_gate.json", dict(ok=ok, n_tokens=n, stop_reasons=b.get("stop_reasons"), elements=b.get("elements")))
    print("gate", ok, "tokens", n, "elements", b.get("elements"))
    if not ok:
        stop("token gates, see results/T_lf_check.json")


# ------------------------------------------------------------------ score of the 105 rows
def score_table(T, w):
    """T: job_id, core, side, NA_<c> (DFT), NA_<set>_<c>, NA_rule_<c>, NA_const_barrier"""
    y, core = T.NA_barrier, T.core
    A = {s: score_calls(y, T[f"NA_{s}_barrier"], core) for s in (*SETS, "rule")}
    a = A["TL"]["agreement"]
    h = mae_diff(y, T.NA_TL_barrier, T.NA_rule_barrier, core)
    rep = {s: score_error(y, T[f"NA_{s}_barrier"]) for s in (*SETS, "rule", "const")}
    rep["additive (NA = 0)"] = score_error(y, np.zeros(len(T)))
    return dict(
        A0=dict(verdict="판정 불가" if a is None else "통과" if a >= w["A0"]["pass_if_at_least"] else "불통과", **A["TL"]),
        H3=dict(verdict=J.verdict(h), mae_TL=rep["TL"]["mae"], mae_rule=rep["rule"]["mae"], **h),
        report_only=dict(calls={s: A[s] for s in (*SETS[1:], "rule")}, errors=rep,
                         by_side={k: {s: score_error(g.NA_barrier, g[f"NA_{s}_barrier"]) for s in (*SETS, "rule")} for k, g in T.groupby("side")},
                         TL_minus={s: mae_diff(y, T.NA_TL_barrier, T[f"NA_{s}_barrier"], core) for s in SETS[1:]},
                         channels={c: dict(mae_TL=score_error(T[f"NA_{c}"], T[f"NA_TL_{c}"])["mae"], mae_rule=score_error(T[f"NA_{c}"], T[f"NA_rule_{c}"])["mae"],
                                           target_not_confirmed=w["channel_targets_not_confirmed"][c]) for c in CH}))


def repair_na(T, C):
    """T: rows of v2_judge.na_table (job_id, E_, add_, NA_ per value); C: compare(). Strain and barrier put on the own form's zero"""
    T, C = T.copy(), C.loc[T.job_id]
    for c in SHIFTED:
        T[f"E_{c}"] = T[f"E_{c}"].to_numpy() - C.zero_shift.to_numpy()
        T[f"NA_{c}"] = T[f"NA_{c}"].to_numpy() + C.dNA.to_numpy()
        T[f"add_{c}"] = T[f"E_{c}"] - T[f"NA_{c}"]
    for k in ("form", "form_XH", "side", "side_XH", "side_HY", "side_HH"):
        T[k.replace("side", "fold")] = C[k].to_numpy()              # "side" is already the near or far side of the two aryl groups
    for k in ("same_form", "same_side", "clean"):
        T[k] = C[k].to_numpy()
    return T


def scored_rows():
    """D1X v2 rows that D1XV2 uses, repaired as in v1, with form and side of all their labels"""
    N = pd.read_csv(V2 / "rows_v2.csv", dtype=str, keep_default_na=False).set_index("job_id")
    D = pd.read_csv(V2RES / "V_na.csv")
    return repair_na(D, compare(label_facts(V2RES), N.loc[D.job_id, ["rxn_XH", "rxn_HY", "rxn_HH"]]))


# ------------------------------------------------------------------ H1: the primary test of D1XV2, amended before any new label
H1_SETS = ("primary_clean", "same_form", "all_rows")      # one form and one side; one form (D-39); all rows (D1XV2, D-38)


def near_far(T):
    """statistic and verdict of D1XV2 (v2_judge.py, unchanged) on the rows of T"""
    r, g = J.near_minus_far(T), T.groupby("side").NA_barrier
    return dict(verdict=J.verdict(r), **r, n={k: int(v) for k, v in g.size().items()}, mean_NA={k: float(v) for k, v in g.mean().items()})


def v1_h1():
    raw = J.v1_rows()
    T = repair_na(raw, v1_facts())
    return dict(primary_clean=near_far(T[T.clean]), same_form=near_far(T[T.same_form & T.NA_barrier.notna()]), all_rows=near_far(raw))


def cmd_h1():
    cmd_check()
    cmd_selftest()
    for f in ("V_verdict.json", "V_na.csv", "C_report.json", "geometries_d1x.tar.gz"):
        if not (V2RES / f).is_file():
            stop(f"{f} missing: D1XV2 step 5 first")
    if not J.C.read_json(V2RES / "C_report.json")["all_pass"]:
        stop("D1XV2 gates (C_report.json) not passed")
    D, V, every = scored_rows(), J.C.read_json(V2RES / "V_verdict.json"), near_far(pd.read_csv(V2RES / "V_na.csv"))
    if every["verdict"] != V["verdict"] or every["cores"] != V["main"]["cores"] \
            or (every["D"] is not None and max(abs(every[k] - V["main"][k]) for k in ("D", "lo", "hi")) > 1e-6):
        stop("V_na.csv does not give the verdict in V_verdict.json")
    U = D[D.clean]
    rows = [dict(dipole=d, side=s, used=len(g), other_form=int((~g.same_form).sum()), other_side=int((g.same_form & ~g.same_side).sum()), clean=int(g.clean.sum()))
            for (d, s), g in D.groupby([D.core.str.split("/").str[0], "side"])]
    out = dict(spec="docs/specs/D1XEZ.md 6", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), primary_clean=near_far(U),
               same_form=near_far(D[D.same_form & D.NA_barrier.notna()]), all_rows=every, rows_by_dipole_side=rows, zero_repaired=int((label_facts(V2RES).zero_shift > 0).sum()),
               dropped_rows=D.loc[~D.clean, ["job_id", "core", "side", "form", "form_XH", "fold", "fold_XH", "fold_HY", "fold_HH", "NA_barrier"]].to_dict("records"),
               report_only=dict(channels_clean={c: J.near_minus_far(U, f"NA_{c}") for c in CH3}), v1=v1_h1())
    J.C.write_json(RES / "H1_clean.json", out)
    write_csv(RES / "H1_rows.csv", D)
    show_h1(out)


def text(r):
    return "없음" if r["D"] is None else f"{r['D']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def show_h1(o):
    line = lambda r: f"가까운 쪽 - 먼 쪽 = {text(r)}, core {r['cores']}개 -> {r['verdict']} | 가까운 쪽 {r['n'].get('near', 0)}행, 먼 쪽 {r['n'].get('far', 0)}행"  # noqa: E731
    print("H1 주 판정 (E/Z형과 접근 방향이 모두 같은 행):", line(o["primary_clean"]))
    print("H1 나란히 적는 값 1 (E/Z형만 같은 행):", line(o["same_form"]))
    print("H1 나란히 적는 값 2 (D1XV2 등록 그대로, 모든 행):", line(o["all_rows"]))
    print("뺀 행 (형이 다름 + 접근 방향이 다름) / D1XV2가 쓴 행:",
          {f"{r['dipole']} {r['side']}": f"{r['other_form']}+{r['other_side']}/{r['used']}" for r in o["rows_by_dipole_side"]})
    print("보고만, 주 판정 행의 채널별 차이:", {c: text(v) for c, v in o["report_only"]["channels_clean"].items()})
    print("v1에서 같은 계산:", line(o["v1"]["primary_clean"]))


def cmd_score():
    cmd_h1()
    P = J.C.read_json(RES / "P_report.json")
    if J.C.sha256(RES / "pred_rows.csv") != P["sha256"]["pred_rows.csv"] or not committed(RES / "pred_rows.csv"):
        stop("pred_rows.csv is not the committed prediction")
    A, D = pd.read_csv(RES / "pred_rows.csv"), scored_rows()
    A = A[A.token]
    T = D[["job_id", "core", "side", "clean", *[f"{k}_{c}" for k in ("NA", "add") for c in CH]]].merge(
        A.drop(columns=["side", "dipole", "skeleton"]), on="job_id", suffixes=("", "_pred"))
    if max(float((T[f"add_{c}"] - T[f"add_{c}_pred"]).abs().max()) for c in CH) > 1e-6:
        stop("additive values of the two tables differ")
    S = T[T.clean].reset_index(drop=True)
    n = dict(rows=105, dft_used=len(D), dft_used_other_form_or_side=int((~D.clean).sum()), predicted=len(A), scored=len(S),
             scored_by_side=S.side.value_counts().to_dict())
    K = pd.read_csv(SRES / "kfold" / "folds.csv").set_index("job_id")
    seen = [bool(K.at[j, "eligible"]) and bool(v1_facts().same_form[j]) for j in S.v1_job_id]
    out = dict(spec="docs/specs/D1XEZ.md 6", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), n=n, v1_partner_in_TL_training=int(sum(seen)),
               predicted_before_labels=not P["v2_labels_exist"], **score_table(S, reg()),
               rows_left_out=T.loc[~T.clean, ["job_id", "side", "NA_barrier", "NA_TL_barrier"]].to_dict("records"))
    J.C.write_json(RES / "S_score.json", out)
    write_csv(RES / "S_score_rows.csv", T)
    show(out)


def show(o):
    a, h, r = o["A0"], o["H3"], o["report_only"]
    print("행:", o["n"])
    if a["agreement"] is not None:
        print(f"A0 {a['verdict']}: {a['n_right']}/{a['n_calls']} = {a['agreement']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}], 보류 {a['hold_share']:.2f}")
    print(f"H3 {h['verdict']}: MAE TL {h['mae_TL']:.2f}, 단순 규칙 {h['mae_rule']:.2f}, 차이 {text(h)}, core {h['cores']}개")
    print("보고만, 판정 일치:", {s: f"{c['n_right']}/{c['n_calls']}" for s, c in r["calls"].items()})
    print("보고만, 장벽 NA MAE:", {s: round(e["mae"], 2) for s, e in r["errors"].items()})
    print("보고만, TL과의 MAE 차이:", {s: text(v) for s, v in r["TL_minus"].items()})
    print("보고만, 채널 NA MAE (TL, 단순 규칙, 확인 전 목표):", {c: (round(v["mae_TL"], 2), round(v["mae_rule"], 2), v["target_not_confirmed"]) for c, v in r["channels"].items()})


if __name__ == "__main__":
    CMD = dict(check=cmd_check, selftest=cmd_selftest, prep=cmd_prep, scan=cmd_scan, status=cmd_status, gate=cmd_gate, h1=cmd_h1, score=cmd_score)
    if len(sys.argv) != 2 or sys.argv[1] not in CMD:
        raise SystemExit(__doc__)
    CMD[sys.argv[1]]()
````

### `analysis/d1x/ez/ez_model.py`

````python
#!/usr/bin/env python3
"""ez_model.py - D1XEZ (docs/specs/D1XEZ.md 5, 7): training with the corrected structures, with and without contact edges.

    python ez_model.py folders   # pairgnn env, CPU: $SE/tokens, data folders, checks
    python ez_model.py first     # pairgnn env, GPU: base and fold networks of both arms, choice, final TL, the 105 predictions
    python ez_model.py last      # pairgnn env, GPU, after the score is committed: one retraining with the new rows

Arms: plain = the PairGNN of pairgnn-share rel2, unchanged; contact = the same network whose layers also pass messages
between atoms of the two reactants that are not bonded and lie within 4 A, the range of the model's own distance basis
(constants.RBF_MAX_ANGSTROM), with weights of their own.
Training = rel2 and D1XT: base network m on D1 (6 layers x 64, 97 epochs, seed 20261019 + m), then 20 epochs on D1 + interior
rows (learning rate 1e-4, 20 % interior pairs: the cell that D1XT chose in all four folds). Finished networks are kept, so the
same job can be submitted again.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ez_run as R  # noqa: E402
import kfold_x as KX  # noqa: E402
import transfer_x as TX  # noqa: E402

KX.rel2_imports()                                                   # stops unless the clone is the registered commit
import make_tables as MT  # noqa: E402
import torch  # noqa: E402
from pairgnn import constants as K  # noqa: E402
from pairgnn import model as PM  # noqa: E402
from pairgnn import training as T  # noqa: E402
from pairgnn.data import Dataset, Reactions  # noqa: E402
from torch import nn  # noqa: E402

RES, SE, J, CH, CH3 = R.RES, R.SE, R.J, R.CH, R.CH3
OLD_TOKENS, TOKENS, DATA, NETS = KX.TOK_ALL, SE / "tokens", SE / "data", SE / "models"
ARMS, SEEDS = ("plain", "contact"), range(5)
CELL = dict(c=6, eta=1e-4, epochs=20, rho=0.2)                      # D1XT T_choice.json, outer (checked in cmd_first)
RHOS = (0.2, 0.5, 1.0)                                              # interior share of the pairs, for the last retraining
FRAG_B = len(K.ELEMENTS) + K.FLAG_COLUMNS.index("frag_B")
TOL_REPRO = 1e-3                                                    # kcal/mol


# ------------------------------------------------------------------ the two networks
class ContactLayer(PM.MessagePassing):
    """MessagePassing with a second sum over the contact pairs: h' = LN(h + MLP_u([h || m_bond + m_contact]))"""

    def __init__(self, width, dropout=K.DROPOUT):
        super().__init__(width, dropout)
        self.contact = PM.MessagePassing(width, dropout)
        del self.contact.update, self.contact.norm                  # only its message is used

    @staticmethod
    def message(layer, h, xi_basis, pairs):
        pre = layer.w_h(h).unsqueeze(1) + layer.w_e(layer.bond_distance(xi_basis))
        return (layer.w_o(pre) * pairs.unsqueeze(-1).to(h.dtype)).sum(2)

    def forward(self, h, d, bonded, contact):
        xi = PM.radial_basis(d)
        m = self.message(self, h, xi, bonded) + self.message(self.contact, h, xi, contact)
        return self.norm(h + self.update(torch.cat([h, m], -1)))


class ContactPairGNN(PM.PairGNN):
    def __init__(self, n_layers, width, **kw):
        super().__init__(n_layers, width, **kw)
        self.layers = nn.ModuleList([ContactLayer(width) for _ in range(n_layers)])

    def encode(self, batch):
        """PairGNN.encode with the contact pairs handed to every layer"""
        mask = batch["mask"]
        real = mask.unsqueeze(2) & mask.unsqueeze(1)
        bonded = batch["bonds"] & real
        d = PM.distances(batch["positions"])
        side = batch["atom_features"][..., FRAG_B] > 0.5
        contact = real & ~bonded & (side.unsqueeze(2) != side.unsqueeze(1)) & (d <= K.RBF_MAX_ANGSTROM)
        h = self.init(batch["atom_features"])
        for layer in self.layers:
            h = layer(h, d, bonded, contact)
        w = mask.unsqueeze(-1).to(h.dtype)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, K.ATTENTION_MASK)
        alpha = torch.softmax(scores, dim=1) * mask.to(h.dtype)
        return torch.cat([(h * w).sum(1), (alpha.unsqueeze(-1) * h).sum(1), self.global_linear(batch["global_features"])], -1)


def use(arm):
    """the class that fit and load_model of pairgnn.training build"""
    T.PairGNN = ContactPairGNN if arm == "contact" else PM.PairGNN


# ------------------------------------------------------------------ rows and data folders
def interior(with_v2=False):
    """same-form interior rows with a token and at least one reference; index job_id. A reference on the other side of the ring stays:
    the token shows its side, and both labels of the pair have the same zero"""
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False).set_index("job_id")
    gone = set(F[F.result == "failed"].rxn_id) | R.unknown_zero()
    V = R.anchors_v1()[["meta_rxn_id", "core", "rxn_XH", "rxn_HY"]].copy()
    V = V[V.index.isin(F.index[(F.set == "v1") & (F.result != "failed")])]
    V["fold"], V["set"] = pd.read_csv(TX.KRES / "folds.csv").set_index("job_id").fold.loc[V.index], "v1"
    if with_v2:
        S = R.scored_rows()
        ok = set(S[S.same_form & S.NA_barrier.notna()].job_id) & set(F.index[(F.set == "v2") & (F.result != "failed")])
        N = pd.read_csv(R.V2 / "rows_v2.csv", dtype=str).set_index("job_id")
        N = N[N.index.isin(ok)]
        N["fold"] = pd.read_csv(TX.KRES / "folds.csv").set_index("job_id").fold.loc[N.v1_job_id].to_numpy()    # a cell in one fold
        N["meta_rxn_id"], N["core"], N["set"] = F.rxn_id.loc[N.index].astype(str), N.dipole + "/" + N.skeleton, "v2"
        V = pd.concat([V, N[V.columns]])
    for a in ("rxn_XH", "rxn_HY"):
        V[a] = V[a].where(~V[a].isin({str(g) for g in gone}), "")   # a reference whose structure could not be rebuilt
    V["meta_rxn_id"] = V.meta_rxn_id.astype(int)
    V["evaluated"] = (V.rxn_XH != "") & (V.rxn_HY != "")
    return V[(V.rxn_XH != "") | (V.rxn_HY != "")]


def labels(with_v2=False):
    """the interior labels, azomethine ylides measured from the reactant of their own form"""
    f = [R.D1X / "results", *([R.V2RES] if with_v2 else [])]
    lab = {r["job_id"]: r for d in f for r in json.loads((d / "labels_d1x.json").read_text())}
    three, z = pd.concat([pd.read_parquet(d / "labels_d1x_3ch.parquet") for d in f]), pd.concat([R.label_facts(d).zero_shift for d in f])
    for j, v in z[z != 0].items():
        lab[j] = dict(lab[j], d1_kcal=lab[j]["d1_kcal"] - v, barrier_kcal=lab[j]["barrier_kcal"] - v)
    for c in R.SHIFTED:
        three[c] = three[c] - three.job_id.map(z)
    return lab, three.set_index("meta_rxn_id")


def token_table():
    """n_atoms and sha256 of the interior tokens: D1XG2, replaced by the rebuilt ones"""
    A, N = pd.read_csv(TX.RES / "T_manifest_all.csv"), pd.read_csv(RES / "fu2_lf" / "T_manifest.csv")
    A = pd.concat([A[(A.rxn_id >= R.ID3) & ~A.rxn_id.isin(N.rxn_id)], N])
    return A.set_index("rxn_id", drop=False)


def build(name, jobs, V, with_v2=False):
    """D1XK's own folder builder and checks, pointed at the corrected D1 tables and tokens"""
    lab, three = labels(with_v2)
    KX.SK, KX.BASE, KX.TOK_ALL = SE, DATA / "D1", TOKENS
    KX.BASE_PAIRS = json.loads((RES / "M_folders.json").read_text())["n_pairs_D1"]
    info = KX.build_folder(name, sorted(jobs), lab, V, V, token_table(), MT)
    chk = KX.k1_checks(name, info, three)
    if not (chk["a_ok"] and chk["b_ok"] and chk["c_ok"]):
        R.stop(f"data folder {name}: {chk}")
    return dict(n_add=info["n_add"], n_reactions=chk["n_reactions"], n_pairs=chk["n_pairs"])


def atoms(k):
    """element, side and place in the reaction of every atom; the two ends of a reactant are not told apart, because the token
    numbers them by the shorter forming bond"""
    b = k["bin"]
    return np.column_stack([k["Z"], b[:, 0], b[:, 2], b[:, [1, 3]].max(1), b[:, [4, 5]].max(1)])


def cmd_folders():
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False)
    new = pd.read_csv(RES / "fu2_lf" / "T_manifest.csv").set_index("rxn_id")
    need = set(F[(F.result == "rebuilt") | ((F.set == "v2") & (F.result == "kept"))].rxn_id)
    lost = need - set(new.index)                                    # a structure whose token was refused counts as failed
    F.loc[F.rxn_id.isin(lost), "result"] = "failed"
    R.write_csv(RES / "forms.csv", F)
    gone, made, zero = set(F[F.result == "failed"].rxn_id) | R.unknown_zero(), set(F[F.result == "rebuilt"].rxn_id), R.d1_fix().zero_shift
    if set(new.index) - need:
        R.stop("tokens of rows that are not in forms.csv")
    TOKENS.mkdir(parents=True, exist_ok=True)
    old = sorted(int(p.stem) for p in OLD_TOKENS.glob("*.npz"))
    for r in sorted((set(old) | set(new.index)) - gone):
        src = R.ROOT / "fu2" / "tokens" / f"{r}.npz" if r in new.index else OLD_TOKENS / f"{r}.npz"
        if r in new.index:
            if J.C.sha256(src) != new.sha256[r]:
                R.stop(f"{src} differs from T_manifest.csv")
            if r in made and (OLD_TOKENS / src.name).exists():      # the same molecule in the same atom order
                if not np.array_equal(*(atoms(np.load(p / src.name)) for p in (OLD_TOKENS, src.parent))):
                    R.stop(f"atoms of the rebuilt token {r} differ from the earlier token")
        R.link(TOKENS / src.name, src)
    base = R.BASE
    for f, col in (("reactions.csv", 0), ("tokens.csv", 0), ("families.csv", -1)):
        head, *lines = (base / f).read_text().splitlines()
        rid = lambda s: int(s.split(",")[col])  # noqa: E731,B023
        lines = [s for s in lines if rid(s) not in gone]
        if f == "reactions.csv":                                    # d1 = distortion of the dipole, the strain part that holds its reactant
            at = [head.split(",").index(c) for c in ("d1", "barrier")]
            lines = [",".join(repr(float(v) - float(zero[rid(s)])) if k in at else v for k, v in enumerate(s.split(","))) if zero.get(rid(s), 0) else s for s in lines]
        if f == "tokens.csv":
            lines = [f"{rid(s)},{new.n_atoms[rid(s)]},{new.sha256[rid(s)]}" if rid(s) in made else s for s in lines]
        KX.write_atomic(DATA / "D1" / f, "\n".join([head, *lines]) + "\n")
    for f in ("cores.csv", "global_features.csv"):
        KX.write_atomic(DATA / "D1" / f, (base / f).read_bytes())
    ds = Dataset(DATA / "D1", TOKENS)
    have = pd.read_csv(DATA / "D1" / "reactions.csv").set_index("rxn_id")
    if np.abs(have.barrier - R.d1_table().barrier.loc[have.index]).max() > 1e-9:
        R.stop("barriers of the corrected D1 table differ from ez_run.d1_table")
    out = dict(at=time.strftime("%F %T"), dropped=sorted(int(g) for g in gone), n_rebuilt=len(made), n_zero_repaired=int((zero > 0).sum()), n_reactions_D1=len(ds.rxn_ids),
               n_pairs_D1=len(ds.pairs(ds.rxn_ids)))
    J.C.write_json(RES / "M_folders.json", out)
    V = interior()
    for f in KX.FOLDS:
        out[f"K4_{f}"] = dict(build(f"K4_{f}", V.index[V.fold != f], V), n_eval=int(((V.fold == f) & V.evaluated).sum()))
    out["K1"] = build("K1", V.index, V)
    J.C.write_json(RES / "M_folders.json", out)
    print(json.dumps(out))


# ------------------------------------------------------------------ training and prediction
def base_net(arm, m):
    """rel2's own final training on the corrected D1"""
    out = NETS / f"D1_{arm}" / f"seed{m}"
    if not (out / "final.json").is_file():
        use(arm)
        T.train_final(dataset("D1"), TX.setting(), out, seeds=[K.SEED + m], log_every=20)
        print(f"[ez] {out} done", flush=True)
    return out / "final_seed0.pt"


_ds = {}


def dataset(name):
    if name not in _ds:
        _ds.clear()
        _ds[name] = Dataset(DATA / name, TOKENS)
    return _ds[name]


def tune(arm, m, folder, rho):
    use(arm)
    return TX.fine_tune(dataset(folder), base_net(arm, m), K.SEED + m, CELL["epochs"], rho, CELL["eta"], log_every=0)


def tl_net(arm, m, folder, rho, name):
    out = NETS / name / f"seed{m}"
    if not (out / "final.json").is_file():
        fitted, rec = tune(arm, m, folder, rho)
        TX.save_net(out, fitted, K.SEED + m, dict(arm=arm, rho=rho, eta=CELL["eta"], start=f"D1_{arm}/seed{m}"), rec, dataset(folder))
        print(f"[ez] {out} done", flush=True)
    return out / "final_seed0.pt"


def pairs_of(V):
    """(row, reference) pairs of interior rows"""
    P = pd.concat([pd.DataFrame(dict(job_id=V.index, i_rxn=V.meta_rxn_id.astype(int), j_rxn=V[a])) for a in ("rxn_XH", "rxn_HY")])
    P = P[P.j_rxn.astype(str) != ""]
    return P.assign(j_rxn=P.j_rxn.astype(int)).reset_index(drop=True)


def run_net(model, scaler, P, tokens):
    rx = Reactions(set(P.i_rxn) | set(P.j_rxn), tokens)
    y = PM.predict(model, scaler.target_scale, scaler.tensors(rx, T.DEVICE), [rx.row_of[i] for i in P.i_rxn], [rx.row_of[j] for j in P.j_rxn])
    return P.assign(**{c: y[:, k] for k, c in enumerate(CH)})


def estimate(P):
    """e_c = 1/2 sum over the two references j of (E_c(j) + y_c(r - j)); barrier = sum of the three channels"""
    D1 = R.d1_table()
    Q = P.assign(**{c: P[c].to_numpy() + D1.loc[P.j_rxn, c].to_numpy() for c in CH3})
    E = Q.groupby("job_id")[list(CH3)].mean()
    return E.assign(barrier=E.sum(axis=1))


def fold_predictions(arm, rho, V, prefix, where):
    """held-out estimate of every row with two references: mean of the five networks trained without its fold"""
    ev, out = V[V.evaluated], []
    for f in KX.FOLDS:
        P = pairs_of(ev[ev.fold == f])
        for m in SEEDS:
            csv = where / f"{f}_seed{m}.csv"
            if not csv.is_file():
                fitted, _ = tune(arm, m, f"{prefix}_{f}", rho)
                R.write_csv(csv, run_net(fitted.model, fitted.scaler, P, TOKENS))
                print(f"[ez] {csv} done {fitted.seconds:.0f} s", flush=True)
            out.append(estimate(pd.read_csv(csv)).assign(m=m))
    return pd.concat(out).groupby("job_id")[list(CH)].mean().loc[ev.index]


def truth(V, with_v2=False):
    return labels(with_v2)[1].loc[V.meta_rxn_id, list(CH)].set_axis(V.index)


def cmd_first():
    c = json.loads((TX.TRES / "T_choice.json").read_text())["outer"]
    if any({k: c[f][k] for k in CELL} != CELL for f in KX.FOLDS):
        R.stop(f"D1XT choices {c} != {CELL}")
    TX.check_gpu()
    use("plain")
    reproduce(R.old_networks())
    V = interior()
    ev = V[V.evaluated]
    est = {a: fold_predictions(a, CELL["rho"], V, "K4", SE / "pred" / a) for a in ARMS}
    y = truth(ev)
    old = pd.read_csv(TX.TRES / "per_reaction.csv").set_index("job_id").loc[ev.index]
    W = pd.DataFrame(dict(core=ev.core, fold=ev.fold, y_barrier=y.barrier, before=old.F_est_barrier))
    out = dict(spec="docs/specs/D1XEZ.md 5", n=len(ev), channels={}, note="held-out rows; before = D1XT (F), the same rows")
    ae = {}
    for ch in CH:
        ae[ch] = dict(before=old[f"F_ae_{ch}"], **{a: (est[a][ch] - y[ch]).abs() for a in ARMS})
        out["channels"][ch] = {k: float(v.mean()) for k, v in ae[ch].items()}
    for a in ARMS:
        W[a] = est[a].barrier

    def diff(a, b, ch="barrier"):
        g = (ae[ch][a] - ae[ch][b]).groupby(ev.core)
        return J.interval(g.sum(), g.size())
    out["plain_minus_before"], out["contact_minus_plain"] = ({c_: diff(*p, c_) for c_ in CH} for p in (("plain", "before"), ("contact", "plain")))
    mae = out["channels"]["barrier"]
    out["chosen"] = arm = "contact" if mae["contact"] < mae["plain"] else "plain"
    J.C.write_json(RES / "M_compare.json", out)
    R.write_csv(RES / "M_compare_rows.csv", W.reset_index())
    print(json.dumps(out, indent=1), flush=True)
    nets = {"TL": [tl_net(arm, m, "K1", CELL["rho"], "TL") for m in SEEDS], "D1": [base_net(arm, m) for m in SEEDS]}
    predict_new(arm, nets)


def reproduce(old):
    """the stored v1 predictions of the earlier networks, from the earlier tokens"""
    P = pd.read_csv(KX.PAIRS)
    worst = {}
    for s, folder in (("TL_old", R.ST / "pred" / "TL"), ("rel2", R.ST / "pred" / "lam0")):
        for m, f in enumerate(old[s]):
            q = run_net(*T.load_model(f, T.DEVICE)[:2], P[["i_rxn", "j_rxn"]], OLD_TOKENS)
            ref = P[["i_rxn", "j_rxn"]].merge(pd.read_csv(folder / f"seed{m}.csv"), on=["i_rxn", "j_rxn"], how="left")
            worst[f"{s}_{m}"] = float(np.abs(q[list(CH)].to_numpy() - ref[list(CH)].to_numpy()).max())
    if not all(v <= TOL_REPRO for v in worst.values()):              # NaN (a missing pair) also stops
        R.stop(f"stored v1 predictions not reproduced within {TOL_REPRO}: {worst}")
    print("reproduction", max(worst.values()), flush=True)


def predict_new(arm, nets):
    N = pd.read_csv(R.V2 / "rows_v2.csv")
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False).set_index("job_id")
    ok = F.index[(F.set == "v2") & (F.result != "failed")]
    gone = set(F[F.result == "failed"].rxn_id) | R.unknown_zero()
    N["token"] = N.job_id.isin(ok) & ~N.rxn_XH.isin(gone) & ~N.rxn_HY.isin(gone)
    U = N[N.token].reset_index(drop=True)
    U["meta_rxn_id"] = F.rxn_id.loc[U.job_id].astype(int).to_numpy()
    D1 = R.d1_table()
    X = pd.concat([U, R.anchors_table(D1, [tuple(t) for t in U[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)])], axis=1)
    P = pairs_of(U.set_index("job_id"))
    every = []
    for s, files in {**nets, **R.old_paths()}.items():
        use(arm if s in nets else "plain")
        each = []
        for m, f in enumerate(files):
            q = run_net(*T.load_model(f, T.DEVICE)[:2], P, TOKENS)
            every.append(q.assign(net=s, m=m))
            each.append(estimate(q).assign(m=m))
        e = pd.concat(each).groupby("job_id")[list(CH)]
        mean, sd = e.mean().loc[X.job_id], e.std(ddof=0).loc[X.job_id]
        for c in CH:
            X[f"NA_{s}_{c}"] = mean[c].to_numpy() - X[f"add_{c}"]
        X[f"sd_{s}"] = sd.barrier.to_numpy()
    X["group"] = X.side
    D, w = R.rule_x(X), R.reg()["rule"]["coef"]
    for c in CH:
        X[f"NA_rule_{c}"] = D[c] @ np.array(w[c])
    X["NA_const_barrier"] = X.side.map(J.RULE_NA)
    for s in ("TL", "rule"):
        X[f"call_{s}"] = R.call(X[f"NA_{s}_barrier"].to_numpy())
    X = N[["order_rank", "job_id", "token"]].merge(X.drop(columns=["order_rank", "token", "group"]), on="job_id", how="left")
    R.write_csv(RES / "pred_pairs.csv", pd.concat(every))
    R.write_csv(RES / "pred_rows.csv", X)
    n = {s: X[f"call_{s}"].value_counts().to_dict() for s in ("TL", "rule")}
    J.C.write_json(RES / "P_report.json", dict(spec="docs/specs/D1XEZ.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), arm=arm,
                   head=R.git("rev-parse", "HEAD").stdout.strip(), job=os.environ.get("SLURM_JOB_ID"), n_rows=len(N), n_predicted=len(U),
                   by_side=U.side.value_counts().to_dict(), calls=n, v2_labels_exist=R.labels_exist(), v2_label_values_read=False,
                   networks={str(f.relative_to(SE)): J.C.sha256(f) for v in nets.values() for f in v},
                   sha256={f: J.C.sha256(RES / f) for f in ("pred_rows.csv", "pred_pairs.csv")}))
    print("predicted", len(U), "of", len(N), "| calls", n, "| v2 labels exist:", R.labels_exist())


def cmd_last():
    """after the exam: v1 + the new same-form rows; the interior share is chosen on held-out folds"""
    if not R.committed(RES / "S_score.json"):
        R.stop("S_score.json is not committed: the 105 rows are an exam first")
    TX.check_gpu()
    arm = json.loads((RES / "M_compare.json").read_text())["chosen"]
    V = interior(with_v2=True)
    ev = V[V.evaluated]
    folders = {f: build(f"V4_{f}", V.index[V.fold != f], V, True) for f in KX.FOLDS}
    folders["V1"] = build("V1", V.index, V, True)
    y = truth(ev, True)
    A = pd.DataFrame({r: (fold_predictions(arm, r, V, "V4", SE / "pred" / f"last_{r}").barrier - y.barrier).abs() for r in RHOS})
    best = {f: A[ev.fold != f].mean().idxmin() for f in KX.FOLDS}    # share for fold f chosen on the other three folds
    final = float(A.mean().idxmin())
    nested = pd.concat([A.loc[ev.fold == f, best[f]] for f in KX.FOLDS])
    out = dict(spec="docs/specs/D1XEZ.md 7", arm=arm, n_train=V.set.value_counts().to_dict(), n_eval=len(ev), folders=folders,
               mae_by_share={str(r): float(A[r].mean()) for r in RHOS}, chosen_per_fold=best, chosen=final, mae_chosen_on_other_folds=float(nested.mean()),
               by_set={s: {str(r): float(A.loc[ev.set == s, r].mean()) for r in RHOS} for s in ("v1", "v2")})
    files = [tl_net(arm, m, "V1", final, "TL_final") for m in SEEDS]
    out["networks"] = {str(f.relative_to(SE)): J.C.sha256(f) for f in files}
    J.C.write_json(RES / "L_final.json", out)
    R.write_csv(RES / "L_final_rows.csv", A.rename(columns=str).assign(set=ev.set, fold=ev.fold, core=ev.core).reset_index())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    CMD = dict(folders=cmd_folders, first=cmd_first, last=cmd_last)
    if len(sys.argv) != 2 or sys.argv[1] not in CMD:
        raise SystemExit(__doc__)
    CMD[sys.argv[1]]()
````

### `analysis/d1x/ez/ez_build.py`

````python
#!/usr/bin/env python3
r"""ez_build.py - D1XEZ: xTB transition states in the wanted E/Z form, or on the wanted side for a bare bent dipole (D1 run environment, as analysis/deploy/g2_deploy.py).

    python ez_build.py one  <job_id> <cores> --todo todo.csv --donors donors.csv --manifest m.csv --out <root>
    python ez_build.py pool <n_parallel> <cores> --todo ... --donors ... --manifest ... --out <root>     # exit 2 = submit again

Same flow, same folders and same later stages as g2_deploy.py (stereo check, reference step, finalize_lf, keep_small). Only the
transition-state search is new, because autodE takes the form and the side from the product conformer and neither can be asked for:
  0 wanted (todo.csv): c or t = the E/Z form of the dipole; over or away = the side of its middle atom (ez_side.py), for a dipole
    without substituent, which has no form;
  1 donors: xTB transition states of the same dipole and skeleton that have it (donors.csv), most common atoms first; if none
    fits, the same dipole and skeleton letter with another substitution pattern (A, Ap, AppE, AppZ);
  2 ez_graft.graft puts the row's own substituents on the donor; starts with the wrong form, side or product stereochemistry are left out;
  3 GFN2-xTB / ALPB(water) relaxes each start with the two forming bonds held at the row's own earlier lengths;
  4 ORCA OptTS + Freq at XTB2 ALPB(water), with the keywords and the %geom blocks of D1G2 (forming bonds as modify_internal), for the two lowest (up to six
    while none has passed; then once more from starts held at the donor's lengths);
  5 run_ts.analyse (the gates of D1 and D1G2) + form or side = wanted + product stereochemistry; the lowest one that passes is kept.
No label value is read: form and side say which reaction it is (todo.csv). Atom order = the row's earlier xTB transition state.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                    # analysis/d1x/ez
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "analysis" / "deploy")]
import g2_deploy as GD  # noqa: E402                         setup, check_manifest, stage_stereo, copy_templates
import ez_graft as G  # noqa: E402
import ez_side  # noqa: E402

C = GD.C
N_DONORS, N_TRY = 3, 40                                   # donors used, donors tried
N_TS, MAX_TS = 2, 6                                       # ORCA searches per row: always, and while none has passed
HEADER = "! OptTS Freq XTB2 ALPB(water){block}\n{modify}%pal nprocs {n} end\n%maxcore {m}\n"   # modify = one modify_internal block per forming bond, as autodE wrote for D1G2 (D-40)


def read_ts(fr, pc, folder):
    """an xTB transition state of a D1G2 / g2_deploy job folder as ez_graft.TS (covalent bonds inside the two fragments)"""
    r = json.loads((Path(folder) / "ts_result.json").read_text())
    syms, X = pc.read_xyz(Path(folder) / "ts.xyz")
    A = set(int(i) for i in r["A_idx"])
    adj, _ = fr.bond_matrix(syms, X)
    n = len(syms)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j] and (i in A) == (j in A)]
    return G.TS(syms, X, bonds, r["formed_pairs_ts"]), sorted(A), r


def starts(t, A, old, want, donors, fr, pc, su, sc, mapped, product, side):
    """[(donor job, X)] start geometries with the wanted form or side with the product's stereochemistry, from the best donors;
    donors = [[(job, folder)], ...], a later list is used only if the lists before it gave no start"""
    _, bb, dip = su.dipole_backbone(mapped)               # not from ts_result.json, where a row that RDKit could not read lacks it
    q = int(old.get("charge_dipole") or 0)
    bonds = t.bonds | set(t.forms)

    def keep(X):
        try:
            tag = side(t.syms, X) if want in ez_side.SIDES.values() else su.config_tags(su.xyz_block_from_atoms([t.syms[i] for i in A], X[A]), dip, bb, q)[0]
        except Exception:                                 # noqa: BLE001  (a start that cannot be read is no start)
            return False
        return tag == want and sc.perceive(t.syms, X, bonds, product)["status"] == "match"

    used, out = [], []
    for tier in donors:                                   # same skeleton first; the other substitution patterns only if needed
        pool = []
        for job, folder in tier:
            try:
                d = read_ts(fr, pc, folder)[0]
            except (OSError, ValueError, KeyError):
                continue
            pool.append((-G.n_common(t, d), job, d))
        for nc, job, d in sorted(pool, key=lambda p: p[:2])[:N_TRY]:
            S = G.graft(t, d, keep=keep) if nc <= -5 else []
            if S:
                used.append(dict(job_id=job, common_atoms=-nc, starts=len(S)))
                out += [(job, X) for _, X in S]
            if len(used) >= N_DONORS:
                break
        if used:
            break
    return used, out, keep


def search(GA, cfg, job, jd, cores, want, src, donors, res, core):
    """fills res and writes ts.xyz; RT.StageFail when no candidate passes; core = (dipole, skeleton)"""
    pc, RT, OD = GA.pc, GA.RT, GA.OD
    fr, _ = pc.import_repo_modules(cfg)
    sys.path.insert(0, str(GA.G.D1_RUN))
    import stereo_check as sc
    su = RT.su
    t, A, old = read_ts(fr, pc, src)

    def side(syms, X):
        return ez_side.side(syms, X, t.forms, *core)
    used, pool, keep = starts(t, A, old, want, donors, fr, pc, su, sc, job["mapped_smiles"], job["product_smiles"], side)
    log = dict(want=want, source=str(src), before=[old.get("ts_dipole_config"), side(t.syms, t.xyz)], donors=used, n_starts=len(pool), relaxed=[], candidates=[])
    res["ez"] = log
    if not pool:
        raise RT.StageFail("no start geometry with the wanted form or side")
    wd, reacs = jd / "ts", [pc.read_xyz(Path(src) / f"r_{x}_autode.xyz") for x in ("dipole", "dipolarophile")]
    own = [float(np.linalg.norm(t.xyz[i] - t.xyz[j])) for i, j in t.forms]
    best = None                                           # (energy, folder, ts_result fields)
    for name, lengths in (("own", own), ("donor", None)):  # held at the row's own earlier forming lengths; if nothing passes,
        with ThreadPoolExecutor(cores) as ex:              # at the donor's
            H = list(ex.map(lambda k: G.hold(t.syms, pool[k][1], t.forms, int(job["charge"]), wd / f"{name}{k}", lengths),
                            range(len(pool))))
        U = [(e, X) for e, X in G.distinct([h for h in H if h]) if keep(X)]
        log["relaxed"].append(dict(held=name, n=sum(h is not None for h in H), n_distinct=len(U)))
        for k, (e, X) in enumerate(U[:MAX_TS]):
            if k >= N_TS and best is not None:
                break
            d = wd / f"opt_{name}{k}"
            d.mkdir(parents=True, exist_ok=True)
            OD.write_inp(d / "ts.inp", HEADER.format(block=cfg["ts_stage"]["orca_optts_block"], modify=OD.modify_blocks(t.forms), n=cores, m=cfg["maxcore_mb"]), t.syms,
                         X, charge=int(job["charge"]), mult=int(job["mult"]))
            text = OD.run(cfg, d / "ts.inp").read_text(errors="replace")
            rec = dict(name=d.name, start_eh=e, e_ts_eh=OD.last_fspe(text), fail=None)
            log["candidates"].append(rec)
            if not (OD.terminated(text) and OD.opt_converged(text) and (d / "ts.hess").is_file()):
                rec["fail"] = "ORCA OptTS did not finish"
                continue
            ts = pc.read_xyz(d / "ts.xyz")
            imag, mode = OD.imag_and_mode(d / "ts.hess")
            r = dict(res)
            try:
                RT.analyse(cfg, job, d, r, dict(ts=ts, reacs=reacs, prod=None, imag=imag, mode=mode), fr)
                got = side(*ts) if want in ez_side.SIDES.values() else r.get("ts_dipole_config")
                if got != want:
                    raise RT.StageFail(f"form or side after the search is {got}")
                if not keep(ts[1]):
                    raise RT.StageFail("product stereochemistry after the search")
            except RT.StageFail as err:
                rec["fail"] = str(err)
                continue
            if best is None or rec["e_ts_eh"] < best[0]:
                best = (rec["e_ts_eh"], d, r)
        if best is not None:
            break
    if best is None:
        raise RT.StageFail("no candidate passed: " + "; ".join(str(c["fail"]) for c in log["candidates"]))
    log["kept"] = best[1].name
    res.update(best[2])
    pc.write_xyz(jd / "ts.xyz", *pc.read_xyz(best[1] / "ts.xyz"), f"{job['job_id']} TS")
    for x in ("dipole", "dipolarophile"):
        shutil.copy(best[1] / f"r_{x}_autode.xyz", jd / f"r_{x}_autode.xyz")


def stage_ts(GA, cfg, job, jd, cores, want, src, donors, core):
    pc, RT = GA.pc, GA.RT
    res = dict(job_id=job["job_id"], kind=job["kind"], ts_id=job["ts_id"], rxn_smiles=job["rxn_smiles"], engine="graft + ORCA OptTS",
               dry_xtb=False, level="XTB2 ALPB(water)", n_cores=cores, code="analysis/d1x/ez/ez_build.py")
    t0, fail = time.time(), None
    try:
        search(GA, cfg, job, jd, cores, want, src, donors, res, core)
    except RT.StageFail as e:
        fail = str(e)
    except Exception as e:                                # noqa: BLE001
        res["traceback"], fail = traceback.format_exc(), f"{type(e).__name__}: {e}"
    res.update(wall_s=time.time() - t0, attempts=[dict(attempt=1, wall_s=time.time() - t0, fail=fail)])
    pc.write_json(jd / "ts_result.json", res)
    pc.mark_fail(jd, "ts", fail) if fail else pc.mark_done(jd, "ts")
    return fail is None


def tables(a):
    import pandas as pd
    todo = pd.read_csv(a.todo, dtype=str).set_index("job_id")
    don = pd.read_csv(a.donors, dtype=str)
    return todo, don


def cmd_one(a):
    import yaml
    M = GD.setup(a.out)
    GA, FL, root = M["GA"], M["FL"], M["root"]
    GD.copy_templates(root)
    manifest, T, cores = GD._abs(a.manifest), a.job_id, int(a.cores)
    todo, don = tables(a)
    w = todo.loc[T]
    job = GA.pc.load_job(T, manifest)
    fin, rk = root / "g2lf_final", FL.rxn_key(job)
    if FL.marker(fin / str(rk)) is not None:
        print(f"{T}: final exists, skip", flush=True)
        return 0
    os.environ["SLURM_CPUS_PER_TASK"] = os.environ["OMP_NUM_THREADS"] = str(cores)
    local = GD._abs(os.environ.get("TMPDIR", "/tmp")) / f"d1ez_{os.getpid()}"
    cfg = yaml.safe_load(Path(GA.CONFIG).read_text())
    cfg["scratch"] = str(local)
    os.environ.setdefault("XTB_BIN", str(cfg["xtb_bin"]))
    local.mkdir(parents=True, exist_ok=True)
    cfg_path = local / "config_ez.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    jd = GA.pc.job_dir(cfg, T)
    by_side = w.want in ez_side.SIDES.values()
    d = don[(don.dipole == w.dipole) & (don.side if by_side else don.form).eq(w.want) & (don.job_id != T) & (don.skeleton.str[0] == w.skeleton[0])]
    near, bare = d.skeleton == w.skeleton, d.bare == "True"              # a bare dipole first takes a bare donor
    tiers = [list(x[["job_id", "folder"]].itertuples(index=False, name=None)) for x in ((d[near & bare], d[near & ~bare], d[~near]) if by_side else (d[near], d[~near]))]
    times = {}
    try:
        t = time.time()
        ok = stage_ts(GA, cfg, job, jd, cores, w.want, w.src, tiers, (w.dipole, w.skeleton))
        times["ts"] = time.time() - t
        if ok:
            t = time.time(); ok = GD.stage_stereo(GA, cfg_path, job, jd, manifest); times["stereo"] = time.time() - t  # noqa: E702
        if ok:
            t = time.time(); ok = GA.stage_ref(cfg, job, jd); times["ref"] = time.time() - t  # noqa: E702
        os.chdir(local)
        t = time.time()
        st = FL.finalize_lf(job, jd, fin, cores)
        times["finalize"] = time.time() - t
        (jd / "deploy_times.json").write_text(json.dumps(dict(job_id=T, rxn_key=str(rk), status=st, cores=cores, wall_s=times,
                                              core_h={k: v * cores / 3600 for k, v in times.items()}, code="analysis/d1x/ez/ez_build.py"), indent=1))
        GA.keep_small(jd, root / "jobs" / T)
    finally:
        os.chdir("/")
        shutil.rmtree(local, ignore_errors=True)
    print(f"{T}: {st}  {json.dumps({k: round(v) for k, v in times.items()})}", flush=True)
    return 0


def cmd_pool(a):
    M = GD.setup(a.out)
    FL, root = M["FL"], M["root"]
    GD.copy_templates(root)
    man = GD.check_manifest(GD._abs(a.manifest)).set_index("job_id")
    todo, _ = tables(a)
    miss = [T for T in todo.index if T not in man.index]
    if miss:
        C.stop(f"job ids not in {a.manifest}: {miss[:10]}")
    fin = root / "g2lf_final"
    print(f"[ez_build pool] {len(todo)} reactions, {a.n_parallel} at a time x {a.cores} cores, root {root}", flush=True)

    def one(T):
        rk = FL.rxn_key(dict(man.loc[T], job_id=T))
        if FL.marker(fin / str(rk)) is not None:
            return T, "skip"
        if time.time() - GD.T0 > GD.STOP_AFTER_H * 3600:
            return T, "not_started"
        log = root / "logs" / "rxn" / f"{T}.log"
        C.assert_write_ok(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", T, str(a.cores), "--todo", str(a.todo), "--donors",
                                str(a.donors), "--manifest", str(a.manifest), "--out", str(root)], stdout=f, stderr=subprocess.STDOUT)
        return T, FL.marker(fin / str(rk)) or f"error rc={r.returncode}"

    res = {}
    with ThreadPoolExecutor(max_workers=int(a.n_parallel)) as ex:
        for fu in as_completed([ex.submit(one, T) for T in todo.index]):
            T, s = fu.result()
            res[s] = res.get(s, 0) + 1
            print(f"  {T}: {s}  ({sum(res.values())}/{len(todo)}, {time.time() - GD.T0:.0f} s)", flush=True)
    print(f"[ez_build pool] {res}", flush=True)
    return 2 if res.get("not_started") or any(k.startswith("error") for k in res) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1, p2 = sub.add_parser("one"), sub.add_parser("pool")
    p1.add_argument("job_id")
    p2.add_argument("n_parallel", type=int)
    for p in (p1, p2):
        p.add_argument("cores", type=int)
        for k in ("todo", "donors", "manifest", "out"):
            p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    return cmd_one(a) if a.cmd == "one" else cmd_pool(a)


if __name__ == "__main__":
    sys.exit(main())
````

### `analysis/d1x/ez/ez_graft.py`

````python
"""ez_graft.py - D1XEZ: start geometries of a transition state in the wanted E/Z form.

graft(t, d): t = the xTB TS of the target in the wrong form (used for its atom order, its graph and the inner geometry of
its substituents), d = the xTB TS of a donor in the wanted form (same dipole and skeleton). Common atoms take the donor's
coordinates; the rest of the target is attached along the donor's bond directions and turned about the new bond.
hold(): GFN2-xTB / ALPB(water) relaxation of a start geometry with the two forming bonds held at given lengths.
No label is used. numpy, RDKit and the xtb program (python 3.9 of the D1 run environment, and later).
"""
from __future__ import annotations

import itertools
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

STEP_DEG = 60                    # rotation about the new bond (constrained xTB relaxes the rest)
MAX_START = 12                   # start geometries kept per donor, fewest close contacts first
FORCE_K = 1.0                    # Eh/bohr^2, holds the two forming bonds while xTB relaxes everything else
PT = Chem.GetPeriodicTable()


class TS:
    """syms, xyz [n, 3], bonds = covalent pairs inside the fragments, forms = the two forming pairs (0-based)"""

    def __init__(self, syms, xyz, bonds, forms):
        self.syms, self.xyz = list(syms), np.asarray(xyz, dtype=float)
        self.forms = sorted(tuple(sorted(int(i) for i in p)) for p in forms)
        self.bonds = {tuple(sorted((int(i), int(j)))) for i, j in bonds} - set(self.forms)
        self.nbr = {i: set() for i in range(len(self.syms))}
        for i, j in [*self.bonds, *self.forms]:
            self.nbr[i].add(j)
            self.nbr[j].add(i)

    def heavy_mol(self):
        """heavy atoms with isotope = 100 (number of neighbours, H included) + Z; forming bonds are triple (a tag only)"""
        m, idx = Chem.RWMol(), {}
        for i, s in enumerate(self.syms):
            if s != "H":
                a = Chem.Atom(s)
                a.SetNoImplicit(True)
                a.SetIsotope(100 * len(self.nbr[i]) + a.GetAtomicNum())
                idx[i] = m.AddAtom(a)
        for i, j in self.bonds:
            if i in idx and j in idx:
                m.AddBond(idx[i], idx[j], Chem.BondType.SINGLE)
        for i, j in self.forms:
            m.AddBond(idx[i], idx[j], Chem.BondType.TRIPLE)
        m = m.GetMol()
        Chem.FastFindRings(m)
        return m, {v: k for k, v in idx.items()}


def common_atoms(t, d, max_maps=64):
    """[{target atom: donor atom}] heavy atoms of the largest common subgraph that holds both forming bonds"""
    mt, it = t.heavy_mol()
    md, jd = d.heavy_mol()
    r = rdFMCS.FindMCS([mt, md], atomCompare=rdFMCS.AtomCompare.CompareIsotopes, bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                       ringMatchesRingOnly=True, completeRingsOnly=True, timeout=20)
    if r.numAtoms < 5:
        return []
    q = Chem.MolFromSmarts(r.smartsString)
    hits_d = md.GetSubstructMatches(q, uniquify=False, maxMatches=1000)
    hits_t = mt.GetSubstructMatches(q, uniquify=False, maxMatches=1000)
    if not hits_d or not hits_t:
        return []
    out, seen = [], set()
    for ht in hits_t:                                   # one donor match, every target match = every relative match
        m = {it[a]: jd[b] for a, b in zip(ht, hits_d[0])}
        if any(i not in m or j not in m or m[j] not in d.nbr[m[i]] or tuple(sorted((m[i], m[j]))) not in d.forms for i, j in t.forms):
            continue
        k = tuple(sorted(m.items()))
        if k not in seen:
            seen.add(k)
            out.append(m)
        if len(out) >= max_maps:
            break
    return out


def _rot(axis, ang):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


def _onto(a, b):
    """proper rotation that turns the unit vector a onto the unit vector b"""
    v, c = np.cross(a, b), float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        return _rot(p / np.linalg.norm(p), np.pi)
    return _rot(v / s, np.arctan2(s, c))


def _piece(t, root, stop):
    """atoms of the target reached from root without passing the atom stop"""
    seen, todo = {root}, [root]
    while todo:
        for j in t.nbr[todo.pop()]:
            if j != stop and j not in seen:
                seen.add(j)
                todo.append(j)
    return seen


def close_contacts(t, X):
    """sum over non-bonded pairs (more than two bonds apart, no forming fragment pair) of the overlap below 0.75 x the sum
    of the van der Waals radii"""
    n = len(t.syms)
    r = np.array([PT.GetRvdw(s) for s in t.syms])
    near = np.eye(n, dtype=bool)
    for i in range(n):
        for j in t.nbr[i]:
            near[i, j] = True
            for k in t.nbr[j]:
                near[i, k] = True
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    over = np.clip(0.75 * (r[:, None] + r[None]) - D, 0, None)
    over[near] = 0
    return float(over.sum() / 2)


def place(t, d, m):
    """all start geometries for one map m {target heavy atom: donor heavy atom}"""
    X = np.full((len(t.syms), 3), np.nan)
    for i, j in m.items():
        X[i] = d.xyz[j]
    choices = []                                        # per mapped atom: ways to give its free neighbours the donor's directions
    for i, j in m.items():
        free_t = sorted(k for k in t.nbr[i] if k not in m)
        used = {m[k] for k in t.nbr[i] if k in m}
        free_d = sorted(k for k in d.nbr[j] if k not in used)
        if len(free_t) != len(free_d):
            return []
        if not free_t:
            continue
        heavy, hyd = [k for k in free_t if t.syms[k] != "H"], [k for k in free_t if t.syms[k] == "H"]
        ways = []
        for dirs in itertools.permutations(free_d, len(heavy)):
            rest = [k for k in free_d if k not in dirs]
            ways.append([(i, k, j, e) for k, e in zip(heavy, dirs)] + [(i, k, j, e) for k, e in zip(hyd, rest)])
        choices.append(ways)
    out = []
    for combo in itertools.islice(itertools.product(*choices), 64):
        base, turns = X.copy(), []
        ok = True
        for i, k, j, e in (x for ways in combo for x in ways):
            part = _piece(t, k, i)
            if i in part or part & set(m):
                ok = False                              # the rest is tied to the common part at two places
                break
            idx = sorted(part)
            u = d.xyz[e] - d.xyz[j]
            u /= np.linalg.norm(u)
            b = t.xyz[k] - t.xyz[i]
            R = _onto(b / np.linalg.norm(b), u)
            base[idx] = (t.xyz[idx] - t.xyz[i]) @ R.T + d.xyz[j]
            if any(t.syms[a] != "H" for a in idx if a != k):
                turns.append((idx, d.xyz[j], u))
        if not ok or np.isnan(base).any():
            continue
        steps = [range(0, 360, STEP_DEG)] * len(turns)
        for angs in itertools.islice(itertools.product(*steps), 216):
            Y = base.copy()
            for (idx, o, u), a in zip(turns, angs):
                if a:
                    Y[idx] = (Y[idx] - o) @ _rot(u, np.deg2rad(a)).T + o
            out.append(Y)
    return out


def graft(t, d, keep=lambda X: True):
    """start geometries of t in the form of d that pass keep(X) (form and product stereochemistry), best contacts first,
    duplicates (same place for the same element) removed"""
    pool, seen = [], set()
    for m in common_atoms(t, d):
        for X in place(t, d, m):
            o = np.argsort(t.syms, kind="stable")
            key = tuple(sorted((t.syms[i], *np.round(X[i], 1)) for i in o if t.syms[i] != "H"))
            if key in seen:
                continue
            seen.add(key)
            pool.append((close_contacts(t, X), len(pool), X))
    pool.sort(key=lambda p: p[:2])
    out = []
    for c, _, X in pool:
        if keep(X):
            out.append((c, X))
        if len(out) >= MAX_START:
            break
    return out


def n_common(t, d):
    m = common_atoms(t, d, max_maps=1)
    return len(m[0]) if m else 0


def hold(syms, X, forms, charge, wd, lengths=None):
    """(energy in Eh, coordinates) after xtb --opt loose with the forming bonds held at lengths (default: as in X); None if
    xtb failed"""
    if lengths is None:
        lengths = [float(np.linalg.norm(X[i] - X[j])) for i, j in forms]
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{s:<2} {x:15.8f} {y:15.8f} {z:15.8f}\n" for s, (x, y, z) in zip(syms, X))
    (wd / "in.xyz").write_text(f"{len(syms)}\n\n{body}")
    held = "".join(f" distance: {i + 1}, {j + 1}, {v:.4f}\n" for (i, j), v in zip(forms, lengths))
    (wd / "hold.inp").write_text(f"$constrain\n force constant={FORCE_K}\n{held}$end\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="2G")
    cmd = [os.environ.get("XTB_BIN", "xtb"), "in.xyz", "--opt", "loose", "--alpb", "water", "--gfn", "2", "--chrg", str(int(charge)),
           "--uhf", "0", "--input", "hold.inp"]
    try:
        r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, env=env, timeout=1800)
    except subprocess.TimeoutExpired:
        return None
    e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", r.stdout)
    if not e or not (wd / "xtbopt.xyz").is_file():
        return None
    lines = (wd / "xtbopt.xyz").read_text().splitlines()[2:2 + len(syms)]
    return float(e[-1]), np.array([[float(v) for v in ln.split()[1:4]] for ln in lines])


def distinct(items, tol_kcal=0.05):
    """[(energy, X)] sorted by energy, one of each energy (within tol_kcal)"""
    out = []
    for e, X in sorted(items, key=lambda p: p[0]):
        if all(abs(e - f) * 627.5095 > tol_kcal for f, _ in out):
            out.append((e, X))
    return out
````

### `analysis/d1x/ez/ez_side.py`

````python
"""ez_side.py - D1XEZ: on which side of the new ring the middle atom of a bent dipole stands (the endo/exo question).

Nitrones, azomethine ylides and carbonyl ylides are bent. In the transition state their middle atom folds out of the plane of
the four atoms that form the two new bonds, either to the side of the alkene's substituent (skeletons A and AppZ) or ring
(B and Bp), or to the other side. If the dipole carries a substituent, the E/Z form and the product fix the side. If it carries
none, both sides give the same product, so neither the stereo check nor the form sees a mix-up. Alkynes (C, Cp, D, Dp) and
alkenes with a substituent on both faces (Ap, AppE) have no such side. numpy only, no label value is used.
"""
from __future__ import annotations

import numpy as np

BENT = ("nitrone", "azomethine ylide", "carbonyl ylide")
KIND = dict(A="substituent", AppZ="substituent", B="ring", Bp="ring")
SIDES = {1: "over", -1: "away"}                          # over = the side of the substituent or ring, away = the other side
R_COV = {"H": .31, "C": .76, "N": .71, "O": .66, "F": .57, "Si": 1.11, "S": 1.05, "Cl": 1.02, "Br": 1.20}    # Cordero 2008


def pairs(forms):
    """'8-13 9-10' or [[8, 13], [9, 10]] -> [(8, 13), (9, 10)], 0-based"""
    if isinstance(forms, str):
        forms = [p.split("-") for p in forms.split()]
    return [tuple(int(i) for i in p) for p in forms]


def side(syms, xyz, forms, dipole, skeleton):
    """'over', 'away' or '' (the reaction has no such side)"""
    if dipole not in BENT or skeleton not in KIND:
        return ""
    X, r = np.asarray(xyz, dtype=float), np.array([R_COV[s] for s in syms])
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    bond = (D < 1.25 * (r[:, None] + r[None])) & ~np.eye(len(syms), dtype=bool)
    p, q = pairs(forms)
    for i, j in (p, q):
        bond[i, j] = bond[j, i] = False
    ends = [(p[1 - k], q[1 - m], p[k], q[m]) for k in (0, 1) for m in (0, 1) if bond[p[k], q[m]]]
    if len(ends) != 1:
        raise ValueError(f"reaction centre not recognised: {len(ends)} alkene bonds")
    a, c, d, e = ends[0]                                  # a-d and c-e are the forming bonds, d-e the alkene
    mid = [i for i in np.flatnonzero(bond[a] & bond[c]) if syms[i] != "H"]
    if len(mid) != 1:
        raise ValueError(f"reaction centre not recognised: {len(mid)} middle atoms")
    P = X[[a, c, d, e]]
    n = np.linalg.svd(P - P.mean(0))[2][2]                # normal of the plane of the four atoms
    fold, h = float((X[mid[0]] - P.mean(0)) @ n), 0.0
    for z, other in ((d, e), (e, d)):
        for y in np.flatnonzero(bond[z]):
            if y == other or syms[y] == "H":
                continue
            seen, todo = {z, y}, [y]                      # does y lead back to the other alkene carbon?
            while todo:
                for k in np.flatnonzero(bond[todo.pop()]):
                    if k not in seen:
                        seen.add(k)
                        todo.append(k)
            if (other in seen) == (KIND[skeleton] == "ring"):
                h += float((X[y] - X[z]) @ n)
    return SIDES[int(np.sign(h * fold))] if abs(h * fold) > 1e-3 else ""


def read_xyz(text):
    """(symbols, coordinates) of an xyz file"""
    rows = [ln.split() for ln in text.splitlines()[2:] if ln.strip()]
    n = int(text.split(None, 1)[0])
    return [w[0] for w in rows[:n]], np.array([[float(v) for v in w[1:4]] for w in rows[:n]])
````

### `analysis/d1x/ez/jobs/build.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1ez_build
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=48
#SBATCH --mem=180G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/ez/jobs/build.slurm - docs/specs/D1XEZ.md 5: one job from the registration to the training folders.
# registration check -> autodE structures of the 105 new rows (route of D1XG2 X-1) -> form of every xTB structure -> rebuild
# of the rows in the other form -> label-free records -> features -> tokens -> data folders -> submits train.slurm.
# Submit again after a wall or an infrastructure error: finished reactions and stages are kept. Stops at the first STOP.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez
SE=$D1XEZ_SCRATCH; XP=$SE/run; P=$WT/analysis/d1x/ez; R=$P/results; T0=$(date +%s); NC=${SLURM_CPUS_PER_TASK:-4}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$XP"
echo "host $(hostname) job ${SLURM_JOB_ID:-?} cpus $NC start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }

# every environment in its own subshell, with the settings of the job files that made the training tokens and the networks
rx() (      # reactot (analysis/d1x/jobs/py.slurm)
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && python "$P/ez_run.py" "$@"
)
d1() (      # D1 run environment (analysis/d1x/g2/jobs/g2x.slurm)
    source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
    export DEP_SCRATCH=$XP DEP_RESULTS=$R DEP_G2=$XP/g2ref PYTHONUNBUFFERED=1 DEP_JOB_T0=$T0
    cd "$WT" && "${D1_PY:?}" "$@"
)
ft() (      # features and tokens (analysis/d1x/g2/jobs/gx.slurm, which expects analysis/d1_pair as the submit folder)
    cd "$WT/analysis/d1_pair" || exit 2
    export SLURM_SUBMIT_DIR=$PWD SLURM_JOB_NAME=$1 PYENV=venv5 D1PAIR_PHASE=F DEP_SCRATCH=$XP DEP_RESULTS=$R \
           DEP_G2=$XP/g2ref DEP_X182_LF=$XP/X182_d1x_ez.parquet DEP_FU2_LF=$XP/fu2
    shift; bash "$WT/analysis/d1x/g2/jobs/gx.slurm" "$@"
)
pg() (      # pairgnn environment (analysis/d1x/surrogate/jobs/transfer.slurm), CPU
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
           PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
    cd "$WT" && /gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python "$P/ez_model.py" "$@"
)
pool() {    # exit 2 = some reactions ended without a result; one more pass takes only those
    local rc
    for try in 1 2; do
        echo "== $1, pass $try $(date '+%F %T')"
        d1 "${@:2}"; rc=$?; echo "== rc $rc"; [ $rc -eq 2 ] || break
    done
    [ $rc -eq 0 ] || [ $rc -eq 2 ] || { echo "STOP: rc $rc: $1"; exit $rc; }
}

step rx check
step rx selftest
step rx prep
M="--manifest $XP/inputs/d1x_g2_manifest.csv --out $XP"
pool "autodE, new rows" "$WT/analysis/deploy/g2_deploy.py" pool "$XP/inputs/ids_v2.csv" $((NC / 4)) 4 $M
step rx scan
pool "rebuild in the label's form" "$P/ez_build.py" pool $((NC / 4)) 4 --todo "$SE/todo.csv" --donors "$SE/donors.csv" $M
step rx status
step d1 "$WT/analysis/d1x/g2/m_x.py" run
step ft d1ez_F ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge
echo "== tokens $(date '+%F %T')"
ft d1ez_T ../deploy/tokens_lf.py atoms 0 1 ::: ../deploy/tokens_lf.py gate ::: ../deploy/tokens_lf.py tokens
echo "== rc $? (judged by the next step)"
step rx gate
step pg folders
echo "BUILD OK $(date)"
n=$(squeue -h -u "$USER" -r | wc -l)        # with this job, which ends now; the D1XV2 cycle needs its submit slot (MaxSubmit 20)
if [ "$n" -le 19 ]; then
    cd "$WT" && echo "training job: $(sbatch --parsable -p gpu3,gpu4,gpu5 --gres=gpu:1 "$P/jobs/train.slurm" first)"
else
    echo "training job NOT submitted: $n jobs in the queue"
fi
````

### `analysis/d1x/ez/jobs/train.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1ez_train
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/ez/jobs/train.slurm - docs/specs/D1XEZ.md 5 and 7: ez_model.py first | last in the pairgnn environment (the
# environment block of analysis/d1x/surrogate/jobs/transfer.slurm). Finished networks are kept: submit again after a wall.
#   sbatch -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/ez/jobs/train.slurm first
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname) job ${SLURM_JOB_ID:-?} HEAD $(git -C "$WT" rev-parse HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date)"
cd "$WT" || exit 2
"$PY" analysis/d1x/ez/ez_run.py check || exit 3
"$PY" analysis/d1x/ez/ez_model.py "$1"; rc=$?
[ $rc -eq 0 ] || { echo "STOP: rc $rc"; exit $rc; }
echo "TRAIN OK $1 $(date)"
````

### `analysis/d1x/ez/v1_rows.csv`

````text
job_id,group
TX005129,one
TX006365,near
TX011357,near
TX013180,none
TX013722,one
TX013848,one
TX014186,one
TX015996,one
TX016197,one
TX017137,one
TX017475,one
TX018068,one
TX018127,one
TX020469,far
TX021130,one
TX023798,far
TX024338,one
TX024973,one
TX025543,near
TX026179,near
TX028774,far
TX028871,one
TX031101,one
TX032226,far
TX033518,far
TX034570,one
TX034571,one
TX035890,one
TX042511,near
TX042736,one
TX044355,one
TX046385,near
TX048130,far
TX049711,near
TX049853,near
TX057273,far
TX058606,near
TX060197,one
TX061726,near
TX064563,one
TX065658,one
TX070811,far
TX073754,near
TX074125,far
TX075285,far
TX076762,near
TX077081,one
TX077396,one
TX078597,one
TX078643,one
TX078884,one
TX079990,one
TX081891,one
TX082522,one
TX083282,near
TX085480,one
TX087137,near
TX087465,near
TX089489,near
TX089831,far
TX090473,near
TX090836,far
TX091209,one
TX093042,near
TX093971,far
TX096335,one
TX097272,far
TX097560,far
TX098505,near
TX101087,far
TX157242,one
TX159230,one
TX161690,one
TX164077,one
TX165457,one
TX168141,near
TX168921,near
TX178149,near
TX181845,one
TX187750,near
TX188029,near
TX189734,near
TX195330,one
TX202829,near
TX215800,far
TX247718,none
TX248152,one
TX250196,far
TX250879,far
TX250917,one
TX252511,one
TX253479,one
TX254259,far
TX254262,near
TX257182,near
TX258028,far
TX258461,near
TX260265,near
TX262087,one
TX263359,far
TX266614,one
TX266777,near
TX269470,none
TX270830,none
TX271300,one
TX272786,none
TX272983,one
TX275274,none
TX276919,one
TX279018,one
TX279491,one
TX281594,one
TX282537,far
TX283128,near
TX284010,near
TX288255,near
TX288853,near
TX291449,far
TX292633,one
TX295262,near
TX303381,one
TX305292,one
TX308434,far
TX316520,near
TX317912,near
TX318300,far
TX318764,one
TX321095,one
TX321288,none
TX321940,none
TX323285,near
TX323761,near
TX324945,near
TX325014,far
TX327273,near
TX327863,one
TX328256,far
TX328950,far
TX332435,near
TX336164,one
TX338890,none
TX347249,one
TX353086,far
TX355379,near
TX357376,near
TX385248,one
TX387756,one
TX388951,one
TX390955,one
TX391332,one
TX393355,one
TX394195,one
TX402884,far
TX404624,one
TX404759,near
TX405043,far
TX409643,one
TX411815,near
TX414008,near
TX415880,near
TX419039,near
TX423431,near
TX424856,near
TX427696,far
TX434704,one
TX435103,near
````

### `analysis/d1x/ez/d1_fix.csv`

````text
rxn_id,bare_dipole,side,zero_shift
1001095,1,away,
1001103,1,over,
1001104,1,over,
1001105,1,over,
1001107,1,away,
1001108,1,over,
1001113,1,away,
1001115,0,,4.0337
1001122,0,,1.5517
1001123,0,,1.5301
1001151,0,,2.1755
1001155,0,,4.0513
1001156,0,,4.0721
1001159,0,,4.1987
1001164,0,,1.5400
1001168,0,,2.2252
1001197,0,,4.0721
1001214,1,away,
1001237,0,,4.0418
1001238,0,,4.0566
1001239,0,,4.0311
1001240,0,over,
1001247,0,away,4.1972
1001248,0,,4.1987
1001250,0,over,drop
1001251,0,,drop
1001252,0,over,
1001255,0,,1.5239
1001256,0,over,
1001258,0,over,
1001259,0,away,
1001261,0,over,2.2741
1001264,0,,2.2741
1001269,0,over,
1001272,0,over,
1001273,1,away,
1001276,0,over,
1001277,0,away,
1001280,0,away,
1001288,0,over,drop
1001289,0,,drop
1001295,0,away,
1001296,0,away,
1001302,0,over,
1001303,0,away,
1001304,0,over,
1001306,0,over,
1001312,0,over,
1001314,0,,2.1755
1001316,0,over,
1001320,1,over,
1001321,1,over,
1001322,1,over,
1001323,1,over,
1001324,1,over,
1001326,1,over,
1001332,1,over,
1001333,1,away,
1001334,1,away,
1001335,1,over,
1001336,1,away,
1001337,1,away,
1001338,1,away,
1001339,1,over,
1001340,1,away,
1001341,1,over,
1001342,1,over,
1001345,1,away,
1001346,1,away,
1001347,1,over,
1001348,1,over,
1001349,1,over,
1001350,1,over,
1001351,1,over,
1001352,1,over,
1001353,1,over,
1001354,1,over,
1001356,1,over,
1001357,1,over,
1001358,1,over,
1001360,0,,4.0721
1001361,0,,4.0535
1001369,0,,4.1987
1001372,0,,drop
1001373,0,,drop
1001378,0,,1.5283
1001383,0,,2.2741
1001395,1,away,
1001396,1,over,
1001409,0,,drop
1001412,0,,drop
1001433,0,,2.1755
1001436,0,,2.1755
1001507,0,,1.5298
1001544,0,,4.0329
1001688,1,over,
1001689,1,over,
1001690,1,away,
1001691,1,over,
1001692,1,over,
1001693,1,over,
1001694,1,over,
1001695,1,over,
1001697,1,away,
1001698,1,over,
1001699,1,over,
1001700,1,over,
1001701,1,over,
1001702,1,over,
1001703,1,over,
1001704,1,away,
1001705,1,away,
1001706,1,away,
1001707,1,over,
1001708,1,over,
1001709,1,over,
1001710,1,away,
1001714,1,away,
1001715,1,away,
1001716,1,over,
1001717,1,over,
1001718,1,away,
1001719,1,over,
1001720,1,over,
1001721,1,over,
1001722,1,away,
1001723,1,away,
1001724,1,over,
1001725,1,over,
1001726,1,away,
1001727,1,away,
1001829,1,away,
1001856,0,over,
1001864,0,over,
1001865,0,over,
1001867,0,over,
1001876,0,over,
1001878,0,over,
1001879,0,over,
1001881,0,away,
1001883,0,over,
1001888,1,away,
1001889,1,away,
1001892,0,away,
1001895,0,over,
1001902,0,away,
1001903,0,over,
1001904,0,over,
1001907,0,away,
1001914,0,over,
1001919,0,over,
1001920,0,over,
1001922,0,away,
1001930,0,over,
1001933,0,over,
1001934,1,over,
1001935,1,away,
1001936,1,over,
1001937,1,over,
1001938,1,over,
1001939,1,over,
1001940,1,over,
1001941,1,over,
1001942,1,away,
1001943,1,away,
1001944,1,over,
1001945,1,away,
1001946,1,away,
1001947,1,over,
1001948,1,over,
1001949,1,over,
1001950,1,away,
1001951,1,away,
1001952,1,away,
1001953,1,away,
1001954,1,away,
1001955,1,over,
1001956,1,away,
1001957,1,away,
1001958,1,away,
1001959,1,away,
1001960,1,over,
1001961,1,away,
1001962,1,away,
1001963,1,away,
1001964,1,over,
1001965,1,over,
1001966,1,over,
1001967,1,away,
1001968,1,over,
1001969,1,over,
1001970,1,away,
1001971,1,away,
1001972,1,over,
1001973,1,away,
1001974,1,away,
1001976,1,away,
1001977,1,away,
1001978,1,over,
1001980,1,away,
1001981,1,away,
1001982,1,away,
1001983,1,away,
1001985,1,away,
1001986,1,over,
1001987,1,away,
1001988,1,away,
1001989,1,away,
1001990,1,away,
1001991,1,away,
1001992,1,away,
1001993,1,away,
1001994,1,over,
1001995,1,over,
1001996,1,away,
1001997,1,away,
1001999,1,away,
1002000,1,away,
1002001,1,over,
1002002,1,over,
1002004,1,over,
1002005,1,over,
1002006,1,away,
1002007,1,away,
1002008,1,over,
1002009,1,over,
1002010,1,away,
1002011,1,over,
1002012,1,over,
1002013,1,over,
1002051,1,over,
1002394,1,over,
1002395,1,over,
1002534,0,over,
1002549,0,over,
1002550,0,over,
1002557,0,away,
1002564,1,over,
1002572,0,over,
1002576,0,over,
1002587,0,over,
1002592,0,over,
1002595,0,over,
1002612,1,over,
1002614,1,over,
1002616,1,over,
1002620,1,over,
1002624,1,over,
1002626,1,away,
1002628,1,over,
1002629,1,over,
1002630,1,over,
1002631,1,over,
1002632,1,over,
1002635,1,away,
1002636,1,over,
1002637,1,over,
1002638,1,over,
1002640,1,over,
1002642,1,over,
1002644,1,over,
1002646,1,over,
1002647,1,over,
1002648,1,over,
1002686,1,over,
1003997,0,,1.7482
1004002,0,,2.0367
1004003,0,,2.0026
1004009,0,,0.8973
1004015,0,,2.0393
1004037,0,,1.7254
1004038,0,,1.7482
1004043,0,,2.5576
1004049,0,,1.9903
1004050,0,,2.0026
1004061,0,,0.8973
1004073,0,,2.0393
1004074,0,,2.0393
1004077,0,,1.7482
1004078,0,,1.7482
1004083,0,,2.5673
1004084,0,,2.5673
1004085,0,,1.9274
1004086,0,,1.9399
1004087,0,,2.0448
1004088,0,,2.0478
1004089,0,,1.9571
1004101,0,,0.8973
1004102,0,,0.8941
1004113,0,,2.0095
1004114,0,,2.0393
1004118,0,,1.7482
1004123,0,,2.5334
1004124,0,,2.5673
1004125,0,,1.9426
1004126,0,,1.9426
1004127,0,,2.0526
1004128,0,,2.0441
1004129,0,,1.9881
1004130,0,,2.0026
1004141,0,,0.8481
1004142,0,,0.8772
1004153,0,,2.0393
1004154,0,,1.9911
1004157,0,,1.7482
1004158,0,,1.7482
1004160,0,,1.7482
1004162,0,away,
1004165,0,over,
1004169,0,away,2.5430
1004170,0,over,2.5394
1004171,0,,2.5673
1004172,0,over,
1004173,0,,1.9284
1004174,0,,1.9426
1004176,0,,1.9240
1004178,0,,2.0383
1004180,0,,2.0614
1004181,0,,1.9778
1004182,0,,1.9646
1004183,0,over,
1004184,0,over,1.9810
1004185,0,away,
1004198,0,away,
1004204,0,over,
1004205,0,,0.8555
1004207,0,,0.8973
1004213,0,away,
1004215,0,over,
1004216,0,over,
1004219,0,over,
1004220,0,over,
1004229,0,away,2.0393
1004230,0,over,2.0393
1004231,0,,2.0393
1004235,0,over,
1004238,1,over,
1004239,1,over,
1004240,1,over,
1004241,1,over,
1004242,1,over,
1004244,1,over,
1004246,1,over,
1004248,1,over,
1004251,1,over,
1004252,1,over,
1004253,1,over,
1004254,1,over,
1004255,1,away,
1004256,1,over,
1004257,1,over,
1004258,1,over,
1004259,1,over,
1004260,1,over,
1004262,1,over,
1004263,1,over,
1004264,1,over,
1004265,1,over,
1004266,1,over,
1004267,1,over,
1004268,1,over,
1004269,1,over,
1004270,1,over,
1004271,1,over,
1004272,1,over,
1004274,1,over,
1004275,1,over,
1004276,1,over,
1004277,0,,1.7389
1004278,0,,1.7482
1004289,0,,2.5469
1004292,0,,2.5409
1004293,0,,1.9426
1004294,0,,1.9426
1004295,0,,1.9426
1004297,0,,2.0293
1004300,0,,2.0692
1004301,0,,2.0026
1004302,0,,2.0026
1004303,0,,1.9620
1004325,0,,0.8559
1004326,0,,0.8676
1004328,0,,0.8489
1004349,0,,2.0201
1004350,0,,2.0035
1004352,0,,2.0393
1004357,0,,1.7482
1004360,0,,2.5590
1004363,0,,1.9822
1004369,0,,0.8973
1004375,0,,2.0393
1004397,0,,1.7482
1004400,0,,2.5253
1004401,0,,1.9426
1004420,0,,2.5304
1004422,0,,2.0442
1004435,0,,1.9914
1004457,0,,1.7482
1004463,0,,2.5673
1004465,0,,1.9426
1004468,0,,2.0497
1004469,0,,1.9656
1004470,0,,1.9829
1004481,0,,0.8973
1004493,0,,2.0393
1004597,1,away,
1004598,1,over,
1004599,1,away,
1004600,1,away,
1004601,1,away,
1004602,1,over,
1004603,1,away,
1004604,1,over,
1004605,1,away,
1004606,1,over,
1004607,1,away,
1004608,1,over,
1004609,1,away,
1004610,1,over,
1004611,1,away,
1004612,1,over,
1004613,1,away,
1004614,1,over,
1004615,1,away,
1004616,1,away,
1004617,1,away,
1004618,1,away,
1004619,1,away,
1004620,1,away,
1004621,1,away,
1004622,1,over,
1004623,1,away,
1004624,1,away,
1004625,1,away,
1004626,1,away,
1004627,1,away,
1004628,1,over,
1004629,1,away,
1004630,1,over,
1004631,1,away,
1004632,1,over,
1004633,1,away,
1004634,1,over,
1004635,1,away,
1004636,1,away,
1004761,0,over,
1004762,0,over,
1004767,0,over,
1004768,0,away,
1004769,0,over,
1004771,0,over,
1004776,0,over,
1004788,0,over,
1004795,0,over,
1004797,0,over,
1004798,0,over,
1004800,0,over,
1004801,0,over,
1004816,0,over,
1004818,0,over,
1004819,0,over,
1004826,0,over,
1004835,0,over,
1004837,1,away,
1004838,1,over,
1004840,1,over,
1004841,1,over,
1004842,1,over,
1004843,1,away,
1004844,1,away,
1004845,1,away,
1004846,1,away,
1004847,1,away,
1004848,1,over,
1004849,1,away,
1004850,1,away,
1004851,1,away,
1004852,1,over,
1004853,1,away,
1004854,1,away,
1004855,1,over,
1004856,1,over,
1004858,1,away,
1004859,1,over,
1004860,1,over,
1004861,1,over,
1004862,1,away,
1004863,1,over,
1004864,1,over,
1004865,1,over,
1004866,1,away,
1004867,1,over,
1004868,1,over,
1004869,1,away,
1004870,1,over,
1004871,1,over,
1004872,1,away,
1004873,1,away,
1004874,1,over,
1004875,1,away,
1004876,1,away,
1004877,1,away,
1004878,1,away,
1004879,1,over,
1004880,1,over,
1004881,1,away,
1004883,1,away,
1004884,1,over,
1004885,1,away,
1004886,1,over,
1004887,1,over,
1004889,1,away,
1004890,1,away,
1004891,1,over,
1004892,1,over,
1004893,1,away,
1004894,1,over,
1004896,1,over,
1004897,1,away,
1004898,1,away,
1004899,1,away,
1004900,1,over,
1004901,1,away,
1004902,1,away,
1004903,1,away,
1004904,1,over,
1004905,1,away,
1004906,1,away,
1004907,1,over,
1004908,1,over,
1004909,1,away,
1004910,1,away,
1004911,1,away,
1004912,1,over,
1004913,1,away,
1004914,1,away,
1004915,1,away,
1004916,1,over,
1005418,0,over,
1005425,0,away,
1005429,0,over,
1005432,0,over,
1005439,0,over,
1005451,0,over,
1005453,0,away,
1005455,0,over,
1005461,0,over,
1005465,0,over,
1005467,0,over,
1005468,0,over,
1005476,0,over,
1005489,0,over,
1005500,1,over,
1005502,1,over,
1005504,1,over,
1005506,1,over,
1005508,1,over,
1005510,1,over,
1005512,1,over,
1005514,1,over,
1005516,1,over,
1005517,1,over,
1005518,1,over,
1005520,1,over,
1005522,1,over,
1005523,1,over,
1005524,1,over,
1005526,1,over,
1005527,1,over,
1005528,1,over,
1005530,1,over,
1005531,1,over,
1005532,1,over,
1005534,1,over,
1005535,1,over,
1005536,1,over,
1006889,0,,3.0358
1006909,1,over,
1006915,1,over,
1006941,0,,3.0419
1006981,0,,2.9948
1006993,0,,2.7134
1006994,0,,2.6764
1007021,0,,3.0419
1007022,0,,3.0125
1007034,0,,2.6957
1007037,0,over,
1007042,0,over,
1007049,0,,2.8868
1007052,0,over,
1007054,0,over,
1007056,0,over,
1007062,0,away,
1007063,0,over,
1007077,0,away,
1007080,0,over,
1007082,0,over,
1007083,0,over,
1007085,0,,3.0057
1007086,0,,3.0278
1007087,0,,2.9951
1007088,0,over,
1007089,0,away,
1007090,0,over,
1007096,0,over,
1007101,0,away,
1007102,0,over,
1007107,0,over,
1007110,0,over,
1007114,0,over,
1007117,1,over,
1007118,1,over,
1007119,1,over,
1007120,1,over,
1007121,1,over,
1007122,1,over,
1007123,1,over,
1007124,1,over,
1007125,1,over,
1007126,1,over,
1007128,1,over,
1007130,1,over,
1007131,1,over,
1007132,1,away,
1007133,1,over,
1007134,1,over,
1007135,1,over,
1007136,1,over,
1007137,1,over,
1007138,1,over,
1007139,1,over,
1007140,1,over,
1007141,1,over,
1007142,1,over,
1007144,1,over,
1007145,1,over,
1007146,1,over,
1007147,1,over,
1007148,1,over,
1007149,1,away,
1007150,1,away,
1007151,1,over,
1007152,1,over,
1007153,1,over,
1007154,1,over,
1007155,1,over,
1007156,1,over,
1007205,0,,3.0130
1007206,0,,3.0094
1007208,0,,3.0213
1007232,0,,2.6780
1007249,0,,2.9969
1007289,0,,3.0419
1007309,0,,3.0324
1007477,1,away,
1007478,1,over,
1007479,1,away,
1007480,1,over,
1007482,1,over,
1007483,1,away,
1007484,1,over,
1007485,1,away,
1007486,1,over,
1007487,1,away,
1007488,1,away,
1007489,1,away,
1007490,1,over,
1007491,1,away,
1007492,1,over,
1007493,1,away,
1007494,1,over,
1007495,1,away,
1007496,1,over,
1007497,1,away,
1007498,1,away,
1007499,1,away,
1007500,1,away,
1007501,1,away,
1007502,1,away,
1007503,1,away,
1007504,1,away,
1007505,1,away,
1007506,1,over,
1007507,1,away,
1007508,1,away,
1007509,1,away,
1007510,1,away,
1007511,1,away,
1007512,1,over,
1007513,1,away,
1007514,1,over,
1007515,1,away,
1007516,1,over,
1007641,0,over,
1007645,0,over,
1007650,0,over,
1007655,0,over,
1007659,0,over,
1007661,0,over,
1007667,0,over,
1007671,0,over,
1007674,0,over,
1007693,0,over,
1007696,0,over,
1007707,0,over,
1007717,1,away,
1007718,1,over,
1007719,1,away,
1007720,1,over,
1007721,1,over,
1007722,1,over,
1007723,1,away,
1007724,1,away,
1007725,1,away,
1007726,1,over,
1007727,1,over,
1007728,1,over,
1007729,1,away,
1007730,1,over,
1007731,1,away,
1007732,1,over,
1007733,1,over,
1007734,1,away,
1007735,1,over,
1007736,1,over,
1007737,1,away,
1007738,1,over,
1007739,1,away,
1007740,1,over,
1007741,1,away,
1007742,1,away,
1007743,1,over,
1007744,1,over,
1007745,1,away,
1007746,1,away,
1007747,1,over,
1007748,1,over,
1007749,1,away,
1007750,1,away,
1007751,1,away,
1007752,1,over,
1007753,1,over,
1007754,1,away,
1007755,1,over,
1007756,1,over,
1007757,1,over,
1007758,1,away,
1007759,1,over,
1007760,1,over,
1007761,1,away,
1007762,1,over,
1007763,1,over,
1007764,1,over,
1007765,1,away,
1007766,1,away,
1007767,1,over,
1007768,1,over,
1007769,1,away,
1007770,1,away,
1007771,1,away,
1007772,1,away,
1007773,1,away,
1007774,1,away,
1007775,1,away,
1007776,1,away,
1007777,1,away,
1007778,1,over,
1007779,1,away,
1007780,1,over,
1007781,1,away,
1007782,1,away,
1007783,1,away,
1007785,1,away,
1007787,1,over,
1007788,1,over,
1007789,1,away,
1007790,1,away,
1007791,1,over,
1007792,1,over,
1007793,1,away,
1007794,1,over,
1007795,1,away,
1007796,1,over,
1008300,0,over,
1008303,0,over,
1008304,0,over,
1008311,0,over,
1008312,0,over,
1008322,0,over,
1008323,0,over,
1008324,0,over,
1008329,0,over,
1008331,0,over,
1008335,0,over,
1008355,0,over,
1008356,0,over,
1008362,0,over,
1008368,0,over,
1008372,0,over,
1008378,1,over,
1008380,1,over,
1008382,1,over,
1008384,1,over,
1008386,1,over,
1008388,1,over,
1008389,1,over,
1008390,1,over,
1008392,1,over,
1008394,1,over,
1008396,1,over,
1008398,1,over,
1008400,1,over,
1008402,1,over,
1008404,1,over,
1008406,1,over,
1008407,1,over,
1008408,1,over,
1008410,1,over,
1008411,1,over,
1008414,1,over,
1008415,1,over,
1008416,1,over,
1009760,0,,2.6064
1009775,0,,1.8947
1009790,1,over,
1009792,1,over,
1009796,1,over,
1009803,0,,2.6453
1009804,0,,2.5961
1009805,0,,2.2488
1009806,0,,2.2404
1009807,0,,2.4196
1009833,0,,1.8947
1009834,0,,1.8947
1009843,0,,2.6417
1009844,0,,2.6453
1009845,0,,2.2778
1009846,0,,2.2279
1009848,0,,2.4115
1009873,0,,1.8672
1009874,0,,1.8560
1009883,0,,2.6453
1009884,0,,2.6453
1009885,0,,2.2778
1009886,0,,2.2778
1009887,0,,2.4407
1009913,0,,1.8545
1009918,0,away,
1009924,0,over,
1009930,0,,2.6371
1009931,0,,2.6044
1009932,0,,2.6043
1009933,0,,2.2778
1009934,0,over,2.2552
1009936,0,,2.2778
1009937,0,,2.4275
1009938,0,away,2.4255
1009940,0,,2.4480
1009941,0,,2.4295
1009944,0,,2.4219
1009945,0,away,
1009956,0,over,
1009958,0,away,
1009967,0,,3.5765
1009976,0,over,
1009978,0,over,
1009979,0,over,
1009981,0,over,
1009982,0,away,
1009986,0,over,
1009989,0,,1.8801
1009990,0,,1.8947
1009991,0,,1.8557
1009994,0,over,
1009998,1,over,
1010000,1,over,
1010001,1,away,
1010002,1,over,
1010003,1,over,
1010004,1,over,
1010005,1,away,
1010008,1,over,
1010009,1,over,
1010010,1,over,
1010011,1,away,
1010012,1,over,
1010014,1,over,
1010016,1,over,
1010017,1,over,
1010018,1,away,
1010020,1,over,
1010023,1,over,
1010024,1,over,
1010025,1,over,
1010026,1,over,
1010027,1,over,
1010028,1,over,
1010029,1,over,
1010030,1,over,
1010031,1,away,
1010032,1,over,
1010033,1,over,
1010036,1,over,
1010037,0,,1.9093
1010040,0,,1.9348
1010049,0,,2.6039
1010050,0,,2.6453
1010052,0,,2.6130
1010053,0,,2.2778
1010054,0,,2.2778
1010055,0,,2.2778
1010056,0,,2.2778
1010058,0,,2.4144
1010059,0,,2.4284
1010062,0,,2.4507
1010063,0,,2.4293
1010109,0,,1.8876
1010111,0,,1.8947
1010112,0,,1.8592
1010120,0,,2.6453
1010135,0,,1.8500
1010160,0,,2.6006
1010161,0,,2.2778
1010162,0,,2.4266
1010175,0,,1.8947
1010183,0,,2.4143
1010195,0,,1.8699
1010223,0,,2.5988
1010224,0,,2.5961
1010225,0,,2.2778
1010228,0,,2.4402
1010254,0,,1.8947
1010357,1,away,
1010358,1,away,
1010359,1,away,
1010360,1,away,
1010361,1,away,
1010362,1,away,
1010363,1,away,
1010364,1,over,
1010365,1,away,
1010366,1,away,
1010367,1,away,
1010368,1,over,
1010369,1,away,
1010370,1,away,
1010371,1,away,
1010372,1,over,
1010373,1,away,
1010374,1,over,
1010375,1,away,
1010376,1,away,
1010377,1,away,
1010378,1,over,
1010379,1,away,
1010380,1,away,
1010381,1,away,
1010382,1,over,
1010383,1,away,
1010384,1,away,
1010385,1,away,
1010386,1,away,
1010387,1,away,
1010388,1,over,
1010389,1,away,
1010390,1,away,
1010391,1,away,
1010392,1,over,
1010393,1,away,
1010394,1,away,
1010395,1,away,
1010396,1,away,
1010521,0,over,
1010524,0,over,
1010529,0,away,
1010534,0,away,
1010554,0,away,
1010557,0,over,
1010559,0,away,
1010563,0,over,
1010565,0,over,
1010575,0,over,
1010576,0,over,
1010578,0,over,
1010582,0,away,
1010583,0,over,
1010584,0,over,
1010587,0,over,
1010588,0,over,
1010590,0,over,
1010592,0,over,
1010593,0,over,
1010597,1,away,
1010599,1,over,
1010600,1,over,
1010601,1,over,
1010602,1,over,
1010603,1,away,
1010604,1,away,
1010605,1,away,
1010606,1,over,
1010607,1,over,
1010608,1,over,
1010609,1,away,
1010610,1,over,
1010611,1,over,
1010612,1,over,
1010614,1,over,
1010615,1,away,
1010616,1,over,
1010617,1,away,
1010618,1,over,
1010619,1,over,
1010620,1,over,
1010621,1,away,
1010622,1,away,
1010623,1,over,
1010624,1,over,
1010625,1,away,
1010626,1,over,
1010627,1,over,
1010628,1,over,
1010629,1,away,
1010630,1,away,
1010631,1,away,
1010632,1,over,
1010633,1,away,
1010634,1,away,
1010635,1,away,
1010636,1,over,
1010637,1,away,
1010638,1,away,
1010639,1,over,
1010640,1,over,
1010641,1,over,
1010642,1,away,
1010644,1,over,
1010645,1,away,
1010646,1,away,
1010647,1,over,
1010648,1,over,
1010649,1,away,
1010650,1,away,
1010651,1,over,
1010652,1,over,
1010653,1,away,
1010654,1,over,
1010655,1,away,
1010656,1,over,
1010657,1,over,
1010658,1,over,
1010659,1,away,
1010660,1,over,
1010661,1,away,
1010662,1,away,
1010663,1,away,
1010664,1,over,
1010665,1,away,
1010666,1,away,
1010667,1,over,
1010668,1,over,
1010669,1,away,
1010670,1,away,
1010671,1,away,
1010672,1,over,
1010673,1,away,
1010674,1,over,
1010675,1,away,
1010676,1,away,
1011181,0,over,
1011183,0,over,
1011191,0,over,
1011192,0,over,
1011206,0,over,
1011207,0,over,
1011211,0,over,
1011215,0,over,
1011221,0,over,
1011227,0,over,
1011230,0,over,
1011232,0,over,
1011233,0,away,
1011236,0,away,
1011242,0,over,
1011244,0,over,
1011245,0,over,
1011247,0,over,
1011253,0,over,
1011255,0,over,
1011256,0,over,
1011258,1,over,
1011260,1,over,
1011261,1,away,
1011262,1,over,
1011263,1,over,
1011264,1,over,
1011265,1,away,
1011266,1,over,
1011267,1,over,
1011268,1,over,
1011269,1,over,
1011270,1,over,
1011272,1,over,
1011274,1,over,
1011276,1,over,
1011278,1,over,
1011279,1,over,
1011280,1,over,
1011282,1,over,
1011284,1,over,
1011286,1,over,
1011288,1,over,
1011290,1,away,
1011292,1,over,
1011294,1,over,
1011295,1,over,
1011296,1,over,
````

### `analysis/d1x/ez/expected_d1.txt`

````text
1001077 1001078 1001092 1001095 1001103 1001104 1001107 1001114 1001120 1001122 1001123 1001133
1001136 1001137 1001144 1001147 1001153 1001163 1001165 1001168 1001172 1001176 1001185 1001198
1001203 1001204 1001214 1001215 1001216 1001217 1001218 1001222 1001228 1001242 1001254 1001255
1001256 1001257 1001259 1001267 1001273 1001276 1001278 1001281 1001288 1001289 1001295 1001297
1001299 1001303 1001308 1001309 1001326 1001335 1001336 1001338 1001339 1001345 1001348 1001351
1001359 1001366 1001375 1001376 1001377 1001378 1001380 1001382 1001386 1001387 1001393 1001395
1001397 1001400 1001401 1001403 1001418 1001420 1001426 1001427 1001432 1001433 1001438 1001451
1001456 1001458 1001459 1001483 1001497 1001507 1001544 1001555 1001567 1001576 1001668 1001670
1001671 1001672 1001673 1001674 1001675 1001678 1001681 1001683 1001685 1001686 1001687 1001697
1001702 1001704 1001705 1001707 1001715 1001719 1001728 1001732 1001734 1001739 1001740 1001741
1001748 1001749 1001752 1001754 1001756 1001757 1001759 1001760 1001763 1001764 1001766 1001778
1001791 1001809 1001819 1001824 1001828 1001839 1001841 1001852 1001854 1001863 1001873 1001880
1001881 1001882 1001884 1001886 1001891 1001894 1001898 1001899 1001902 1001903 1001906 1001913
1001916 1001936 1001944 1001945 1001946 1001948 1001951 1001952 1001955 1001957 1001959 1001962
1001964 1001965 1001969 1001973 1001974 1001977 1001978 1001980 1001981 1001985 1001986 1001987
1001992 1001993 1001996 1001997 1002000 1002007 1002008 1002012 1002030 1002031 1002035 1002047
1002048 1002049 1002051 1002053 1002056 1002058 1002060 1002062 1002071 1002072 1002075 1002080
1002081 1002092 1002097 1002100 1002104 1002110 1002111 1002158 1002161 1002167 1002183 1002190
1002193 1002195 1002241 1002259 1002261 1002266 1002269 1002270 1002273 1002394 1002414 1002424
1002427 1002440 1002447 1002453 1002457 1002464 1002480 1002485 1002494 1002496 1002507 1002522
1002545 1002549 1002554 1002583 1002587 1002592 1002626 1002629 1002635 1002650 1002660 1002669
1002680 1002689 1002690 1002704 1002706 1002711 1002715 1002734 1002742 1002775 1002782 1002784
1004000 1004001 1004009 1004038 1004045 1004061 1004074 1004077 1004096 1004117 1004177 1004190
1004206 1004207 1004222 1004242 1004244 1004255 1004263 1004313 1004318 1004329 1004357 1004359
1004360 1004363 1004364 1004365 1004367 1004369 1004375 1004401 1004408 1004410 1004413 1004415
1004425 1004435 1004466 1004467 1004468 1004471 1004472 1004473 1004474 1004480 1004484 1004486
1004489 1004490 1004494 1004587 1004596 1004599 1004600 1004602 1004605 1004611 1004613 1004616
1004620 1004623 1004624 1004625 1004626 1004627 1004629 1004633 1004636 1004639 1004649 1004656
1004658 1004659 1004660 1004663 1004665 1004667 1004670 1004671 1004672 1004675 1004676 1004678
1004681 1004683 1004685 1004688 1004689 1004695 1004697 1004698 1004707 1004709 1004711 1004765
1004768 1004777 1004779 1004785 1004790 1004791 1004838 1004841 1004846 1004847 1004850 1004851
1004859 1004865 1004867 1004870 1004872 1004874 1004875 1004876 1004896 1004897 1004898 1004907
1004910 1004915 1004945 1004949 1004953 1004974 1005007 1005008 1005010 1005068 1005090 1005159
1005163 1005298 1005304 1005305 1005307 1005309 1005310 1005312 1005316 1005323 1005330 1005336
1005339 1005343 1005353 1005356 1005357 1005359 1005363 1005368 1005371 1005420 1005425 1005453
1005471 1005541 1005546 1005553 1005582 1005602 1005605 1005617 1005619 1005624 1005634 1005659
1005662 1005664 1005665 1005667 1005672 1005723 1005751 1006879 1006922 1006928 1006930 1006932
1006942 1006954 1007013 1007016 1007041 1007045 1007065 1007066 1007069 1007106 1007128 1007132
1007134 1007142 1007146 1007149 1007230 1007237 1007241 1007242 1007243 1007245 1007249 1007256
1007277 1007283 1007291 1007307 1007313 1007338 1007341 1007342 1007346 1007348 1007352 1007355
1007356 1007358 1007360 1007366 1007368 1007371 1007373 1007376 1007477 1007479 1007486 1007488
1007491 1007493 1007495 1007498 1007499 1007501 1007502 1007505 1007507 1007509 1007510 1007511
1007513 1007515 1007519 1007531 1007533 1007535 1007537 1007539 1007543 1007545 1007547 1007551
1007555 1007558 1007559 1007561 1007567 1007571 1007576 1007578 1007583 1007586 1007587 1007588
1007589 1007591 1007656 1007670 1007672 1007677 1007685 1007689 1007701 1007717 1007718 1007721
1007728 1007730 1007731 1007733 1007734 1007739 1007743 1007751 1007755 1007760 1007762 1007771
1007772 1007774 1007775 1007776 1007780 1007782 1007791 1007794 1007795 1007817 1007888 1007968
1007974 1008029 1008036 1008179 1008182 1008185 1008187 1008189 1008194 1008200 1008202 1008204
1008210 1008211 1008212 1008217 1008229 1008236 1008238 1008243 1008246 1008249 1008250 1008251
1008255 1008278 1008294 1008305 1008308 1008315 1008328 1008338 1008339 1008341 1008394 1008417
1008426 1008441 1008446 1008459 1008465 1008469 1008474 1008478 1008482 1008490 1008494 1008497
1008499 1008500 1008501 1008502 1008503 1008504 1008505 1008510 1008511 1008513 1008515 1008516
1008539 1008542 1008544 1008545 1008547 1008548 1008550 1008554 1008556 1009761 1009762 1009764
1009765 1009772 1009806 1009812 1009824 1009829 1009847 1009848 1009869 1009881 1009882 1009886
1009887 1009891 1009892 1009901 1009919 1009926 1009929 1009936 1009946 1009961 1009998 1010001
1010005 1010014 1010016 1010018 1010029 1010030 1010044 1010067 1010071 1010092 1010103 1010111
1010128 1010130 1010132 1010133 1010161 1010171 1010172 1010180 1010183 1010185 1010188 1010217
1010218 1010222 1010223 1010226 1010227 1010229 1010231 1010232 1010233 1010250 1010252 1010254
1010256 1010344 1010345 1010354 1010357 1010364 1010368 1010369 1010370 1010371 1010372 1010374
1010375 1010382 1010384 1010385 1010386 1010388 1010392 1010399 1010410 1010411 1010413 1010417
1010418 1010424 1010431 1010439 1010447 1010450 1010454 1010455 1010456 1010457 1010458 1010463
1010465 1010466 1010469 1010471 1010484 1010498 1010499 1010511 1010513 1010515 1010516 1010518
1010526 1010534 1010535 1010554 1010556 1010566 1010567 1010570 1010572 1010578 1010597 1010600
1010606 1010614 1010615 1010617 1010631 1010635 1010638 1010647 1010650 1010652 1010653 1010654
1010655 1010661 1010670 1010675 1010676 1010677 1010679 1010680 1010685 1010696 1010705 1010717
1010728 1010735 1010740 1010746 1010758 1010766 1010821 1010826 1010836 1010841 1010855 1010899
1010901 1010915 1010917 1010929 1010935 1010936 1011066 1011070 1011071 1011072 1011076 1011079
1011080 1011082 1011088 1011090 1011099 1011101 1011102 1011115 1011116 1011125 1011130 1011131
1011142 1011170 1011175 1011189 1011190 1011209 1011210 1011230 1011236 1011245 1011261 1011262
1011265 1011290 1011313 1011318 1011335 1011345 1011350 1011354 1011358 1011364 1011367 1011377
1011387 1011388 1011395 1011418 1011427 1011428 1011431 1011434 1011450 1011505
````
