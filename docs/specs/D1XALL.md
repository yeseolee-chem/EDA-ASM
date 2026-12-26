# D1XALL — 채울 수 있는 칸을 모두 xTB로 계산하기 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XRC의 마지막 commit `b8a5f9a` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XALL.md`로 commit한다. **D1XTF.md를 대신한다.** D1XTF의 7,846행이 이 목록의 맨 앞에 그대로 들어 있다.
**새 코드와 결과:** `analysis/d1x/tfa/`, `analysis/d1x/tfa/results/`
**scratch:** `$A=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa` (새로 만든다)
**읽기만 하는 것 (수정·삭제 금지):** `analysis/d1x/`와 `analysis/deploy/`의 기존 코드와 결과(`DECISIONS.md`에 한 행을 더하는 것만 예외), D1XEZ의 scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x/ez`, D1XTF의 scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x/tf`, D1의 xTB 구조 `/gpfs/tmp_cpu2/yeseo1ee/g2r`, D1 실행 환경 `/gpfs/tmp_cpu2/yeseo1ee/d1`.
**순서:** 단계 0 점검 → 1 결정·코드 commit → 2 준비 잡 → 3 일꾼 하나 제출(세션 종료, 나머지는 저절로 이어짐) → 4 확인·보고 commit → **멈춤**

> **사용자 결정 (2026-12-26 21:41 KST):** "Xtb 계산 우선 진행하도록 해줘".
> **사용자 결정 (2026-12-27 06:38 KST):** "전부 다 계산하는 지시서 만들어줘". 표 전체는 128,000칸이고, 이 지시서는 그 가운데 채울 수 있는 칸을 모두 다룬다.
> **Claude가 정한 값 (사용자 확인 전):** 계산 순서(1절의 묶음 0~3), 추첨 번호 20261226, 한 번에 맡는 크기(200행), 일꾼 수 8.

- 8절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 한다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고 python은 돌리지 않는다. 상주 프로세스는 두지 않는다. MaxJobs 10, MaxSubmit 20이다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- **할 일.** 표 128,000칸 가운데 채울 수 있는 73,774칸을 채울 준비를 끝낸다. 47,227칸은 칸마다 가까운 쪽 전이상태 하나와 먼 쪽 전이상태 하나를 xTB로 찾는다(전이상태 94,454개). 26,547칸은 한쪽 이상이 고리 없는 direct 치환기라서 구조 없이 D1 값의 더하기로 채운다. DFT는 돌리지 않는다. 모델 예측도 하지 않는다.
- **채울 수 없는 54,226칸.** 48,022칸은 기준이 되는 D1 반응에서 쓸 수 있는 값이 나오지 않았고, 6,204칸은 기준 값들의 접근 방향이나 E/Z 형이 서로 달라서 더하기도 모델도 쓸 수 없다. 대부분 카보닐 일라이드(알켄, 알카인, 사이클로옥타인), 아조메타인 일라이드(알켄, 알카인, 사이클로옥타인), 나이트론 + 노보넨, 나이트릴 옥사이드 + 사이클로옥타인이다.

| 묶음 (이 순서로 계산) | 칸 | 전이상태 | 예상 core-h | 두 방향의 DFT가 같은 형으로 다 있는 칸 |
|---|---|---|---|---|
| 0. D1XTF의 목록: 조합 10개의 무작위 표본과 실험 후보 | 3,923 | 7,846 | 8,700 | 50개 (묶음 1과 합쳐서) |
| 1. 같은 조합 10개의 나머지 두 아릴 칸 | 27,957 | 55,914 | 62,100 | 위에 포함 |
| 2. 다른 조합의 두 아릴 칸과, H,H 값만 없는 50칸 | 10,777 | 21,554 | 23,900 | 9개 (아조메타인 일라이드 + 노보넨 8, + 알카인 1). 아자이드 + 알카인·사이클로옥타인 6,060칸은 0개 |
| 3. direct 자리에 고리(Ph, Bn, Ts)가 있는 칸 | 4,570 | 9,140 | 10,100 | 0개 |
| **합** | **47,227** | **94,454** | **104,800** | |
| 더하기로 채우는 direct 칸 (구조 없음) | 26,547 | 0 | 0 | 한쪽만 고리 없는 direct인 DFT 44행에서 더하기의 평균 오차 0.80 kcal/mol |

- **순서의 뜻.** 앞에서부터 계산하므로 언제 멈춰도 그때까지의 결과를 쓸 수 있다. 묶음 0이 끝나면 비율 주장을 할 수 있고, 묶음 1은 조합마다 무작위 순서라서 도중에 멈춰도 치우치지 않은 표본이다. 묶음 2와 3은 모델이 맞는지 DFT로 거의 확인되지 않았으므로 결과를 쓸 때 묶음 번호를 함께 적는다.
- **칸의 조건.** 두 방향의 전이상태와 기준 D1 반응(X,H / H,Y)이 같은 E/Z 형·같은 쪽이어야 한다. 묶음 0과 1은 H,H도 있어야 한다. 묶음 2와 3에서 H,H가 없으면 두 방향의 차이만 구하고 장벽의 합은 비워 둔다(두 방향에서 같은 반응이라 빼면 사라진다).
- **기준 반응의 방향.** H,Y 기준은 같은 방향(r1 또는 r2)의 D1 행만 쓴다. 아자이드 + 알카인·사이클로옥타인에서는 두 생성물이 구조 검색에서 서로 맞아 다른 방향의 행이 잡힐 수 있어서 `all_list.py`가 걸러 낸다. 일라이드는 H가 붙으면 양 끝이 같아 한 행을 두 방향에 쓴다.
- **예상 기간.** 두 아릴 행은 D1XEZ에서 하나에 평균 1.11 core-h였다. 24코어 일꾼 8개가 쉬지 않고 돌면 약 23일이다. 대기 시간까지 넣으면 5~10주로 본다(대기는 추정). 묶음 0만은 약 이틀이다.
- **하지 않는 것.** 모델 학습과 예측, DFT, 실패한 행을 다른 전이상태로 채우기.

## 2. 이름과 경로

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x A=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa
cd $WT
```

| 이름 | 뜻 |
|---|---|
| `tfa/results/rows_all.csv.gz` | 전이상태 94,454개의 목록. `layer` = 묶음 0~3, `block`, `chunk` |
| `tfa/results/sums_all.csv.gz` | 73,774칸의 더하기 값(strain, inter, solv, barrier의 가까운 쪽, 먼 쪽, 차이) |
| chunk (0–473) | 200행(100칸). 일꾼 하나가 한 번에 맡는 크기, 약 9시간 |
| block (`$A/b00`–`b24`) | 최대 4,000행. 다 끝나면 토큰을 만들고, 구조를 압축 파일 하나로 묶어 확인한 뒤 풀린 파일을 지운다 |
| 일꾼 | `work.slurm` 잡 하나(24코어, 48시간). 42시간까지 chunk를 이어서 맡고, 끝날 때 다음 일꾼을 낸다 |
| `$A/ctl/` | 조절하는 파일: `W_RUN`(일꾼 수), `NC`(일꾼당 코어), `HOLD`(새 일을 맡지 않음), `STOP`(프로그램이 멈춘 까닭) |
| kept / rebuilt / wrong / failed | autodE가 원하는 형을 줌 / 다른 형이 나와 `ez_build.py`로 다시 만듦 / 접근 방향이 다름 / 구조를 얻지 못함. 뒤의 둘은 예측하지 않는다 |

## 3. 방법

- D1XEZ와 같은 코드와 같은 설정이다. 전이상태는 `analysis/deploy/g2_deploy.py`(autodE 1.4.5(Young 2021), GFN2-xTB(Bannwarth 2019), ALPB 물)로 반응당 한 번 찾는다.
- E/Z 형이 목록과 다르면 `analysis/d1x/ez/ez_build.py`로 원하는 형을 다시 만든다. 접근 방향(over/away)이 목록과 다른 행은 쓰지 않는다.
- 토큰은 `m_x.py` → `feat_lf.py` → `tokens_lf.py`로 block마다 만들고, D1XEZ와 같은 게이트로 판정한다.
- 가까운 쪽과 먼 쪽은 생성물에서 두 치환기의 첫 원자 사이 결합 수로 가른다(3과 4, 사이클로옥타인은 4와 5). 두 아릴 칸에서는 D1XV2의 정의와 같다.

## 4. 단계 0–2 — 점검, commit, 준비

**단계 0 (점검)**

1. `git fetch origin d1x && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor b8a5f9a HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 45). **이 지시서의 결정 번호는 D-(N+1)이다.** 표에 "D1XALL"이 이미 있으면 STOP.
3. `$A`나 `analysis/d1x/tfa`가 이미 있으면 STOP.
4. **D1XTF가 이미 시작됐는지 본다.** `git cat-file -e HEAD:analysis/d1x/tf/SHA256SUMS`가 실패하고 `/gpfs/tmp_cpu2/yeseo1ee/d1x/tf`도 없으면 시작되지 않은 것이다. D1XTF는 돌리지 않는다. commit이 있으면 D1XTF를 그대로 두고 진행한다(준비 잡이 묶음 0을 D1XTF 몫으로 남긴다). 이때는 단계 3에서 `echo 2 > $A/ctl/W_RUN`으로 시작하고, D1XTF가 끝나면 8로 올린다. 폴더만 있고 commit이 없으면 STOP.
5. `ls /gpfs/tmp_cpu2/yeseo1ee/d1x/ez/donors.csv /gpfs/tmp_cpu2/yeseo1ee/g2r/ts_templates /gpfs/tmp_cpu2/yeseo1ee/g2r/lf/X182_lf.parquet >/dev/null`이 실패하면 STOP.

**단계 1 (commit)**

1. 이 파일을 `docs/specs/D1XALL.md`로 둔다. 11절의 파일은 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 8줄 모두 OK가 아니면 STOP.

```bash
mkdir -p analysis/d1x/tfa/jobs
awk -v q='````' '/^### `analysis\/d1x\/tfa\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XALL.md
sha256sum -c analysis/d1x/tfa/SHA256SUMS
```

2. 9절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XALL 1: D-<n>, rules and code (before any structure)` → push.

**단계 2 (준비 잡, 약 15분)**

1. `mkdir -p $A/logs && sbatch -p cpu1,cpu2 analysis/d1x/tfa/jobs/prep.slurm`
2. 로그 `$A/logs/d1all_prep_*.out`에 아래가 모두 있어야 한다. 아니면 STOP.
   - `near / far row by row: 6000 rows, 0 differ`가 두 번, 두 번째 줄에는 `against the ring rule: 3000 rows, 0 differ`도
   - `approach side: 181 transition states, 0 differ`, 기준 반응 차이 세 값이 모두 0
   - `(H,Y) rows of the other direction taken out: {'azide/C': 960, 'azide/D': 1520}`, 그 뒤에 같은 줄이 `{}`로 한 번 더
   - `cells 47227 | transition states 94454 | by layer {0: 7846, 1: 55914, 2: 21554, 3: 9140} | blocks 25 | chunks 474`
   - `cells: 73774 | with a sum of the difference: 73774 | direct 26547`
   - `prep ok 94454 rows in 25 blocks`, `disk: used …`, 마지막 줄 `PREP OK`
3. commit `D1XALL 2: the list of 94,454 transition states and the sums` → push. 넣을 것은 `results/`의 `rows_all.csv.gz`, `sums_all.csv.gz`, `count_all.csv`, `rows_tf.csv`, `pool_counts.csv`다. `pool.csv.gz`와 `pool_rest.csv.gz`는 넣지 않는다.

`rows_all.csv.gz (…) is not the registered list`로 멈추면 목록이 클러스터 밖에서 만든 것과 다르다는 뜻이다. 목록이나 sha256을 고치지 말고 STOP.

## 5. 단계 3 — 제출

```bash
mkdir -p $A/ctl && echo 8 > $A/ctl/W_RUN
sbatch -p cpu1,cpu2 --exclude=n116 analysis/d1x/tfa/jobs/work.slurm
```

- **일꾼은 하나만 낸다.** 시작하면 `W_RUN`개가 되도록 스스로 다른 일꾼을 내고, 끝날 때마다 다음 일꾼을 낸다. 세션이나 상주 프로세스가 필요 없다.
- 첫 일꾼이 돌기 시작했으면 로그에 `== next: chunk 0 0`과 `worker … submitted`가 있는지 한 번만 본다. 아직 대기 중이면 기다리지 않는다.
- 사용자에게 아래 표를 알리고 **세션을 끝낸다.** 기다리거나 되풀이해 조회하지 않는다.
- 계산이 도는 동안 `$WT`에서 브랜치를 바꾸거나 `analysis/d1x/tfa/`의 등록된 파일을 고치지 않는다. 다른 commit은 해도 된다.

| 하고 싶은 것 | 명령 |
|---|---|
| 얼마나 됐는지 보기 | `cat $A/progress.txt` |
| 다른 잡에 자리 내주기 | `echo 4 > $A/ctl/W_RUN`. 넘치는 일꾼은 맡은 chunk를 끝내고(최대 약 9시간) 스스로 끝난다 |
| 다시 늘리기 | `echo 8 > $A/ctl/W_RUN`. 돌고 있는 일꾼이 다음 chunk 앞에서 새 일꾼을 낸다 |
| 모두 멈추기 | `touch $A/ctl/HOLD`. 맡은 chunk까지만 하고 끝난다 |
| 다시 시작하기 | `rm $A/ctl/HOLD`, 그리고 위의 `sbatch` 한 줄 |

돌고 있는 일꾼을 `scancel`해도 결과는 망가지지 않는다. 끝난 반응은 남고, 맡았던 chunk는 다른 일꾼이 이어받는다. 다만 돌던 반응 6개는 처음부터 다시 한다.

## 6. 단계 4 — 확인과 보고

**세션이 할 일 (사용자가 물었거나 이어서 하라고 했을 때)**

1. `cat $A/progress.txt; cat $A/ctl/STOP 2>/dev/null; squeue -u $USER -n d1all`.
2. **`STOP`이 있으면** 그 줄과 가리키는 로그(`$A/b??/run/logs/rxn/<행>.log`)를 읽고 무엇이 어긋났는지 보고한다. 고친 뒤에는 `rm $A/ctl/STOP`(노드 때문이었으면 `rm $A/ctl/bad_nodes/*`도) 하고 5절의 `sbatch` 한 줄을 낸다. 등록된 파일을 고쳐야 하면 사용자에게 먼저 묻는다.
3. **일꾼이 하나도 없고 `STOP`도 `HOLD`도 없는데 chunk가 남았으면**(클러스터 점검 등) 5절의 `sbatch` 한 줄을 다시 낸다.
4. **묶음 0이 끝났으면**(`layer 0`의 calculated가 3,923이고 `$A/queue/done/tokens-0`, `tokens-1`이 있음) 사용자에게 알린다. 이때부터 표본의 예측을 할 수 있다. 예측은 모델이 확정된 뒤 다른 지시서로 한다. 나머지 계산은 계속 돈다.
5. **모두 끝났으면**(`$A/queue/done/final`이 있음) `results/REPORT_D1XALL.md`(한국어, 표 위주, 한 쪽)를 쓴다. 묶음과 골격 조합마다 kept, rebuilt, wrong, failed 수(`forms_all.csv.gz`), 두 방향이 모두 있는 칸 수, 토큰 수(`tokens_all.csv.gz`), 토큰 단계가 `FAILED`인 block, 실제 core-h와 날짜(`sacct`). commit `D1XALL 3: xTB structures and tokens` → push. 넣을 것은 `forms_all.csv.gz`, `tokens_all.csv.gz`, 보고서다. **여기서 멈춘다.** `$A`는 지우지 않는다.

## 7. 시험한 것과 처음 돌리는 것

| 시험한 것 (클러스터 밖) | 클러스터에서 처음 도는 것 |
|---|---|
| 목록 만들기 전체를 실제 매니페스트로 돌림. numpy 1.26.4 / pandas 2.3.3과 numpy 2.5.5 / pandas 3.1.2에서 목록과 더하기 값이 같다. 가까운 쪽·먼 쪽을 9,000행에서 두 가지 방법으로 견주어 차이 0 | 이 크기와 이 기간의 계산. xTB, 특징, 토큰 코드는 D1XEZ에서 돈 것과 같고 경로만 다르다 |
| 일꾼 잡 파일을 가짜 Slurm에서 160행으로 돌림(반응과 토큰 단계는 흉내). 정상, 시간 초과로 이어받기, 흔적 없이 죽은 일꾼, 오류를 내는 노드 빼기, 모두 실패하면 STOP, 토큰 게이트 실패, HOLD 뒤 다시 시작, 일꾼 줄이기, D1XTF 몫 남기기. 모든 행이 결과를 하나씩 가짐 | 실제 Slurm에서 계산 노드가 일꾼을 내는 것(D1XV2의 주기 잡은 같은 방식으로 돌았다), 여러 노드가 GPFS에서 일을 나누는 것 |
| 이미 있는 DFT 전이상태 99개로 형과 접근 방향을 읽어, 쓰지 않는 형 8개를 바르게 가름. 압축 파일은 지우기 전에 모든 파일의 sha256을 다시 견줌 | block 하나의 실제 크기. 준비 잡이 D1XEZ의 크기로 어림하고, 일꾼이 12시간마다 전체 사용량을 재서 275 GiB를 넘으면 STOP |

## 8. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `b8a5f9a`의 후손이 아님, 마지막 결정 번호 < 45, "D1XALL"이 이미 있음, `$A`나 `analysis/d1x/tfa`가 이미 있음, D1XTF의 폴더만 있고 commit이 없음, D1XEZ나 D1의 파일이 없음 |
| 1 | 11절 파일의 sha256 불일치 |
| 2 | `prep.slurm`이 `PREP OK`로 끝나지 않음(목록이 다름, 디스크 270 GiB 초과 등) |
| 도는 중 (프로그램이 `$A/ctl/STOP`에 적고 새 일을 멈춤) | chunk 하나에서 세 번 뒤에도 20 % 넘게 결과가 없음, 노드 4개가 오류를 냄, 같은 일을 12번 맡아도 안 끝남, 묶음 0·1의 block에서 쓸 수 있는 행이 80 % 미만이거나 접근 방향이 어긋난 행이 1 % 초과, 토큰 단계가 block 2개에서 실패, 사용량 275 GiB 초과 |
| 언제든 | 목록·규칙·방법을 바꾸고 싶어짐, 실패한 행을 다른 전이상태로 채우고 싶어짐, 기존 파일을 고쳐야 함, 사용자의 다른 잡을 건드려야 함, force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 9. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 결정(2026-12-26 21:20 KST): 모델로 채운 표에서 1~5번 주장을 하고 5번(설계표)을 실험으로 확인한다. 21:41 KST: "Xtb 계산 우선 진행하도록 해줘". 2026-12-27 06:38 KST: "전부 다 계산하는 지시서 만들어줘". 실행 지시서 `docs/specs/D1XALL.md`(D1XTF.md를 대신함). | (1) **목록(구조를 만들기 전 고정).** 표 128,000칸 가운데 채울 수 있는 73,774칸. 47,227칸은 가까운 쪽과 먼 쪽 전이상태를 하나씩 xTB로 찾는다(94,454개, seed 20261226). 26,547칸은 고리 없는 direct 치환기가 있어 D1 값의 더하기로 채운다. (2) **순서.** 묶음 0 = 조합 10개에서 360칸씩의 무작위 표본과 실험 후보, 1 = 같은 조합의 나머지, 2 = 다른 조합, 3 = direct 자리에 고리가 있는 칸. 후보는 비율 계산에 넣지 않고, 묶음 2와 3은 DFT로 거의 확인되지 않았다고 함께 적는다. (3) **방법.** D1XEZ와 같은 xTB 경로. 다른 E/Z 형은 다시 만들고, 접근 방향이 다른 행은 쓰지 않는다. 보충하지 않는다. (4) **범위.** 구조와 토큰까지. 예측은 모델이 확정된 뒤 따로 하고, 주장에 쓰는 모든 예측은 확정된 모델 하나에서 낸다. |

## 10. 참고문헌 (DOI는 OpenAlex에서 확인)

- Young, T. A., Silcock, J. J., Sterling, A. J. & Duarte, F. autodE: automated calculation of reaction energy profiles—application to organic and organometallic reactions. *Angew. Chem. Int. Ed.* (2021). https://doi.org/10.1002/anie.202011941
- Bannwarth, C., Ehlert, S. & Grimme, S. GFN2-xTB—an accurate and broadly parametrized self-consistent tight-binding quantum chemical method with multipole electrostatics and density-dependent dispersion contributions. *J. Chem. Theory Comput.* (2019). https://doi.org/10.1021/acs.jctc.8b01176

## 11. 파일 (4절의 명령으로 꺼낸다)

### `analysis/d1x/tfa/SHA256SUMS`

````text
7afcefffc9155125fbe716073b5817139a14a6fdf46e6090988f1131cba6df09  analysis/d1x/tfa/rules_tf.json
bffd09f3d9d6f6bd9b0b28a2b4917d9767f7a7a9edf7f9e2c00af4ac8acf72e3  analysis/d1x/tfa/tf_list.py
b9cd06c23a8e361ebc5d9ad801480e4c4a6a22eb26a7bda24fd6b8c809778cd2  analysis/d1x/tfa/rules_all.json
c4b1841923f8bce8686b7f58566fe45903e051b0065d094d072e95df011546ac  analysis/d1x/tfa/all_list.py
1af7a539d25067c120fde89e300e72d250d831a3128938a77efad3a82bb3d484  analysis/d1x/tfa/all_run.py
384aa86f93afeecead59740c79ee5864a7f2a913c847464343b98ab3b03f5ab4  analysis/d1x/tfa/jobs/env_all.sh
919bd6d8dd8a4c4472851e0ecd113ae9ecb491c13aacb9da7ef24018d0342cf6  analysis/d1x/tfa/jobs/prep.slurm
7a07cd29dfa93b179cd1c32e940917842fa5094b6871e29a91865690abfb4de2  analysis/d1x/tfa/jobs/work.slurm
````

### `analysis/d1x/tfa/rules_tf.json`

````json
{
 "spec": "docs/specs/D1XTF.md",
 "seed": 20261226,
 "n_cells": 360,
 "candidates": {
  "core": "nitrone/A",
  "alkenes": [
   "m-CN",
   "m-NMe2",
   "m-NO2",
   "m-Ph",
   "m-SMe",
   "p-Bn",
   "p-Me",
   "p-NMe2",
   "p-OMe",
   "p-tBu"
  ],
  "positions": [
   "m",
   "p"
  ],
  "groups_out": [
   "OH",
   "NH2"
  ],
  "n_cells": 360
 },
 "n_rows": 7846,
 "rows_sha256": "476246cb1d76062f45e0b3a19cf61d8da7ef31dc11d5f74e258e33bfe0ce6291"
}
````

### `analysis/d1x/tfa/tf_list.py`

````python
#!/usr/bin/env python3
"""tf_list.py - D1XTF: the two-aryl cells that are filled with the model: a random sample and the candidates of the experiment.

    python tf_list.py pool   # rows with an o/m/p aryl on both reactants, 10 skeleton combinations -> results/pool.csv.gz, pool_counts.csv
    python tf_list.py check  # the side rule against the DFT structures, near / far row by row, references against the earlier table
    python tf_list.py pick   # the cells to fill -> results/rows_tf.csv

Uses committed files only; no label value is read (forms and sides of the references say which reaction a reference is).
  near / far   = shortest path between the two aryl rings in the product, as in D1XV2 (A, B, C: 3 / 4 bonds; D: 4 / 5)
  references   = rule of surrogate/anchor_map.py: the D1 row of (X,H), (H,Y), (H,H) whose product is contained in the row's
                 product with its stereochemistry (mirror image allowed); same regio breaks a tie; failed D1 rows do not count
  form         = E/Z form of the (X,H) reference: the form in which the row is built
  approach     = over / away, fixed by form and product: s = (+1 if X stands on the same face of the new ring as the alkene
                 substituent (A) or ring (B), else -1); ylides: over if (form t) == (s = +1), nitrones the other way round
  clean        = all three references exist, and all sides that exist among (X,Y), (X,H), (H,Y), (H,H) are the same
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tf
D1X = HERE.parent if (HERE.parent / "ez").is_dir() else Path(sys.argv.pop())      # analysis/d1x
RES, EZ = HERE / "results", D1X / "ez"
RULES = HERE / "rules_tf.json"
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
ARYL = ("o", "m", "p")
CORES = ("azide/A", "azide/B", "carbonyl ylide/B", "nitrile oxide/A", "nitrile oxide/B", "nitrile oxide/C", "nitrile oxide/D",
         "nitrone/A", "nitrone/C", "nitrone/D")           # the combinations with clean two-aryl DFT labels
BENT = ("nitrone", "azomethine ylide", "carbonyl ylide")
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")
NEAR = {"A": 3, "B": 3, "C": 3, "D": 4}


def stop(msg):
    print("STOP:", msg)
    raise SystemExit(3)


@lru_cache(20000)
def mol(s):
    return Chem.MolFromSmiles(s)


def mirror(m):
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t in (CW, CCW):
            a.SetChiralTag(CCW if t == CW else CW)
    return m


@lru_cache(20000)
def mirrored(s):
    return mirror(mol(s))


# ------------------------------------------------------------------ approach side from form and product
def parity(a, b):
    p, s = [a.index(x) for x in b], 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            s = -s if p[i] > p[j] else s
    return s


def face(m, ring, i, sub):
    """+1 / -1: the face of the ring on which neighbour sub of ring atom i stands; None if i is no stereocentre"""
    a = m.GetAtomWithIdx(i)
    if a.GetChiralTag() not in (CW, CCW):
        return None
    nb, k = [b.GetOtherAtomIdx(i) for b in a.GetBonds()], ring.index(i)
    p, n = ring[k - 1], ring[(k + 1) % len(ring)]
    if len(nb) == 3:
        order, want = nb + ["H"], [p, n, sub, "H"]
    else:
        order, want = nb, [p, n, sub, next(x for x in nb if x not in (p, n, sub))]
    return (1 if a.GetChiralTag() == CW else -1) * parity(order, want)


def relative(mapped, skeleton):
    """+1 if X and the alkene substituent (A) or ring (B) stand on the same face of the new ring, -1 if not, None if undefined"""
    left, right = mapped.split(">>")
    m = Chem.MolFromSmiles(right)
    frag = [{a.GetAtomMapNum() for a in Chem.MolFromSmiles(x).GetAtoms()} for x in left.split(".")]
    new = [(b.GetBeginAtom(), b.GetEndAtom()) for b in m.GetBonds() if (b.GetBeginAtom().GetAtomMapNum() in frag[0]) != (b.GetEndAtom().GetAtomMapNum() in frag[0])]
    ends = [(u, v) if u.GetAtomMapNum() in frag[0] else (v, u) for u, v in new]                # (dipole atom, alkene atom)
    both = {a.GetIdx() for e in ends for a in e}
    rings = [list(r) for r in m.GetRingInfo().AtomRings()]
    ring = next(r for r in rings if len(r) == 5 and both <= set(r))
    alk = [v.GetIdx() for _, v in ends]
    out = lambda i: [b.GetIdx() for b in m.GetAtomWithIdx(i).GetNeighbors() if b.GetIdx() not in ring]  # noqa: E731
    fx = next((face(m, ring, u.GetIdx(), out(u.GetIdx())[0]) for u, _ in ends if u.GetChiralTag() in (CW, CCW) and len(out(u.GetIdx())) == 1), None)
    fy = None
    for i in alk:
        q = out(i)
        if skeleton == "B":
            q = [j for j in q if any(j in r and set(alk) <= set(r) for r in rings)]
        if q and m.GetAtomWithIdx(i).GetChiralTag() in (CW, CCW):
            fy = face(m, ring, i, q[0])
            break
    return None if fx is None or fy is None else fx * fy


def approach(dipole, skeleton, form, mapped):
    if dipole not in BENT or skeleton not in ("A", "B"):
        return ""
    s = relative(mapped, skeleton)
    if s is None or form not in ("c", "t"):
        return "unknown"
    return "over" if ((form == "t") == (s > 0)) != (dipole == "nitrone") else "away"


# ------------------------------------------------------------------ tables
def interior():
    """rows of the ten combinations with a substituted aryl (o, m, p) on both reactants"""
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    M = M[(M.dipole + "/" + M.skeleton).isin(CORES) & M.attach_R1.isin(ARYL) & M.attach_R2.isin(ARYL)].copy()
    M["core"] = M.dipole + "/" + M.skeleton
    t = M.ts_id.str.extract(TS_ID.pattern)
    M["r"], M["face"] = t.r, t.face.fillna("")
    return M


def d1_rows():
    """cell -> list of (rxn_id, regio, product); usable rows only: structure not failed, zero known"""
    F = pd.read_csv(EZ / "results" / "forms.csv", keep_default_na=False, dtype=str)
    F = F[(F.set == "D1") & (F.result != "failed")]
    X = pd.read_csv(EZ / "d1_fix.csv", keep_default_na=False, dtype=str).set_index("rxn_id")
    F = F[~F.rxn_id.isin(X.index[X.zero_shift == "drop"])]
    T = pd.read_csv(D1X.parent / "d1_g2" / "results" / "X_targets.csv", dtype=str, usecols=["rxn_id", "ts_id", "product_smiles"]).set_index("rxn_id")
    T = T.loc[F.rxn_id]
    t = T.ts_id.str.extract(TS_ID.pattern)
    cells = {}
    for rid, c, r, p in zip(T.index, t.cell, t.r, T.product_smiles):
        cells.setdefault(c, []).append((rid, r, p))
    form = dict(zip(F.rxn_id, F.want.where(F.want.isin(["c", "t"]), "")))
    return cells, form, X.side.to_dict()


def reference(product, cell, r, cells):
    t = mol(product)
    hit = [(rid, rr) for rid, rr, p in cells.get(cell, []) if t.HasSubstructMatch(mol(p), useChirality=True) or t.HasSubstructMatch(mirrored(p), useChirality=True)]
    if len(hit) > 1:
        hit = [h for h in hit if h[1] == r]
    return hit[0][0] if len(hit) == 1 else ""


def ring_path(rec):
    """bonds between the aryl ring of the dipole and the aryl ring of the alkene or alkyne, in the product"""
    left, right = rec.mapped_smiles.split(">>")
    m = Chem.MolFromSmiles(right)
    dip = {a.GetAtomMapNum() for a in Chem.MolFromSmiles(left.split(".")[0]).GetAtoms()}
    D = Chem.GetDistanceMatrix(m)
    six = [r for r in m.GetRingInfo().AtomRings() if len(r) == 6 and all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    side = [{m.GetAtomWithIdx(i).GetAtomMapNum() in dip for i in r} for r in six]
    X, Y = ([r for r, q in zip(six, side) if q == {v}] for v in (True, False))
    return int(min(D[i][j] for x in X for y in Y for i in x for j in y))


def work(args):
    recs, cells, form, side = args
    out = []
    for job, cell_id, core, r, fc, product, mapped, cx, cy, ch in recs:
        xh, hy, hh = (reference(product, c, r, cells) for c in (cx, cy, ch))
        dipole, sk = core.split("/")
        f = form.get(xh, "")
        s = approach(dipole, sk, f, mapped) if xh else ""
        q = [s] + [side.get(k, "") for k in (xh, hy, hh) if k]
        ok = bool(xh and hy and hh) and s != "unknown" and len({v for v in q if v}) <= 1
        out.append((job, cell_id, core, r, fc, xh, hy, hh, f, s, "/".join(v or "-" for v in q), int(ok)))
    return out


def cmd_pool(n_proc=3):
    M, _seen = interior(), set()
    key = M.core + "|" + M.R2 + "|" + M.r                     # the label r1 / r2 changes its meaning with Y, so the path is measured
    path = {k: NEAR[k.split("|")[0][-1]] - ring_path(x) for k, x in zip(key, M.itertuples()) if k not in _seen and not _seen.add(k)}
    if any(v not in (0, -1) for v in path.values()):
        stop(f"ring paths {path}")
    side_of = dict(zip(M.job_id, key.map({k: "near" if v == 0 else "far" for k, v in path.items()})))
    cells, form, side = d1_rows()
    cols = ["job_id", "cell_id", "core", "r", "face", "product_smiles", "mapped_smiles", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH"]
    recs = list(M[cols].itertuples(index=False, name=None))
    k = 500
    with Pool(n_proc) as p:
        out = [x for part in p.imap(work, ((recs[i:i + k], cells, form, side) for i in range(0, len(recs), k))) for x in part]
    P = pd.DataFrame(out, columns=["job_id", "cell_id", "core", "r", "face", "rxn_XH", "rxn_HY", "rxn_HH", "form", "approach", "sides", "clean"])
    P["side"] = P.job_id.map(side_of)
    RES.mkdir(exist_ok=True)
    with open(RES / "pool.csv.gz", "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(P.to_csv(index=False).encode())
    P["all_refs"] = (P.rxn_XH != "") & (P.rxn_HY != "") & (P.rxn_HH != "")
    C = P.groupby("core").agg(cells=("cell_id", "nunique"), ts=("job_id", "size"), all_refs=("all_refs", "sum"), clean=("clean", "sum")).reset_index()
    C.to_csv(RES / "pool_counts.csv", index=False)
    print(C.to_string())


def pairs(P, seed):
    """one near and one far transition state per cell, drawn as D1X v1 and v2 were: one clean TS of the cell at random, then a
    clean TS on the other side, of the same face where there is one; both TS in the same E/Z form (one reactant zero)"""
    K = P[P.clean == 1].sort_values("job_id")
    out = []
    for k, (core, g) in enumerate(sorted(K.groupby("core"), key=lambda q: q[0])):
        rng = np.random.default_rng([seed, k])
        cells = [list(c.itertuples(index=False)) for _, c in g.groupby("cell_id") if c.side.nunique() == 2]
        for i in rng.permutation(len(cells)):
            c = cells[i]
            for j in rng.permutation(len(c)):
                q = [x for x in c if x.side != c[j].side and x.form == c[j].form]
                q = [x for x in q if x.face == c[j].face] or q
                if q:
                    n, f = sorted((c[j], q[rng.integers(len(q))]), key=lambda x: x.side, reverse=True)
                    out.append((core, c[j].cell_id, n.job_id, f.job_id, n.face, f.face, n.form, n.approach, n.rxn_XH, f.rxn_XH, n.rxn_HY, f.rxn_HY, n.rxn_HH, f.rxn_HH))
                    break
    W = pd.DataFrame(out, columns=["core", "cell_id", "job_id_near", "job_id_far", "face_near", "face_far", "form", "approach", "rxn_XH_near", "rxn_XH_far", "rxn_HY_near", "rxn_HY_far", "rxn_HH_near", "rxn_HH_far"])
    W.insert(1, "rank", W.groupby("core").cumcount() + 1)      # random order of the cells of a core
    return W


def check():
    """approach against ez_side.py on the DFT transition states of the interior; references against anchors_d1x_p4.csv"""
    sys.path.insert(0, str(EZ))
    import ez_side
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    n = bad = 0
    for d in (D1X / "results", D1X / "v2" / "results"):
        lab = {r["job_id"]: r for r in json.loads((d / "labels_d1x.json").read_text())}
        with tarfile.open(d / "geometries_d1x.tar.gz") as t:
            for x in t:
                j, name = x.name.split("/")[-2:]
                if name != "ts.xyz" or j not in lab or lab[j]["dipole"] not in BENT or lab[j]["skeleton"] not in ("A", "B"):
                    continue
                r = lab[j]
                got = ez_side.side(*ez_side.read_xyz(t.extractfile(x).read().decode()), r["formed_pairs_ts"], r["dipole"], r["skeleton"])
                want = approach(r["dipole"], r["skeleton"], r.get("ts_dipole_config") or "", M.at[j, "mapped_smiles"])
                if want != "unknown":
                    n, bad = n + 1, bad + (want != got)
    A = pd.read_csv(D1X / "surrogate" / "results" / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    P = pd.read_csv(RES / "pool.csv.gz", dtype=str, keep_default_na=False).set_index("job_id")
    j = A.index.intersection(P.index)
    usable = {rid for v in d1_rows()[0].values() for rid, _, _ in v}
    diff = {k: int(sum(a != b for a, b in zip(A.loc[j, k], P.loc[j, k]) if a in usable or b)) for k in ("rxn_XH", "rxn_HY", "rxn_HH")}
    S = interior().sample(6000, random_state=1)
    wrong = sum(("near" if ring_path(x) == NEAR[x.skeleton] else "far") != P.at[x.job_id, "side"] for x in S.itertuples())
    print(f"near / far row by row: {len(S)} rows, {wrong} differ")
    print(f"approach side: {n} transition states, {bad} differ | references of {len(j)} earlier rows, different: {diff}")
    if bad or wrong:
        stop("approach side or near / far")


def candidates(P, rule):
    """nitrone + alkene, a few alkenes with many nitrones each: the D1 sum gives one near minus far gap per alkene, whatever the
    nitrone, so the order of the nitrones tests what lies beyond the sum. Chosen on purpose: not part of the random sample"""
    q = rule["candidates"]
    K = P[(P.core == q["core"]) & (P.clean == 1) & P.R2.isin(q["alkenes"]) & P.R1.str[0].isin(q["positions"]) & ~P.R1.str[2:].isin(q["groups_out"])]
    g = K.groupby("cell_id")
    if g.ngroups != q["n_cells"] or (g.size() != 2).any() or (g.side.nunique() != 2).any() or set(K.approach) != {"away"}:
        stop("candidate cells")
    return set(K.job_id)


def cmd_pick():
    """n_cells cells per combination, drawn at random from the cells with a clean transition state in both directions; candidates"""
    P = pd.read_csv(RES / "pool.csv.gz", dtype=str, keep_default_na=False).assign(clean=lambda d: d.clean.astype(int))
    rule = json.loads(RULES.read_text())
    W = pairs(P, rule["seed"])
    C = pd.read_csv(RES / "pool_counts.csv").set_index("core")
    C["eligible"] = W.groupby("core").size()
    W = W[W["rank"] <= rule["n_cells"]]
    C["drawn"] = W.groupby("core").size()
    if len(C) != len(CORES) or (C.drawn != rule["n_cells"]).any():
        stop(f"cells drawn {C.drawn.to_dict()}")
    M = interior().set_index("job_id")
    P["R1"], P["R2"] = M.R1.loc[P.job_id].to_numpy(), M.R2.loc[P.job_id].to_numpy()
    P["sample"], P["candidate"] = (P.job_id.isin(x).astype(int) for x in (set(W.job_id_near) | set(W.job_id_far), candidates(P, rule)))
    R = P.loc[P["sample"] + P.candidate > 0, ["job_id", "cell_id", "core", "R1", "R2", "side", "form", "approach", "rxn_XH", "rxn_HY", "rxn_HH", "sample", "candidate"]]
    R = R.sort_values(["core", "cell_id", "side"]).reset_index(drop=True)
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or (g.side.nunique() != 2).any() or (g.size() != 2).any() or (g[["sample", "candidate"]].nunique() != 1).any().any() or (R[["rxn_XH", "rxn_HY", "rxn_HH"]] == "").any().any():
        stop("a row twice, a cell without both directions, or a missing reference")
    R.to_csv(RES / "rows_tf.csv", index=False)
    C.reset_index().to_csv(RES / "pool_counts.csv", index=False)
    print(C.to_string(), "\ntransition states", len(R), "| sample", R["sample"].sum(), "| candidates", R.candidate.sum(), "| both", (R["sample"] * R.candidate).sum())


if __name__ == "__main__":
    dict(pool=cmd_pool, pick=cmd_pick, check=check)[sys.argv[1]]()
````

### `analysis/d1x/tfa/rules_all.json`

````json
{
 "spec": "docs/specs/D1XALL.md",
 "seed": 20261226,
 "block_rows": 4000,
 "chunk_rows": 200,
 "n_rows": 94454,
 "n_cells": 47227,
 "n_blocks": 25,
 "n_chunks": 474,
 "rows_sha256": "9ade4d1ff8c0b002f253943c7d1491c3da1e5f1cdc7ef8159f872e5bec2b2b3e"
}
````

### `analysis/d1x/tfa/all_list.py`

````python
#!/usr/bin/env python3
"""all_list.py - D1XALL: every cell that can be filled, in the order in which it is calculated. Run after tf_list.py pool, check, pick.

    python all_list.py pool    # all cells outside the ten checked combinations of tf_list.py -> results/pool_rest.csv.gz, side check
    python all_list.py order   # layers 0-3, blocks, chunks -> results/rows_all.csv.gz, count_all.csv
    python all_list.py sums    # what adding the D1 effects gives, for every cell with references -> results/sums_all.csv.gz

One near and one far transition state per cell, drawn by tf_list.pairs (same E/Z form, clean references, same face where there is one).
  layer 0  the 7,846 rows of D1XTF: the random sample of 360 cells per checked combination and the candidates of the experiment
  layer 1  the other two-aryl cells of the ten checked combinations, in the random order of the same draw
  layer 2  two-aryl cells of the other ten combinations, where next to no DFT label checks the model, and the cells of the ten that
           lack only the (H,H) row
  layer 3  cells with a phenyl, benzyl or tosyl bound directly on one or both reactants (the ring is there, the sum is not enough)
  direct   all other cells with a direct substituent: no structure, the D1 sum is their value
near = the first atoms of the two substituents are 3 bonds apart in the product (D: 4), far = one more; for two aryls this is the
shortest path between the rings, as in D1XV2.
clean (layers 2, 3, direct) = as in tf_list.py, but a missing (H,H) row is allowed: it cancels in near minus far, because the
unsubstituted reactants give one and the same reaction both ways (same face and approach side). Without it there is a sum for the
difference, none for the barrier.
(H,Y) of an azide, nitrile oxide or nitrone = the D1 row of the same direction. The substructure test of tf_list.py asks for the
direction only when two rows fit; on alkynes and cyclooctynes the two products with H on the azide are aromatic triazoles that fit each
other, so a lone row of the other direction would be taken. The ylides with H have two equal ends: one row serves both directions.
A block (4,000 rows) is finished, turned into tokens and packed before the next ones fill the disk; a chunk (200 rows) is what one job
takes at a time. No label is read by pool and order; sums reads D1 labels only.
"""
from __future__ import annotations

import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfa
sys.path.insert(0, str(HERE))
import tf_list as L  # noqa: E402                            the registered list of D1XTF, unchanged

RES, RULES = HERE / "results", HERE / "rules_all.json"
RING = ("Ph", "Bn", "Ts")
COLS = ["job_id", "cell_id", "core", "r", "face", "product_smiles", "mapped_smiles", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH"]
OUT = ["job_id", "cell_id", "core", "R1", "R2", "side", "face", "form", "approach", "rxn_XH", "rxn_HY", "rxn_HH"]


def write_gz(path, df):
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(df.to_csv(index=False, lineterminator="\n").encode())


def read(name):
    return pd.read_csv(RES / name, dtype=str, keep_default_na=False)


def sub_path(mapped):
    """bonds in the product between the first atom of X (on an end of the dipole) and the first atom of Y (on the skeleton)"""
    left, right = mapped.split(">>")
    dip, enp = (Chem.MolFromSmiles(x) for x in left.split("."))
    n = [{a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()} for m in (dip, enp)]
    m = Chem.MolFromSmiles(right)
    at = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}
    new = [(b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()) for b in m.GetBonds()
           if (b.GetBeginAtom().GetAtomMapNum() in n[0]) != (b.GetEndAtom().GetAtomMapNum() in n[0])]
    u, v = zip(*((a, b) if a in n[0] else (b, a) for a, b in new))
    out = lambda q, i, S: [x.GetIdx() for x in q.GetAtomWithIdx(i).GetNeighbors() if x.GetIdx() not in S and x.GetAtomicNum() > 1]  # noqa: E731
    ends = [n[0][i] for i in u]
    mid = {x.GetIdx() for x in dip.GetAtomWithIdx(ends[0]).GetNeighbors()} & {x.GetIdx() for x in dip.GetAtomWithIdx(ends[1]).GetNeighbors()}
    X = [j for i in ends for j in out(dip, i, {*ends, *mid})]
    S, grow = {n[1][i] for i in v}, True
    while grow:                                           # the ring system of the skeleton
        more = {i for r in enp.GetRingInfo().AtomRings() if S & set(r) for i in r} - S
        S, grow = S | more, bool(more)
    Y = [j for i in S for j in out(enp, i, S)]
    if len(X) != 1 or len(Y) != 1 or len(mid) != 1:
        L.stop(f"substituents of {mapped}: {X} {Y}")
    d = Chem.GetDistanceMatrix(m)
    return int(d[at[dip.GetAtomWithIdx(X[0]).GetAtomMapNum()]][at[enp.GetAtomWithIdx(Y[0]).GetAtomMapNum()]])


def rest():
    """all rows but the two-aryl rows of the ten checked combinations"""
    M = pd.read_csv(L.D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    M["core"] = M.dipole + "/" + M.skeleton
    ar = [M[c].isin(L.ARYL) for c in ("attach_R1", "attach_R2")]
    ring = [a | M[c].isin(RING) for a, c in zip(ar, ("R1", "R2"))]
    M["layer"] = np.where(ar[0] & ar[1], np.where(M.core.isin(L.CORES), "", "2"), np.where(ring[0] & ring[1], "3", "direct"))
    M = M[M.layer != ""].copy()
    t = M.ts_id.str.extract(L.TS_ID.pattern)
    M["r"], M["face"] = t.r, t.face.fillna("")
    return M


def clean(P):
    """references of (X,H) and (H,Y) there, approach known, one side among all that have one"""
    q = P.sides.str.replace("-", "").str.split("/")
    return ((P.rxn_XH != "") & (P.rxn_HY != "") & (P.approach != "unknown") & (q.map(lambda v: len(set(v) - {""})) <= 1)).astype(int)


def same_direction(P, cells):
    """rxn_HY, emptied where the row belongs to the other direction of a dipole with two different ends"""
    r_of = {rid: r for v in cells.values() for rid, r, _ in v}
    other = (P.rxn_HY != "") & ~P.core.str.contains("ylide") & (P.rxn_HY.map(r_of) != P.r)
    print("(H,Y) rows of the other direction taken out:", P[other].groupby("core").size().to_dict())
    return P.rxn_HY.mask(other, "")


def cmd_pool(n_proc=4):
    M = rest()
    key, path = M.core + "|" + M.R2 + "|" + M.r, {}
    for k, s in zip(key, M.mapped_smiles):
        if k not in path:
            path[k] = sub_path(s) - L.NEAR[k.split("|")[0][-1]]
    if set(path.values()) != {0, 1}:
        L.stop(f"paths {sorted(set(path.values()))}")
    side = dict(zip(M.job_id, key.map({k: "far" if v else "near" for k, v in path.items()})))
    S = M.sample(6000, random_state=1)
    wrong = sum(sub_path(s) - L.NEAR[c[-1]] != (side[j] == "far") for j, c, s in zip(S.job_id, S.core, S.mapped_smiles))
    I = L.interior().sample(3000, random_state=1)         # the same rule on rows that tf_list.py has already judged by the rings
    old = read("pool.csv.gz").set_index("job_id").side
    differ = sum(("far" if sub_path(s) > L.NEAR[c[-1]] else "near") != old[j] for j, c, s in zip(I.job_id, I.core, I.mapped_smiles))
    print(f"near / far row by row: {len(S)} rows, {wrong} differ | against the ring rule: {len(I)} rows, {differ} differ")
    if wrong or differ:
        L.stop("near / far")
    cells, form, d1side = L.d1_rows()
    recs, k = list(M[COLS].itertuples(index=False, name=None)), 500
    with Pool(n_proc) as p:
        out = [x for part in p.imap(L.work, ((recs[i:i + k], cells, form, d1side) for i in range(0, len(recs), k))) for x in part]
    P = pd.DataFrame(out, columns=["job_id", "cell_id", "core", "r", "face", "rxn_XH", "rxn_HY", "rxn_HH", "form", "approach", "sides", "clean"])
    P["side"], P["layer"], P["R1"], P["R2"] = P.job_id.map(side), M.layer.to_numpy(), M.R1.to_numpy(), M.R2.to_numpy()
    P["rxn_HY"] = same_direction(P, cells)
    P["clean"] = clean(P)
    write_gz(RES / "pool_rest.csv.gz", P)
    print(P.groupby(["layer", "core"]).agg(cells=("cell_id", "nunique"), ts=("job_id", "size"), clean=("clean", "sum")).unstack(0).to_string())


def rows_of(W, P):
    """pairs() has one line per cell; one line per transition state, near first, in the order of the pairs"""
    P = P.set_index("job_id")
    ids = W[["job_id_near", "job_id_far"]].to_numpy().ravel()
    return P.loc[ids].reset_index()[OUT].assign(rank=np.repeat(W["rank"].to_numpy(), 2))


def cmd_order():
    rule = json.loads(RULES.read_text())
    first = read("rows_tf.csv")
    old = read("pool.csv.gz")
    I = L.interior().set_index("job_id")
    old["clean"], old["R1"], old["R2"] = old.clean.astype(int), I.R1.loc[old.job_id].to_numpy(), I.R2.loc[old.job_id].to_numpy()
    new = read("pool_rest.csv.gz")
    new["clean"] = new.clean.astype(int)
    part = []
    A = rows_of(L.pairs(old, rule["seed"]), old)          # the draw of D1XTF, all ranks
    A = A.sort_values(["rank", "core", "cell_id"], kind="stable")
    done = A.job_id.isin(set(first.job_id))
    if done.sum() != len(first):
        L.stop(f"{len(first) - done.sum()} rows of D1XTF are not in the draw")
    part += [A[done].assign(layer=0), A[~done].assign(layer=1)]
    if (old.rxn_HY != same_direction(old, L.d1_rows()[0])).any():
        L.stop("a reference of the ten combinations belongs to the other direction")
    old["clean"] = clean(old)                             # the rule for a missing (H,H) row, on the cells that the draw left out
    late = old[~old.cell_id.isin(set(A.cell_id))]
    for n in (2, 3):
        P = pd.concat([new[new.layer == str(n)], late]) if n == 2 else new[new.layer == str(n)]
        part.append(rows_of(L.pairs(P, rule["seed"] + n), P).sort_values(["rank", "core", "cell_id"], kind="stable").assign(layer=n))
    R, b = [], 0
    for T in part:
        i = np.arange(len(T))
        R.append(T.assign(block=b + i // rule["block_rows"]))
        b = int(R[-1].block.max()) + 1
    R = pd.concat(R, ignore_index=True)
    i = R.groupby("block").cumcount() // rule["chunk_rows"]
    R["chunk"] = (R.block.astype(str) + "-" + i.astype(str)).factorize()[0]
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or (g.size() != 2).any() or (g.side.nunique() != 2).any() or (g.form.nunique() != 1).any() or (g.chunk.nunique() != 1).any() or (R[["rxn_XH", "rxn_HY"]] == "").any().any():
        L.stop("a row twice, a cell without both directions, in two forms or in two chunks, or a missing reference")
    write_gz(RES / "rows_all.csv.gz", R)
    C = R.groupby(["layer", "core"]).agg(cells=("cell_id", "nunique")).cells.unstack(0, fill_value=0)
    C.to_csv(RES / "count_all.csv", lineterminator="\n")
    print(C.to_string())
    print("cells", g.ngroups, "| transition states", len(R), "| by layer", R.layer.value_counts().sort_index().to_dict(), "| blocks", R.block.max() + 1, "| chunks", R.chunk.max() + 1)


def cmd_sums():
    """D1 sum of the near and the far row of every cell with references, and near minus far; empty where a reference is missing"""
    sys.path.insert(0, str(L.EZ))
    import ez_run as R                                    # labels with the corrected zero of the azomethine ylides
    rule, D, CH = json.loads(RULES.read_text()), R.d1_table(), R.CH
    new = read("pool_rest.csv.gz")
    new["clean"] = new.clean.astype(int)
    P = new[new.layer == "direct"]
    T = pd.concat([read("rows_all.csv.gz"), rows_of(L.pairs(P, rule["seed"] + 4), P).assign(layer="direct")], ignore_index=True)
    ref = {k: pd.to_numeric(T[k], errors="coerce") for k in ("rxn_XH", "rxn_HY", "rxn_HH")}
    miss = {int(x) for v in ref.values() for x in v.dropna()} - set(D.index)
    if miss:
        L.stop(f"references without a label {sorted(miss)[:5]}")
    e = {k: D.reindex(v).to_numpy() for k, v in ref.items()}
    j = [D.columns.get_loc(c) for c in CH]
    two, one = (e["rxn_XH"] + e["rxn_HY"])[:, j], e["rxn_HH"][:, j]
    n, f = np.arange(0, len(T), 2), np.arange(1, len(T), 2)
    if (T.side.to_numpy()[n] != "near").any() or (T.side.to_numpy()[f] != "far").any() or (T.cell_id.to_numpy()[n] != T.cell_id.to_numpy()[f]).any():
        L.stop("near and far rows of a cell are not next to each other")
    same = ((T.face.to_numpy()[n] == T.face.to_numpy()[f]) & (T.approach.to_numpy()[n] == T.approach.to_numpy()[f])) | ~T.core.str.endswith("B").to_numpy()[n]
    hh = np.where(np.isnan(one[n]) & np.isnan(one[f]) & same[:, None], 0.0, one[n] - one[f])
    C = T.iloc[n][["cell_id", "core", "R1", "R2", "layer", "form"]].reset_index(drop=True)
    C["job_near"], C["job_far"] = T.job_id.to_numpy()[n], T.job_id.to_numpy()[f]
    for i, c in enumerate(CH):
        C[f"near_{c}"], C[f"far_{c}"], C[f"gap_{c}"] = (two - one)[n, i], (two - one)[f, i], (two[n] - two[f] - hh)[:, i]
    write_gz(RES / "sums_all.csv.gz", C.round(4))
    d = C[C.layer == "direct"]
    print("cells:", len(C), "| with a sum of the difference:", int(C.gap_barrier.notna().sum()), "| direct", len(d), "| with a sum of the barrier too:", int(C.near_barrier.notna().sum()))
    print(d.groupby("core").size().to_string())


if __name__ == "__main__":
    dict(pool=cmd_pool, order=cmd_order, sums=cmd_sums)[sys.argv[1]]()
````

### `analysis/d1x/tfa/all_run.py`

````python
#!/usr/bin/env python3
"""all_run.py - D1XALL (docs/specs/D1XALL.md): the steps around the xTB structures of the rows of results/rows_all.csv.gz.

    python all_run.py check          # any env: code and rules committed at HEAD and unchanged (exit 3 otherwise)
    python all_run.py prep           # reactot: list = registered list, one folder, manifest and links per block
    python all_run.py claim          # reactot, in a worker: the next piece of work, "chunk <c> <block>", "tokens <block>", "final", "wait" or "end"
    python all_run.py ids <c>        # reactot: rows of chunk c that still need an autodE structure -> ids_<c>.csv
    python all_run.py scan <c>       # reactot: E/Z form of the new structures; the other form goes to todo_<c>.csv
    python all_run.py status <c>     # reactot: result of chunk c -> status_<c>.csv; the chunk is done or given back (exit 5 = leave this node)
    python all_run.py collect <b>    # reactot: usable share of block b (exit 3 below 80 % in the checked combinations)
    python all_run.py gate <b>       # reactot: gates of the token stage (the rule of ez_run.py)
    python all_run.py pack <b>       # reactot: small files of block b into one checked archive, then the unpacked ones are deleted
    python all_run.py tokened <b> <rc>   # reactot: block b done, or given back
    python all_run.py final          # reactot: all blocks -> results/forms_all.csv.gz, tokens_all.csv.gz
    python all_run.py open           # reactot, in a worker: number of pieces that a worker holds or could take now
    python all_run.py progress       # reactot: table for the user -> $TFA/progress.txt

Workers share the list through folders in $TFA/queue: claims/<piece>.g<n> is made with mkdir, so one worker wins; the owner is a job
id. A piece is free again when its last claim was given back or its owner is no longer in squeue. $TFA/ctl: W_RUN = number of
workers, NC = cores per worker, HOLD = take nothing new, STOP = the same, written by the programs with the reason.
result = kept (autodE gave the wanted form), rebuilt (ez_build.py), wrong (other approach side), failed (no structure): only kept and
rebuilt rows get a prediction. No DFT label is read. Exit 3 = STOP.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfa
sys.path.insert(0, str(HERE.parent / "ez"))
import ez_run as R  # noqa: E402                            helpers of D1XEZ: stop, link, tag_of, write_csv, interior_manifest

RES, RULES = HERE / "results", HERE / "rules_all.json"
A = Path(os.environ.get("D1XALL_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa"))
Q, CTL = A / "queue", A / "ctl"
ME = os.environ.get("SLURM_JOB_ID", "0")
T0 = float(os.environ.get("DEP_JOB_T0", time.time()))
CUT_H = 43.9                                              # g2_deploy starts no reaction after 44 h: what is open then was cut, not broken
MIN_OK, MAX_WRONG = 0.80, 0.01                            # a block of the checked combinations, as in D1XTF
MAX_TRY, TOO_MANY, MAX_BAD, MAX_CLAIMS = 3, 0.20, 4, 12      # TOO_MANY = share of a chunk without a result that is no accident
DISK_GIB, DISK_H = 275, 12                                # of the 300 GB that home and tmp_cpu2 share; measured every 12 h
sha = R.J.C.sha256


# ------------------------------------------------------------------ list and folders
@lru_cache(None)
def rows():
    W = pd.read_csv(RES / "rows_all.csv.gz", dtype=str, keep_default_na=False)
    for c in ("block", "chunk", "layer"):
        W[c] = W[c].astype(int)
    return W.assign(rxn_id=[str(R.J.C.META0 + int(j[2:])) for j in W.job_id])


def blk(b):
    return A / f"b{b:02d}"


def chunk(c):
    W = rows()
    W = W[W.chunk == c].reset_index(drop=True)
    return W, blk(int(W.block[0]))


def places(B):
    r = B / "run"
    return r / "jobs", r / "g2lf_final", r / "wrong_form"


def stop(msg):
    """the reason goes where every worker looks before it takes new work"""
    CTL.mkdir(parents=True, exist_ok=True)
    with open(CTL / "STOP", "a") as f:
        f.write(f"{time.strftime('%F %T')} job {ME} {socket.gethostname()}: {msg}\n")
    R.stop(msg)


def cmd_check():
    if not R.committed(HERE / "SHA256SUMS"):
        R.stop("SHA256SUMS is not committed at HEAD")
    for s in (HERE / "SHA256SUMS").read_text().splitlines():
        want, rel = s.split("  ")
        if not R.committed(R.REPO / rel) or sha(R.REPO / rel) != want:
            R.stop(f"{rel} is not committed or differs from SHA256SUMS")
    print("code and rules ok, HEAD", R.git("rev-parse", "HEAD").stdout.strip())


def cmd_prep():
    W, rule = rows(), json.loads(RULES.read_text())
    got = hashlib.sha256(gzip.open(RES / "rows_all.csv.gz").read()).hexdigest()
    if got != rule["rows_sha256"] or [len(W), W.cell_id.nunique(), W.block.nunique(), W.chunk.nunique()] != [rule[k] for k in ("n_rows", "n_cells", "n_blocks", "n_chunks")]:
        R.stop(f"rows_all.csv.gz ({len(W)} rows, {got}) is not the registered list")
    M = R.interior_manifest().loc[W.job_id].copy()
    if set(M.charge) != {"0"} or list(M.meta_rxn_id) != list(W.rxn_id):
        R.stop("manifest rows")
    M["kind"] = "D1"                                       # g2_deploy accepts kind D1 only (D1XG2 X-2)
    for d in (Q / "claims", Q / "done", CTL / "bad_nodes"):
        d.mkdir(parents=True, exist_ok=True)
    b = W.block.to_numpy()
    for k in range(rule["n_blocks"]):
        run = blk(k) / "run"
        R.write_csv(run / "inputs" / "d1x_g2_manifest.csv", M[b == k])
        R.link(run / "g2ref" / "ts_templates", R.G2R / "ts_templates")
        R.link(run / "g2ref" / "X182_d1_g2.parquet", R.G2R / "lf" / "X182_lf.parquet")
        (run / "prof_empty").mkdir(parents=True, exist_ok=True)
        (blk(k) / "results").mkdir(exist_ok=True)
    if not (R.SE / "donors.csv").is_file():
        R.stop("donors.csv of D1XEZ is missing")
    skip = 0
    if R.committed(HERE.parent / "tf" / "SHA256SUMS"):     # D1XTF is registered: its rows are left to it
        for p in [f"chunk-{c}" for c in sorted(set(W.chunk[W.layer == 0]))] + [f"tokens-{k}" for k in sorted(set(W.block[W.layer == 0]))]:
            (Q / "done" / p).write_text("D1XTF\n")
            skip += 1
    print("prep ok", len(M), "rows in", rule["n_blocks"], "blocks | pieces left to D1XTF:", skip)


# ------------------------------------------------------------------ sharing the work
def alive():
    """job ids of the user in squeue; None = squeue did not answer properly, then no claim is taken over"""
    r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%A"], capture_output=True, text=True)
    s = set(r.stdout.split())
    return s if r.returncode == 0 and ME in s else None


def claims():
    """piece -> its claims g0, g1, ... in order"""
    out = {}
    for d in os.listdir(Q / "claims"):
        p, n = d.rsplit(".g", 1)
        out.setdefault(p, []).append(int(n))
    return {p: [Q / "claims" / f"{p}.g{n}" for n in sorted(v)] for p, v in out.items()}


def text(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ""


def free(last, live):
    if (last / "back").is_file():
        return True
    own = text(last / "owner").split(" ")[0]
    if not own:                                            # made this moment, or its job died between two writes
        return time.time() - last.stat().st_mtime > 900
    return live is not None and own not in live


def take(piece, C, live):
    old = C.get(piece, [])
    if old and not free(old[-1], live):
        return False
    if len(old) >= MAX_CLAIMS or sum(not (d / "back").is_file() for d in old) > MAX_TRY:
        stop(f"{piece} was taken {len(old)} times and never finished: see {A}/logs")
    d = Q / "claims" / f"{piece}.g{len(old)}"
    try:
        d.mkdir()
    except FileExistsError:                                # another worker was faster
        return False
    (d / "owner").write_text(f"{ME} {socket.gethostname()} {time.strftime('%F %T')}\n")
    return True


def give_back(piece, why):
    """why = cut (no time left) or errors; returns how often it came back with errors"""
    C = claims()[piece]
    (C[-1] / "back").write_text(why + "\n")
    return sum(text(d / "back") == "errors" for d in C)


def finished(piece, note="ok"):
    (Q / "done" / piece).write_text(f"{note} {ME} {time.strftime('%F %T')}\n")


def pieces():
    """all pieces in order: (name, what the worker is told, pieces that must be done first)"""
    W = rows().drop_duplicates("chunk")
    of = W.groupby("block").chunk.apply(lambda s: [f"chunk-{c}" for c in s]).to_dict()
    tok = [(f"tokens-{b}", f"tokens {b}", v) for b, v in of.items()]
    return tok + [(f"chunk-{c}", f"chunk {c} {b}", []) for c, b in zip(W.chunk, W.block)] + [("final", "final", [t[0] for t in tok])]


def disk():
    """GiB used by the user on the shared quota, measured at most every DISK_H hours by one worker"""
    f = CTL / "disk.txt"
    if not f.is_file() or time.time() - f.stat().st_mtime > DISK_H * 3600:
        f.touch()
        r = subprocess.run(["find", *os.environ.get("D1XALL_QUOTA", "/gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee").split(), "-xdev", "-printf", "%b\n"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        gib = sum(map(int, r.stdout.split())) / 2 ** 21
        f.write_text(f"{gib:.0f} GiB\n")
        if gib > DISK_GIB:
            stop(f"disk: {gib:.0f} GiB used, limit {DISK_GIB}")


def cmd_claim():
    for n in ("STOP", "HOLD"):
        if (CTL / n).exists():
            print("end", n, text(CTL / n)[-300:])
            return
    disk()
    done, C, live, left = set(os.listdir(Q / "done")), claims(), alive(), 0
    for name, say, need in pieces():
        if name in done:
            continue
        left += 1
        if set(need) <= done and take(name, C, live):
            print(say)
            return
    print("wait" if left else "end nothing left")


def cmd_open():
    """pieces that a worker holds or could take now"""
    done, C, live = set(os.listdir(Q / "done")), claims(), alive()
    print(sum(set(need) <= done or (p in C and not free(C[p][-1], live)) for p, _, need in pieces() if p not in done))


# ------------------------------------------------------------------ one chunk
def state(r, folder):
    """same / other / side / not read, against the form and the approach side of the list"""
    form, side = R.tag_of(folder, *r.core.split("/"))
    if not r.form:
        return "same"
    if form != r.form:
        return "other" if form else "not read"
    return "same" if side == r.approach else "side"


def cmd_ids(c):
    W, B = chunk(c)
    new = ~W.job_id.map(lambda j: (places(B)[2] / "jobs" / j).is_dir())      # set aside by an earlier scan: not searched again
    R.write_csv(B / f"ids_{c}.csv", W.loc[new, ["job_id"]])
    print("chunk", c, "rows", len(W), "for autodE", int(new.sum()))


def cmd_scan(c):
    W, B = chunk(c)
    jobs, fin, wrong = places(B)
    moved = W.job_id.map(lambda j: (wrong / "jobs" / j).is_dir())
    T = W[~moved & W.rxn_id.map(lambda i: (fin / i / ".done").is_file())]
    with ThreadPoolExecutor(16) as ex:
        s = pd.Series(list(ex.map(lambda r: state(r, jobs / r.job_id), T.itertuples())), index=T.index, dtype=object)
    out = T[s.isin(["other", "not read"])]
    for r in out.itertuples():                             # out of the folders that the later stages read
        for a, b in ((fin / r.rxn_id, wrong / "g2lf_final" / r.rxn_id), (jobs / r.job_id, wrong / "jobs" / r.job_id)):
            b.parent.mkdir(parents=True, exist_ok=True)
            if a.exists():
                shutil.move(str(a), str(b))
    D = pd.concat([W[moved], out])
    D = D.assign(dipole=D.core.str.split("/").str[0], skeleton=D.core.str.split("/").str[1], want=D.form, src=[str(wrong / "jobs" / j) for j in D.job_id], set="tfa")
    R.write_csv(B / f"todo_{c}.csv", D[["job_id", "dipole", "skeleton", "want", "src", "set"]])
    print("chunk", c, "structures", len(T), s.value_counts().to_dict(), "| to rebuild", len(D))


def cmd_status(c):
    W, B = chunk(c)
    jobs, fin, _ = places(B)
    f = B / f"todo_{c}.csv"
    todo = set(pd.read_csv(f, dtype=str).job_id) if f.is_file() else set()

    def one(r):
        d = fin / r.rxn_id
        if (d / ".done").is_file():
            return ("rebuilt" if r.job_id in todo else "kept") if state(r, jobs / r.job_id) == "same" else "wrong"
        return "failed" if any(d.glob(".fail_*")) else "no_result"
    W["result"] = [one(r) for r in W.itertuples()]
    n_open, name = int((W.result == "no_result").sum()), f"chunk-{c}"
    print("chunk", c, W.result.value_counts().to_dict())
    if n_open and time.time() - T0 > CUT_H * 3600:
        give_back(name, "cut")
        return
    if n_open:
        n = give_back(name, "errors")
        if n >= MAX_TRY and n_open > TOO_MANY * len(W):
            stop(f"{name}: {n_open} of {len(W)} rows end without a result after {n} tries, see {B}/run/logs/rxn")
        if n_open > TOO_MANY * len(W):
            (CTL / "bad_nodes" / socket.gethostname().split(".")[0]).write_text(f"{name}: {n_open} of {len(W)} rows with errors\n")
            if len(os.listdir(CTL / "bad_nodes")) >= MAX_BAD:
                stop(f"{MAX_BAD} nodes gave errors in more than {TOO_MANY:.0%} of a chunk, last {name}: see {B}/run/logs/rxn")
            raise SystemExit(5)
        if n < MAX_TRY:
            return
        W.loc[W.result == "no_result", "result"] = "failed"   # the later stages read folders with .done only
    R.write_csv(B / f"status_{c}.csv", W)
    finished(name)


# ------------------------------------------------------------------ one block
def status(b):
    W = rows()
    f = [blk(b) / f"status_{c}.csv" for c in sorted(set(W.chunk[W.block == b]))]
    return pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in f if p.is_file()] or [W.iloc[:0].assign(result="")])


def cmd_collect(b):
    T = status(b)
    if len(T) != (rows().block == b).sum():
        stop(f"block {b}: {len(T)} rows have a result")
    n = T.groupby(["core", "result"]).size().unstack(fill_value=0)
    print(n.to_string())
    ok, wrong = T.result.isin(["kept", "rebuilt"]).mean(), (T.result == "wrong").mean()
    if T.layer.astype(int).max() < 2 and (ok < MIN_OK or wrong > MAX_WRONG):
        stop(f"block {b}: usable share {ok:.3f}, other approach side {wrong:.3f}")


def cmd_gate(b):
    R.RES = blk(b) / "results"                             # the same rule as D1XEZ, on the reports of this block
    R.cmd_gate()


def small(folder):
    return [p for p in sorted(folder.iterdir()) if p.is_file() and (p.suffix in (".xyz", ".json") or p.name.startswith((".done", ".fail_")))]


def cmd_pack(b):
    """archive = coordinates and json files of every reaction; tokens, X182 table and reports stay as they are"""
    B, run = blk(b), blk(b) / "run"
    dst, mark = B / "structures.tar.gz", B / "PACKED"
    if not R.J.C.read_json(B / "results" / "E_gate.json")["ok"]:
        stop(f"block {b}: the token gate has not passed")
    if not mark.is_file():
        files = [p for top in ("jobs", "g2lf_final") for d in sorted((run / top).iterdir()) if d.is_dir() for p in small(d)]
        tmp = B / f"structures.{ME}.tmp"
        with tarfile.open(tmp, "w:gz", compresslevel=6) as t:
            for p in files:
                t.add(p, arcname=str(p.relative_to(run)), recursive=False)
        with tarfile.open(tmp) as t:                       # read back before anything is deleted
            back = {m.name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t}
        if back != {str(p.relative_to(run)): sha(p) for p in files} or len(list((run / "fu2" / "tokens").glob("*.npz"))) != R.J.C.read_json(B / "results" / "E_gate.json")["n_tokens"]:
            stop(f"block {b}: archive or number of tokens differs")
        os.replace(tmp, dst)
        mark.write_text(f"{len(files)} files {sha(dst)}\n")
    for d in ("jobs", "g2lf_final", "wrong_form", "logs", "ts_templates", "F", "fu2/atoms"):
        p = run / d                                        # made by this run; g2ref holds links to the folders of D1 and is not touched
        if p.is_symlink() or p.resolve() != run.resolve() / d:
            stop(f"{p} is a link")
        shutil.rmtree(p, ignore_errors=True)
    print("block", b, "packed", mark.read_text().strip())


def cmd_tokened(b, rc):
    name = f"tokens-{b}"
    if rc == 0 and (blk(b) / "PACKED").is_file():
        finished(name)
    elif time.time() - T0 > CUT_H * 3600:
        give_back(name, "cut")
    elif give_back(name, "errors") >= 2:                   # the structures stay unpacked; the other blocks go on
        finished(name, "FAILED")
        if sum(text(p).startswith("FAILED") for p in (Q / "done").glob("tokens-*")) >= 2:
            stop("the token stage failed in two blocks")
    print(name, "rc", rc)


def cmd_final():
    W, F, K = rows(), [], []
    for b in sorted(set(W.block)):
        if text(Q / "done" / f"tokens-{b}").startswith("D1XTF"):
            continue
        F.append(status(b))
        m = blk(b) / "results" / "fu2_lf" / "T_manifest.csv"
        if m.is_file():
            K.append(pd.read_csv(m, dtype=str).assign(block=b)[["rxn_id", "block", "sha256"]])
    for n, D in (("forms_all.csv.gz", pd.concat(F)[["job_id", "rxn_id", "cell_id", "core", "layer", "block", "side", "form", "approach", "result"]]), ("tokens_all.csv.gz", pd.concat(K))):
        with open(RES / n, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
            z.write(D.to_csv(index=False, lineterminator="\n").encode())
    finished("final")
    cmd_progress()


def cmd_progress():
    W, done = rows(), Q / "done"
    S = [pd.read_csv(p, dtype=str, keep_default_na=False) for b in sorted(set(W.block)) for p in blk(b).glob("status_*.csv")]
    T = pd.concat(S) if S else W.iloc[:0].assign(result="")
    ok = T[T.result.isin(["kept", "rebuilt"])].groupby("cell_id").size()
    T["both"] = T.cell_id.map(ok).fillna(0) == 2
    name = {0: "sample and candidates", 1: "rest of the ten combinations", 2: "other combinations", 3: "ring on a direct side"}
    out = [f"{time.strftime('%F %T')}  W_RUN {text(CTL / 'W_RUN') or 8}  HOLD {(CTL / 'HOLD').exists()}  STOP {text(CTL / 'STOP') or 'no'}  disk {text(CTL / 'disk.txt')}"]
    for k, g in W.groupby("layer"):
        t = T[T.layer.astype(int) == k]
        out.append(f"layer {k} {name[k]:30s} cells {g.cell_id.nunique():6d} | calculated {t.cell_id.nunique():6d} | both directions usable {t[t.both].cell_id.nunique():6d} | failed or wrong rows {int((~t.result.isin(['kept', 'rebuilt'])).sum()):5d}")
    when = sorted(p.stat().st_mtime for p in done.glob("chunk-*") if not text(p).startswith("D1XTF"))
    left = W.chunk.nunique() - len(list(done.glob("chunk-*")))
    out.append(f"chunks open {left} of {W.chunk.nunique()} | token blocks done {len(list(done.glob('tokens-*')))} of {W.block.nunique()}")
    late = [t for t in when if t > time.time() - 3 * 86400]
    if len(late) > 3 and left:
        rate = (len(late) - 1) / max((time.time() - late[0]) / 86400, 1e-6)
        out.append(f"at the speed of the last three days ({rate:.1f} chunks a day) {left / rate:.0f} more days")
    (A / "progress.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    CMD = {k[4:]: v for k, v in list(globals().items()) if re.match(r"cmd_[a-z]+$", k)}
    a = sys.argv[1:]
    if not a or a[0] not in CMD:
        raise SystemExit(__doc__)
    CMD[a[0]](*map(int, a[1:]))
````

### `analysis/d1x/tfa/jobs/env_all.sh`

````bash
# analysis/d1x/tfa/jobs/env_all.sh - sourced by the D1XALL jobs: every environment in its own subshell, as in ez/jobs/build.slurm
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
export D1XALL_SCRATCH=${D1XALL_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa} PYTHONDONTWRITEBYTECODE=1
SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez; A=$D1XALL_SCRATCH; P=$WT/analysis/d1x/tfa; T0=$(date +%s); NC=${SLURM_CPUS_PER_TASK:-4}
export DEP_JOB_T0=$T0                                    # g2_deploy.py, ez_build.py: no new reaction after 44 h
echo "host $(hostname) job ${SLURM_JOB_ID:-?} cpus $NC start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
try() { echo "== $* $(date '+%F %T')"; "$@"; local rc=$?; echo "== rc $rc"; return $rc; }
use_block() { B=$(printf '%s/b%02d' "$A" "$1"); XP=$B/run; R=$B/results; M="--manifest $XP/inputs/d1x_g2_manifest.csv --out $XP"; }
rx() (      # reactot
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
    cd "$WT" && python "$P/$1" "${@:2}"
)
d1() (      # D1 run environment
    source /gpfs/tmp_cpu2/yeseo1ee/d1/d1_run/nurion/env.sh
    export DEP_SCRATCH=$XP DEP_RESULTS=$R DEP_G2=$XP/g2ref PYTHONUNBUFFERED=1
    cd "$WT" && "${D1_PY:?}" "$@"
)
ft() (      # features and tokens
    cd "$WT/analysis/d1_pair" || exit 2
    export SLURM_SUBMIT_DIR=$PWD SLURM_JOB_NAME=$1 PYENV=venv5 D1PAIR_PHASE=F DEP_SCRATCH=$XP DEP_RESULTS=$R \
           DEP_G2=$XP/g2ref DEP_X182_LF=$XP/X182_d1x_tfa.parquet DEP_FU2_LF=$XP/fu2
    shift; bash "$WT/analysis/d1x/g2/jobs/gx.slurm" "$@"
)
````

### `analysis/d1x/tfa/jobs/prep.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1all_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa/jobs/prep.slurm - docs/specs/D1XALL.md 4: the list, its checks, the sums of the direct cells, the blocks, the disk
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfa/jobs/env_all.sh"
step rx all_run.py check
step rx tf_list.py pool
step rx tf_list.py check
step rx tf_list.py pick
step rx all_list.py pool
step rx all_list.py order
step rx all_list.py sums
step rx all_run.py prep
n=$(ls "$SE/run/jobs" | wc -l); mb=$(du -sm "$SE/run" | cut -f1)          # what the same stages of D1XEZ left per reaction
kb=$(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1} END {printf "%d", s / 2}')
[ "$n" -gt 0 ] || { echo "STOP: no reaction in $SE/run/jobs"; exit 3; }
used=$((kb / 1048576)); open=$((3 * 4000 * mb / n / 1024 + 1))
echo "disk: used $used GiB, three open blocks about $open GiB ($n reactions of D1XEZ hold $mb MB)"
[ $((used + open)) -le 270 ] || { echo "STOP: $used + $open GiB > 270 GiB"; exit 3; }
echo "PREP OK $(date)"
````

### `analysis/d1x/tfa/jobs/work.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1all
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa/logs/%x_%j.out
# analysis/d1x/tfa/jobs/work.slurm - docs/specs/D1XALL.md 5: one worker. It takes chunks of 200 rows (autodE, E/Z form, rebuild of the
# rows in the other form) and the token stage of every block whose chunks are done, until 42 h have passed, and keeps the number of
# workers at $A/ctl/W_RUN (default 8), so one submission starts all of them and they follow each other without a session.
# $A/ctl: W_RUN, NC (cores per worker, a multiple of 4), HOLD (take nothing new), STOP (written by the programs).
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfa/jobs/env_all.sh"
CAP=${CAP:-19}; EXCL=n116; ID=${SLURM_JOB_ID:?}; LAST=${LAST:-42}
num() { local v; v=$(tr -dc 0-9 < "$A/ctl/$1" 2>/dev/null); echo "${v:-$2}"; }
top_up() {   # $1 = 1 when this worker is about to end
    local want open n all nc x out k
    [ -e "$A/ctl/STOP" ] || [ -e "$A/ctl/HOLD" ] && return
    want=$(num W_RUN 8); nc=$(num NC 24); open=$(rx all_run.py open | tail -1)
    [[ "$open" =~ ^[0-9]+$ ]] || return
    [ "$want" -le "$open" ] || want=$open
    x=$( (echo $EXCL; ls "$A/ctl/bad_nodes") | paste -sd,)
    for k in 1 2 3 4 5 6 7 8 9 10; do
        n=$(squeue -h -u "$USER" -n d1all -o %A) && all=$(squeue -h -u "$USER" -r -o %A) || { echo "squeue failed"; return; }
        n=$(($(wc -w <<< "$n") - $1)); all=$(wc -w <<< "$all")
        [ "$n" -lt "$want" ] && [ "$all" -lt "$CAP" ] || return
        out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="${SBATCH_PATH:-/usr/bin:/bin}" LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 \
              --cpus-per-task="$nc" --mem="$((nc * 4))G" --exclude="$x" "$P/jobs/work.slurm" 2>&1) || { echo "not submitted: $out"; sleep "${NAP:-60}"; continue; }
        echo "worker $out submitted ($((n + 1)) of $want), without $x"
    done
}
one_chunk() {   # $1 chunk, $2 block
    use_block "$2"
    step rx all_run.py ids "$1"
    try d1 "$WT/analysis/deploy/g2_deploy.py" pool "$B/ids_$1.csv" $((NC / 4)) 4 $M
    step rx all_run.py scan "$1"
    try d1 "$WT/analysis/d1x/ez/ez_build.py" pool $((NC / 4)) 4 --todo "$B/todo_$1.csv" --donors "$SE/donors.csv" $M
    try rx all_run.py status "$1"
}
tokens() {      # $1 block; every stage keeps what it has finished
    use_block "$1"
    [ -e "$B/PACKED" ] && { try rx all_run.py pack "$1"; return; }
    try rx all_run.py collect "$1" && try d1 "$WT/analysis/d1x/g2/m_x.py" run \
        && try ft d1all_F ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge || return
    try ft d1all_T ../deploy/tokens_lf.py atoms 0 1 ::: ../deploy/tokens_lf.py gate ::: ../deploy/tokens_lf.py tokens    # judged by gate
    try rx all_run.py gate "$1" && try rx all_run.py pack "$1"
}
step rx all_run.py check
top_up 0
while [ $(($(date +%s) - T0)) -lt $((LAST * 3600)) ]; do
    rank=$(squeue -h -u "$USER" -n d1all -t R -o %A | sort -n | grep -n "^$ID\$" | cut -d: -f1)
    [ "${rank:-1}" -le "$(num W_RUN 8)" ] || { echo "WORK END more workers than W_RUN $(date)"; exit 0; }
    said=$(rx all_run.py claim) || { echo "$said"; echo "claim failed"; exit 3; }
    said=$(tail -1 <<< "$said"); echo "== next: $said $(date '+%F %T')"
    read -r what n b <<< "$said"
    case $what in
        chunk)  one_chunk "$n" "$b"; rc=$?
                [ $rc -eq 5 ] && { echo "WORK END this node gives errors $(date)"; top_up 1; exit 0; }
                [ $rc -eq 0 ] || { echo "STOP: rc $rc: chunk $n"; exit 3; } ;;
        tokens) tokens "$n"; rx all_run.py tokened "$n" $? ;;
        final)  rx all_run.py final ;;
        wait)   echo "WORK END the rest is in the hands of other workers $(date)"; exit 0 ;;
        *)      echo "WORK END $said $(date)"; exit 0 ;;
    esac
    rx all_run.py progress > /dev/null
    top_up 0
done
top_up 1
echo "WORK END, time is up $(date)"
````

