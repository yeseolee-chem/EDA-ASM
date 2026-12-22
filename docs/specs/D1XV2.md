# D1XV2 — v1 반응 105개의 반대 방향 전이상태를 같은 방법으로 계산하기 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XT의 마지막 commit `cd376fc` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XV2.md`로 commit한다.
**새 코드와 결과:** `analysis/d1x/v2/`, `analysis/d1x/v2/results/`
**scratch:** `$X2=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2` (새로 만든다)
**읽기만 하는 것 (수정·삭제 금지):** D1X v1의 scratch `/gpfs/tmp_cpu2/yeseo1ee/d1x`와 `analysis/d1x/results/`(`DECISIONS.md`에 한 행을 더하는 것만 예외), `analysis/d1x/`의 기존 코드, D1 실행 트리와 환경 `/gpfs/tmp_cpu2/yeseo1ee/d1`, D1LADDER `/gpfs/tmp_cpu2/yeseo1ee/d1_ladder`, D1XK·D1XT의 망.
**순서:** 단계 0 점검 → 1 결정·스크립트 commit → 2 실행 트리·목록·등록 commit(**제출 전**) → 3 제출 → 4 무인 계산(세션 종료) → 5 판정·보고 commit → **멈춤**

- 9절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 한다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고, python은 돌리지 않는다. 상주 프로세스(nohup, 루프, 폴링)는 두지 않는다. MaxJobs 10, MaxSubmit 20이다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.
- 계산이 도는 며칠 동안 세션을 열어 두지 않는다. 채우기, 이어 가기, 수집, 판정은 계산 노드의 잡이 스스로 한다.

---

## 1. 무엇을, 왜

- **비가산성(NA).** 양쪽에 치환기를 단 반응의 장벽이 "한쪽씩 바꾼 효과의 합"에서 벗어난 만큼이다(이중 치환 순환; Kramer 2015).

  NA = E(X,Y) − E(X,H) − E(H,Y) + E(H,H)

  E는 장벽(kcal/mol)이고 X는 쌍극자 쪽 치환기, Y는 쌍극자친화체 쪽 치환기, H는 수소다. E(X,Y)는 이 지시서가 계산하고 나머지 셋은 D1 라벨이다. NA < 0이면 장벽이 합보다 낮다.
- **v1에서 찾은 규칙.** 두 치환기가 모두 아릴인 v1 반응 94개에서, 두 아릴이 가까운 쪽은 평균 NA가 −6.16(55개), 먼 쪽은 −1.18(39개)이었다. 같은 core(쌍극자 × 골격) 안의 차이는 −5.14 [−6.47, −3.41] kcal/mol이다(core 10개, 95 % 구간).
- **왜 새 계산이 필요한가.** 이 규칙은 v1을 보고 찾았다. 규칙을 찾은 자료로 그 규칙을 시험하면 결과가 부풀려진다(Kriegeskorte 2009). 그래서 규칙과 판정 기준을 먼저 고정하고 새 전이상태로 시험한다.
- **왜 반대 방향인가.** v1은 한 칸(쌍극자, 골격, X, Y가 같은 반응)에서 한쪽 위치 이성질체만 계산했다. 같은 칸의 반대 방향을 더하면 가까운 쪽과 먼 쪽이 같은 분자끼리 짝이 되고, 위치 선택성을 칸마다 비교할 수 있다.
- **목록 105개.** 두 치환기가 모두 아릴(o, m, p)이고, 반대 방향의 D1 기준값 셋이 모두 있는 v1 성공 행 전부다. 칸 105개에서 한 행씩이며 v1에서 제출한 350개와 겹치지 않는다. 후보가 여럿이면 seed 20261222로 하나를 뽑았다(노보넨은 v1과 같은 면을 먼저 골랐고, 같은 면 후보가 없는 12행만 다른 면이다). 새 라벨은 이 목록을 정하는 데 쓰이지 않았다.

| 쌍극자 | 행 | 가까운 쪽 / 먼 쪽 | 골격 A | B | C | D | v1의 성공률 |
|---|---|---|---|---|---|---|---|
| 나이트론 | 40 | 20 / 20 | 10 | 14 | 9 | 7 | 0.91 |
| 나이트릴 옥사이드 | 18 | 7 / 11 | 2 | 8 | 5 | 3 | 1.00 |
| 아자이드 | 18 | 9 / 9 | 5 | 13 | 0 | 0 | 1.00 |
| 카보닐 일라이드 | 16 | 6 / 10 | 0 | 16 | 0 | 0 | 0.48 |
| 아조메틴 일라이드 | 13 | 2 / 11 | 0 | 12 | 1 | 0 | 0.71 |
| **합** | **105** | **44 / 61** | 17 | 63 | 15 | 10 | |

골격 A는 알켄, B는 노보넨, C는 알카인, D는 사이클로옥타인이다. 성공률은 두 치환기가 모두 아릴인 v1 제출 행에서 잰 값이다.

- **예상 (v1 값으로 추정).** 성공 약 89개(가까운 쪽 38, 먼 쪽 51), 약 6,200 core-h, worker 10개(80코어)로 3.2일 이상이고 마지막 몇 행 때문에 4–6일로 본다. 디스크는 약 7 GB다. 새 행만으로 3 kcal/mol 차이는 확률 0.95, 2 kcal/mol 차이는 0.73으로 잡는다(95행 모의 계산).
- **하지 않는 것.** 실패한 행의 보충, 모델 학습, 모델 예측. 이미 학습한 망의 가중치 sha256은 이 지시서가 등록해 두므로(5절), 새 행의 모델 예측은 다음 지시서에서 해도 새 라벨의 영향을 받지 않는다.

## 2. 이름과 경로

| 이름 | 값 |
|---|---|
| `$X2` | `/gpfs/tmp_cpu2/yeseo1ee/d1x_v2` = `D1X_BASE` |
| `$R2` | `$WT/analysis/d1x/v2/results` = `D1X_RESULTS` |
| 실행 트리, 큐 | `$X2/run`, `$X2/scratch/queue` |
| 목록 | `analysis/d1x/v2/rows_v2.csv` (12절). `side` = near(가까운 쪽) / far(먼 쪽), `rxn_*` = D1 기준값의 rxn_id, `v1_*` = 같은 칸의 v1 행과 그 기준값(기준값이 없는 11행은 빈칸) |
| 가까운 쪽 / 먼 쪽 | 생성물에서 두 아릴 고리를 잇는 최단 결합 수. 골격 A, B, C는 3이면 가까운 쪽, 4면 먼 쪽. 골격 D는 4면 가까운 쪽, 5면 먼 쪽 |
| core | 쌍극자 × 골격. 이 목록에는 13개, 두 쪽이 다 있는 core는 11개 |
| worker | D1의 `nurion/worker.pbs` 잡(이름 `d1v2w`) 하나 = 반응 하나씩 8코어로 계산 |
| cycle | `v2/jobs/cycle.slurm`. 한 시간마다 스스로 다시 예약되며 worker를 채운다 |

모든 명령은 아래를 먼저 실행한 셸에서 낸다. **두 변수가 빠지면 v1 폴더를 가리키므로 `v2_run.py`가 멈춘다.**

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x X2=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2
export D1X_BASE=$X2 D1X_RESULTS=$WT/analysis/d1x/v2/results
cd $WT
```

## 3. 방법

- **v1과 같은 것 (전부 v1 코드 그대로).** TS 탐색은 autodE 1.4.5(Young 2021)로 반응당 한 번, 이론 수준·키워드·입체 확인·기준 구조·단일점·게이트·재실행 1회 규칙은 D1X v1과 같다(`docs/specs/D1X.md`). D1 실행 트리의 사본에 v1과 같은 경로 수정만 하고, 실행 파일의 sha256이 v1 등록값과 같은지 `prereg`가 검사한다. worker의 환경 값과 sbatch 옵션은 v1의 `fill_excl.slurm`과 같다. 기준 구조 통일(`refs_cr.py`)과 수집(`collect.py`)도 v1 코드를 고치지 않고 쓴다.
- **v1과 다른 것.** 반응 목록, 폴더, 잡 이름 셋뿐이다. 재현 점검(K-1, K-2)은 다시 하지 않는다. 같은 파일로 v1에서 이미 통과했고, 같은 파일임을 sha256으로 확인하기 때문이다.
- **채널은 셋만 쓴다.** strain, inter, solv와 그 합인 장벽이다. 8항·9항 EDA는 분석과 보고서에 쓰지 않는다.

## 4. 단계 0–1 — 점검, 결정·스크립트 commit

**단계 0 (점검)**

1. `git fetch origin d1x d1-dataset && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor cd376fc HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 37). **이 지시서의 결정 번호는 D-(N+1)이다.** 표에 "D1XV2"가 이미 있으면 STOP.
3. `$X2`나 `analysis/d1x/v2`가 이미 있으면 STOP.
4. `squeue -u $USER -r`로 잡을 본다. 이름이 `d1xw`나 `d1x_cyc`인 v1 잡이 있으면 STOP. 다른 잡이 몇 개 도는지 적는다(worker 수를 6절에서 정한다).
5. 고정할 망이 있는지 본다: `ls /gpfs/tmp_cpu2/yeseo1ee/d1x/kfold/models/K1_all/seed*/final_seed0.pt /gpfs/tmp_cpu2/yeseo1ee/d1x/transfer/models/TL/seed*/final_seed0.pt`(각각 5개). 없으면 STOP이 아니라 보고한다(라벨 계산에는 쓰지 않는다).

**단계 1 (commit)**

1. 이 파일을 `docs/specs/D1XV2.md`로 둔다. 12절의 파일 7개는 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 6줄 모두 OK가 아니면 STOP(나머지 하나는 `SHA256SUMS` 자신이다).

```bash
mkdir -p analysis/d1x/v2/jobs
awk -v q='````' '/^### `analysis\/d1x\/v2\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XV2.md
sha256sum -c analysis/d1x/v2/SHA256SUMS
```

2. 10절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XV2 1: D-<n>, 105 opposite-direction rows and scripts (before any submission)` → push.

## 5. 단계 2 — 실행 트리, 목록, 등록 (제출 전)

1. 잡 셋을 순서대로 건다. 앞 잡이 실패하면 뒤 잡은 돌지 않고 대기 상태(DependencyNeverSatisfied)로 남으니, 그때는 이 잡들만 `scancel`로 지운다.

```bash
mkdir -p $X2/logs
PYJ="--export=ALL,ENVN=reactot,SCRIPT=v2/v2_run.py"
j1=$(sbatch --parsable -p cpu1,cpu2 analysis/d1x/v2/jobs/setup.slurm)
j2=$(sbatch --parsable -p cpu1,cpu2 -J d1v2_plan -o $X2/logs/%x_%j.out --dependency=afterok:$j1 $PYJ,ARGS=plan analysis/d1x/jobs/py.slurm)
j3=$(sbatch --parsable -p cpu1,cpu2 -J d1v2_reg -o $X2/logs/%x_%j.out --dependency=afterok:$j2 $PYJ,ARGS=prereg analysis/d1x/jobs/py.slurm)
echo $j1 $j2 $j3
```

2. 로그를 확인한다. 하나라도 어긋나면 STOP.
   - setup: 마지막 줄 `SETUP OK`. 이 잡은 엔진·패키지 버전(v1의 시작 조건 1-4, 1-5), 데이터셋 sha256, 사용량(270 GiB 이하), 경로 수정 밖의 차이가 없는지를 검사한다.
   - plan: `checks` 8개가 모두 true, `first_submit` 105, `n_d`가 1절 표와 같음.
   - prereg: `PREREG_D1XV2`가 찍히고, v1 재계산 값이 D −5.14, [−6.47, −3.41], n 55 / 39, core 10. 실행 파일이나 D1 코드의 sha256이 v1 등록값과 다르면 스크립트가 exit 3으로 멈춘다.
3. 등록되는 것: 목록과 그 sha256, 8절의 판정 규칙과 v1 기준값, 코드와 실행 파일의 sha256, **고정한 망 15개의 sha256**(rel2 최종 망 5개, K1_all 5개, TL 5개).
4. commit `D1XV2 2: registration before any submission` → push. 넣을 것은 `analysis/d1x/v2/results/` 전부다(`interior_manifest.csv.gz`는 v1 파일을 가리키는 링크 그대로 넣는다).

**이 push가 끝나기 전에는 6절로 가지 않는다.** `install`과 cycle은 등록 파일이 HEAD에 있고 sha256이 모두 맞을 때만 돈다(아니면 exit 3).

## 6. 단계 3 — 제출

1. worker 수를 정한다. 기본은 10이다. 사용자의 다른 잡이 돌고 있거나 사용자가 자리를 남겨 달라고 했으면 그만큼 줄인다: `mkdir -p $X2/work/M && echo 8 > $X2/work/M/W_RUN`.
2. 목록을 큐에 넣고 첫 cycle을 낸다.

```bash
i=$(sbatch --parsable -p cpu1,cpu2 -J d1v2_ins -o $X2/logs/%x_%j.out --export=ALL,ENVN=d1,SCRIPT=v2/v2_run.py,ARGS=install analysis/d1x/jobs/py.slurm)
c=$(sbatch --parsable -p cpu1,cpu2 --dependency=afterok:$i analysis/d1x/v2/jobs/cycle.slurm); echo $i $c
```

3. cycle이 끝나면 한 번 확인한다: 로그에 `registration ok; tasks 105`, `next cycle <번호>`, `worker rc 0 <번호>`가 worker 수만큼 있고, worker가 시작한 뒤 `ls $X2/scratch/queue/claims`에 반응 폴더가 생긴다. worker가 곧바로 끝나면 `$X2/scratch/queue/pbslog/<번호>.OU`를 읽고 보고한다.
4. 사용자에게 "제출했고 4–6일 뒤 판정까지 저절로 끝난다"고 알리고 **세션을 끝낸다.** 기다리거나 되풀이해 조회하지 않는다.

## 7. 단계 4 — 무인 계산

cycle 한 번이 하는 일(순서대로):

| 일 | 규칙 |
|---|---|
| 다음 회차 예약 | `--begin=now+1hour`. 남은 행이 없거나 멈춤 파일이 있으면 예약하지 않는다. 실행 칸이 빌 때만 시작하므로 worker를 밀어내지 않는다 |
| 48시간 한도에 잘린 행 되돌리기 | 실패 표시를 쓴 worker가 TIMEOUT으로 끝났고 표시 시각이 종료 전 15분 안이면 계산 결과가 아니다(D-30). 표시를 `$X2/work/M/`로 옮기고, 다음 worker가 저장된 지점부터 이어 간다 |
| 중간 점검 | 끝난 행 50개에서 D1 코드가 한 점검 결과를 읽는다. 같은 사유 pipeline 실패 3건 이상, 라벨 게이트 탈락 2 % 초과, infra_fail 5 % 초과, 입체 행 불일치 15 % 초과면 `queue/STOP`을 쓴다(D-26). ok 비율은 멈춤 사유가 아니다 |
| 등록 확인 | `v2_run.py check`. 다르면 exit 3으로 끝나고 다시 예약되지 않는다 |
| worker 채우기 | worker를 `W_RUN`개로 유지하고, MaxSubmit 20 안에서 실행 중 worker마다 이어받을 잡을 하나 건다 |
| 끝 | 남은 행이 0이면 `post.slurm`(8절)을 한 번 제출한다. 첫 제출 뒤 12일이 지나면 더 예약하지 않고 `CYCLE_STOP`을 쓴다 |

사용자가 진행 상황을 물으면 한 번만 본다: `ls -t $X2/logs/d1v2_cyc_*.out | head -1 | xargs tail -40`. 마지막에 가까운 쪽과 먼 쪽의 끝난 행 수가 나온다(라벨 값은 나오지 않는다).

- 계산이 도는 동안 `$WT`에서 브랜치를 바꾸거나 등록된 파일을 고치지 않는다. 그러면 등록 확인이 실패해 cycle이 멈춘다. 새 commit을 더하는 것은 괜찮다.
- 칸을 비워 달라고 하면 `W_RUN` 값을 줄인다. 다음 채우기부터 적용되고 도는 worker는 그대로 둔다.
- 멈춰 달라고 하면 `touch $X2/work/M/CYCLE_STOP` 뒤 이름이 `d1v2w`, `d1v2_cyc`인 잡만 취소한다. 다시 시작할 때는 그 파일을 지우고 cycle을 한 번 낸다. 끝난 행은 다시 계산하지 않는다.

## 8. 단계 5 — 판정과 보고

`post.slurm`이 차례로 한다: 등록 확인 → `collect.py agg`(D1 분류·게이트) → `refs_cr.py run`(기준 구조 통일, R-G1·R-G2) → `collect.py final`(라벨, 3채널, C-1·C-2·C-4) → `v2_judge.py run`. 하나라도 0이 아닌 값으로 끝나면 거기서 멈춘다. `collect.py`가 만드는 `split_d1x.csv`와 `split` 열은 여기서 쓰지 않는다.

**판정 규칙 (등록됨. 결과를 본 뒤 바꾸지 않는다)**

core k 안에서 가까운 쪽 n₁ₖ행의 평균 NA에서 먼 쪽 n₂ₖ행의 평균 NA를 뺀 값을 dₖ라 하면

D = Σₖ wₖ dₖ / Σₖ wₖ,  wₖ = n₁ₖ n₂ₖ / (n₁ₖ + n₂ₖ)

이다. NA는 장벽의 NA이고 **새 행만** 쓴다. 같은 core의 행은 서로 독립이 아니므로 core를 통째로 복원 추출하는 bootstrap(10,000회, seed 20261222; Field & Welsh 2007)으로 95 % 구간 [L, U]를 구한다.

| 판정 | 조건 | 뜻 |
|---|---|---|
| 확인 | U < 0 | 두 아릴이 가까운 쪽에서 장벽이 더하기 예측보다 더 낮아진다는 규칙이 새 자료에서도 맞다 |
| 반대 | L > 0 | 규칙이 새 자료에서 뒤집힌다 |
| 불분명 | 그 밖, 또는 두 쪽이 다 있는 core가 5개 미만 | 이 행 수로는 가릴 수 없다 |

빼는 행은 ok가 아닌 행과, D1과 같은 기준의 표시(`flag_short_forming`, `flag_regio_ambiguous`)가 붙은 ok 행이다.

**보고만 하는 것 (판정에 쓰지 않음):** strain·inter·solv 각각의 D, 골격 D를 뺀 D, 같은 칸에서 v1 행과 짝지은 차이, 가까운 쪽과 먼 쪽의 장벽 순서가 더하기 예측과 달라진 칸 수, 규칙 예측(가까운 쪽 −6.16, 먼 쪽 −1.18)의 MAE와 더하기 예측(NA = 0)의 MAE, 쌍극자별 성공률.

- 채널은 각 전이상태의 구조에서 나눈 값이고 전이상태의 이르고 늦음이 다르면 채널끼리의 몫도 달라진다(Bickelhaupt & Houk 2017). 그래서 채널별 D를 원인으로 쓰지 않는다.
- 같은 칸 짝 비교에는 규칙을 찾은 v1 행이 들어 있다. 이것만으로 "확인"이라 쓰지 않는다.
- 장벽 순서는 방향마다 전이상태 하나씩의 전자 에너지 비교다. 선택성 비율로 바꾸지 않는다.

**세션이 할 일 (사용자가 끝났는지 물었거나 이어서 하라고 했을 때)**

1. `ls -t $X2/logs/d1v2_post_*.out | head -1 | xargs tail -40`. 마지막 줄이 `POST OK`여야 한다. 아니면 9절.
2. `$R2/C_report.json`의 `all_pass`가 true이고 `R_report.json`에 멈춤 표시가 없는지 본다.
3. 보고서 `$R2/REPORT_D1XV2.md`(한국어, 표 위주)를 쓴다: 분류 표(쌍극자 × 쪽, ok와 실패 사유), 실제 core-h와 날짜, 주 판정(D, [L, U], core 수, v1 값과 나란히), 두 쪽의 n·평균·중앙값·SD, 위 보고 항목, 뺀 행, 한계(전자 에너지, 칸마다 전이상태 하나, 쌍극자별 행 수가 고르지 않음). 숫자는 `V_verdict.json`에서 옮긴다.
4. commit `D1XV2 3: labels and registered test (verdict in V_verdict.json)` → push. `$R2` 전부를 넣는다. **여기서 멈춘다.** 사용자에게 `v2_judge.py`가 찍은 다섯 줄과 보고서를 보여 준다.

다음 지시서(여기서 하지 않음): 새 행의 xTB 토큰을 만들고, 5절에서 고정한 망 15개로 새 행의 NA를 예측해 규칙 예측과 비교한다.

## 9. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `cd376fc`의 후손이 아님, 마지막 결정 번호 < 37, "D1XV2"가 이미 있음, `$X2`나 `analysis/d1x/v2`가 이미 있음, v1 worker나 cycle이 아직 있음 |
| 1 | 12절 파일의 sha256 불일치 |
| 2 | setup이 `SETUP OK`로 끝나지 않음(버전, 데이터셋 sha256, 사용량 270 GiB 초과, 실행 트리 차이), plan 검사 실패, 실행 파일·D1 코드가 v1 등록값과 다름, v1 재계산 불일치 |
| 3–4 | `check` exit 3, `queue/STOP`이 생김(중간 점검 또는 초기 10행 점검), 12일 초과로 `CYCLE_STOP`이 생김 |
| 5 | `post.slurm`의 어느 단계든 0이 아닌 값으로 끝남, 게이트 실패 |
| 언제든 | 계산 방법·키워드·게이트를 바꾸고 싶어짐, 목록을 바꾸거나 실패한 행을 다른 행으로 채우고 싶어짐, 판정 규칙을 결과를 본 뒤 바꾸고 싶어짐, v1·D1의 파일을 고쳐야 함, 사용자의 다른 잡을 건드려야 함, force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다. `post.slurm`은 원인을 고친 뒤 같은 명령으로 다시 내면 된다: `sbatch -p cpu1,cpu2 analysis/d1x/v2/jobs/post.slurm`.

## 10. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 요청(2026-12-22 09:23 KST, v1이 한쪽 방향만 계산되었으니 반대쪽도 같게 해야 하지 않느냐는 제안; 10:11 KST, "105개 계산 claude code 지시서 만들어줘"). v1의 두 아릴 행 94개에서 두 아릴이 가까운 쪽의 장벽 NA가 먼 쪽보다 5.14 kcal/mol 낮았지만([−6.47, −3.41], core 10개) 같은 자료에서 찾은 규칙이다. 실행 지시서 `docs/specs/D1XV2.md`. | (1) **목록.** 두 치환기가 모두 o/m/p 아릴이고 반대 방향의 D1 기준값(XH, HY, HH)이 모두 있는 v1 ok 행 105개에 대해, 같은 칸의 반대 방향 전이상태를 하나씩 계산한다(`analysis/d1x/v2/rows_v2.csv`, 가까운 쪽 44, 먼 쪽 61, 골격 D 10행 포함). 보충하지 않는다. (2) **방법.** D1X v1과 같다. 실행 파일과 D1 코드의 sha256이 v1 등록값과 같음을 확인하고 K-1·K-2는 되풀이하지 않는다. (3) **판정(제출 전 고정).** 새 행의 장벽 NA로 core 안의 (가까운 쪽 − 먼 쪽) 가중 평균 D와 core bootstrap 95 % 구간 [L, U](10,000회, seed 20261222). U < 0 확인, L > 0 반대, 그 밖 불분명. (4) **고정한 예측.** 규칙 예측은 가까운 쪽 −6.16, 먼 쪽 −1.18. rel2 최종 망, K1_all, TL 각 5개의 sha256을 등록하고, 이 망들의 새 행 예측은 다음 지시서에서 한다. (5) **채널.** strain·inter·solv 셋만 쓰고 보고만 한다. (6) **운영.** `v2/jobs/cycle.slurm`이 매시간 채우고, D-30의 한도 절단 되돌리기와 D-26의 중간 점검을 스스로 하며, 끝나면 `post.slurm`이 판정까지 한다. |

## 11. 참고문헌 (DOI는 OpenAlex에서 확인)

- Young, T. A., Silcock, J. J., Sterling, A. J. & Duarte, F. autodE: Automated calculation of reaction energy profiles—application to organic and organometallic reactions. *Angew. Chem. Int. Ed.* (2020년 온라인, 2021년 권). https://doi.org/10.1002/anie.202011941
- Kramer, C., Fuchs, J. E. & Liedl, K. R. Strong nonadditivity as a key structure–activity relationship feature: distinguishing structural changes from assay artifacts. *J. Chem. Inf. Model.* **55**, 483–494 (2015). https://doi.org/10.1021/acs.jcim.5b00018
- Kriegeskorte, N., Simmons, W. K., Bellgowan, P. S. F. & Baker, C. I. Circular analysis in systems neuroscience: the dangers of double dipping. *Nat. Neurosci.* (2009). https://doi.org/10.1038/nn.2303
- Field, C. A. & Welsh, A. H. Bootstrapping clustered data. *J. R. Stat. Soc. B* **69**, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x
- Bickelhaupt, F. M. & Houk, K. N. Analyzing reaction rates with the distortion/interaction-activation strain model. *Angew. Chem. Int. Ed.* (2017). https://doi.org/10.1002/anie.201701486

## 12. 파일 (4절의 명령으로 꺼낸다)

### `analysis/d1x/v2/SHA256SUMS`

````text
4a83623fbbebeb2ec6c432cd05087182bd38221ae7a22ca3211d2574bc430d3d  analysis/d1x/v2/rows_v2.csv
b65258e0d781a098543b8773daecbc72807f2401e8fa8597814ade7c3d859110  analysis/d1x/v2/v2_run.py
d73a051068ef79eb6585bd4612c872894eb6a0f04388040446421831b190e492  analysis/d1x/v2/v2_judge.py
39e37a4ac6e42206c2561daf1a7ac89605975942b3dd94e093936256e7a409ab  analysis/d1x/v2/jobs/setup.slurm
9136c46cefeeda8febca19dd9371fd332541e4280d8e6e4dff9a66d396614877  analysis/d1x/v2/jobs/cycle.slurm
34a34222fca6d747105d69e7cadcadda2535fb5c8465b4879555436103819bc7  analysis/d1x/v2/jobs/post.slurm
````

### `analysis/d1x/v2/rows_v2.csv`

````text
order_rank,job_id,v1_job_id,dipole,skeleton,side,rxn_XH,rxn_HY,rxn_HH,v1_rxn_XH,v1_rxn_HY,v1_rxn_HH
1,TX323762,TX323761,nitrone,C,far,1005000,1007898,1002105,1005000,1007897,1002105
2,TX011358,TX011357,nitrile oxide,A,far,1008727,1008774,1000010,1008727,1008773,1000010
3,TX074126,TX074125,azide,A,near,1009240,1003502,1000546,1009240,1003501,1000546
4,TX194854,TX194851,azomethine ylide,B,near,1009934,1004269,1001273,,,
5,TX097558,TX097560,azide,B,near,1009386,1009454,1000701,1009386,1009456,1000701
6,TX061725,TX061726,nitrile oxide,D,far,1009102,1009121,1000401,1009102,1009122,1000401
7,TX189729,TX189734,azomethine ylide,B,far,1007101,1004269,1001273,1007102,1004269,1001273
8,TX355143,TX355141,nitrone,D,near,1010846,1010868,1002187,1010846,1010867,1002187
9,TX402888,TX402884,carbonyl ylide,B,near,1005455,1008378,1002564,1005455,1008378,1002564
10,TX093044,TX093042,azide,B,far,1006518,1009420,1000701,1006518,1009418,1000701
11,TX006366,TX006365,nitrile oxide,A,far,1002976,1008742,1000010,1002976,1008741,1000010
12,TX405047,TX405043,carbonyl ylide,B,near,1005468,1011278,1002564,1005467,1011278,1002564
13,TX032228,TX032226,nitrile oxide,B,near,1008858,1006084,1000165,1008858,1006082,1000165
14,TX058605,TX058606,nitrile oxide,D,far,1006223,1003361,1000401,1006223,1003362,1000401
15,TX323286,TX323285,nitrone,C,far,1004997,1007902,1002105,1004997,1007901,1002105
16,TX046386,TX046385,nitrile oxide,C,far,1006146,1009062,1000319,1006146,1009061,1000319
17,TX057274,TX057273,nitrile oxide,D,near,1003354,1009150,1000401,1003354,1009149,1000401
18,TX419035,TX419039,carbonyl ylide,B,far,1008356,1008416,1002564,1008355,1008416,1002564
19,TX263358,TX263359,nitrone,A,near,1010339,1010395,1001676,1010339,1010396,1001676
20,TX185922,TX185927,azomethine ylide,B,far,1007077,1007117,1001273,,,
21,TX087467,TX087465,azide,B,far,1003643,1003683,1000700,1003643,1003681,1000700
22,TX355377,TX355379,nitrone,D,far,1010847,1007985,1002187,1010847,1007986,1002187
23,TX318303,TX318300,nitrone,B,near,1010587,1004868,1001889,1010588,1004866,1001889
24,TX308438,TX308434,nitrone,B,near,1010521,1010655,1001888,1010521,1010653,1001888
25,TX093969,TX093971,azide,B,near,1006523,1006585,1000700,1006523,1006587,1000700
26,TX299384,TX299380,nitrone,B,near,1007667,1010608,1001889,1007668,1010606,1001889
27,TX089491,TX089489,azide,B,far,1003655,1006587,1000700,1003655,1006585,1000700
28,TX254257,TX254259,nitrone,A,near,1004591,1007485,1001676,1004591,1007486,1001676
29,TX435099,TX435103,carbonyl ylide,B,far,1011256,1011272,1002564,1011256,1011272,1002564
30,TX415136,TX415129,carbonyl ylide,B,near,1008331,1008400,1002564,,,
31,TX026177,TX026179,nitrile oxide,B,far,1005979,1008913,1000164,1005979,1008915,1000164
32,TX327274,TX327273,nitrone,C,far,1007882,1005050,1002105,1007882,1005049,1002105
33,TX090834,TX090836,azide,B,near,1006504,1009450,1000701,1006504,1009452,1000701
34,TX042512,TX042511,nitrile oxide,C,far,1003262,1006188,1000319,1003262,1006187,1000319
35,TX332436,TX332435,nitrone,C,far,1010774,1007932,1002105,1010774,1007931,1002105
36,TX258463,TX258461,nitrone,A,far,1007464,1007508,1001676,1007464,1007507,1001676
37,TX357374,TX357376,nitrone,D,far,1010853,1010863,1002187,1010853,1010864,1002187
38,TX204561,TX204567,azomethine ylide,B,far,1009994,1007137,1001273,,,
39,TX328255,TX328256,nitrone,C,near,1007888,1007911,1002105,1007888,1007912,1002105
40,TX098507,TX098505,azide,B,far,1009391,1009443,1000700,1009391,1009441,1000700
41,TX023800,TX023798,nitrile oxide,B,near,1003126,1003176,1000165,1003126,1003174,1000165
42,TX328949,TX328950,nitrone,C,near,1007892,1010805,1002105,1007892,1010806,1002105
43,TX192354,TX192359,azomethine ylide,B,far,1009918,1007125,1001273,,,
44,TX282542,TX282537,nitrone,B,near,1004762,1004907,1001888,1004762,1004905,1001888
45,TX075286,TX075285,azide,A,near,1009247,1006382,1000546,1009247,1006381,1000546
46,TX291454,TX291449,nitrone,B,near,1004818,1004883,1001888,1004818,1004881,1001888
47,TX089829,TX089831,azide,B,near,1006497,1006605,1000700,1006497,1006607,1000700
48,TX215799,TX215800,azomethine ylide,C,near,1010125,1007276,1001450,1010125,1007276,1001450
49,TX025541,TX025543,nitrile oxide,B,far,1003135,1008917,1000164,1003135,1008919,1000164
50,TX423427,TX423431,carbonyl ylide,B,far,1011183,1008394,1002564,1011183,1008394,1002564
51,TX250877,TX250879,nitrone,A,near,1004580,1010395,1001676,1004580,1010396,1001676
52,TX411811,TX411815,carbonyl ylide,B,far,1008312,1005530,1002564,1008311,1005530,1002564
53,TX028776,TX028774,nitrile oxide,B,near,1005996,1008952,1000165,1005996,1008950,1000165
54,TX353087,TX353086,nitrone,D,near,1010840,1005120,1002187,1010840,1005119,1002187
55,TX168925,TX168921,azomethine ylide,B,far,1004169,1010027,1001273,1004170,1010027,1001273
56,TX254263,TX254262,nitrone,A,far,1004591,1007488,1001676,1004591,1007487,1001676
57,TX097270,TX097272,azide,B,near,1009384,1009486,1000701,1009384,1009488,1000701
58,TX033520,TX033518,nitrile oxide,B,near,1008866,1006096,1000165,1008866,1006094,1000165
59,TX202826,TX202829,azomethine ylide,B,far,1009981,1010023,1001273,1009982,1010023,1001273
60,TX178146,TX178149,azomethine ylide,B,far,1004230,1004253,1001273,1004229,1004253,1001273
61,TX355075,TX355074,nitrone,D,near,1010846,1007994,1002187,1010846,1007993,1002187
62,TX433691,TX433694,carbonyl ylide,B,far,1011247,1008400,1002564,,,
63,TX427304,TX427298,carbonyl ylide,B,near,1011207,1008402,1002564,,,
64,TX284013,TX284010,nitrone,B,far,1004769,1010603,1001888,1004769,1010601,1001888
65,TX415876,TX415880,carbonyl ylide,B,far,1008335,1011266,1002564,1008335,1011266,1002564
66,TX266780,TX266777,nitrone,A,far,1010350,1007506,1001676,1010350,1007505,1001676
67,TX076761,TX076762,azide,A,far,1009256,1009257,1000546,1009256,1009258,1000546
68,TX073753,TX073754,azide,A,far,1009237,1009289,1000546,1009237,1009290,1000546
69,TX295258,TX295262,nitrone,B,far,1007641,1004865,1001888,1007641,1004867,1001888
70,TX250194,TX250196,nitrone,A,near,1004578,1010373,1001676,1004578,1010374,1001676
71,TX317908,TX317912,nitrone,B,far,1010583,1007790,1001889,1010583,1007792,1001889
72,TX049712,TX049711,nitrile oxide,C,far,1009027,1006188,1000319,1009027,1006187,1000319
73,TX188025,TX188029,azomethine ylide,B,far,1007089,1010003,1001273,1007089,1010003,1001273
74,TX287559,TX287555,nitrone,B,near,1004795,1004856,1001889,1004796,1004854,1001889
75,TX048129,TX048130,nitrile oxide,C,near,1009017,1009045,1000319,1009017,1009046,1000319
76,TX020471,TX020469,nitrile oxide,B,near,1003103,1008967,1000164,1003103,1008965,1000164
77,TX090476,TX090473,azide,B,far,1006502,1006612,1000701,1006501,1006609,1000700
78,TX427692,TX427696,carbonyl ylide,B,near,1011211,1005500,1002564,1011211,1005500,1002564
79,TX070812,TX070811,azide,A,near,1006359,1006388,1000546,1006359,1006387,1000546
80,TX283124,TX283128,nitrone,B,far,1004768,1004878,1001889,1004767,1004880,1001889
81,TX357648,TX357646,nitrone,D,near,1010854,1008000,1002187,1010854,1007999,1002187
82,TX087139,TX087137,azide,B,far,1003641,1003675,1000700,1003641,1003673,1000700
83,TX257183,TX257182,nitrone,A,far,1007460,1007508,1001676,1007460,1007507,1001676
84,TX424851,TX424856,carbonyl ylide,B,far,1011192,1011270,1002564,1011191,1011270,1002564
85,TX031786,TX031788,nitrile oxide,B,far,1006016,1003162,1000165,1006016,1003164,1000165
86,TX260268,TX260265,nitrone,A,far,1007470,1004610,1001676,1007470,1004609,1001676
87,TX258026,TX258028,nitrone,A,near,1007463,1004609,1001676,1007463,1004610,1001676
88,TX202050,TX202056,azomethine ylide,B,far,1009978,1007149,1001273,,,
89,TX324946,TX324945,nitrone,C,far,1005007,1010802,1002105,1005007,1010801,1002105
90,TX083283,TX083282,azide,B,far,1003617,1003659,1000700,1003618,1003658,1000701
91,TX414003,TX414008,carbonyl ylide,B,far,1008323,1011278,1002564,1008323,1011278,1002564
92,TX428795,TX428799,carbonyl ylide,B,far,1011215,1011296,1002564,,,
93,TX288850,TX288853,nitrone,B,far,1004801,1004861,1001888,1004801,1004863,1001888
94,TX404755,TX404759,carbonyl ylide,B,far,1005468,1005526,1002564,1005468,1005526,1002564
95,TX288249,TX288255,nitrone,B,far,1004798,1004881,1001888,1004800,1004884,1001889
96,TX316515,TX316520,nitrone,B,far,1010576,1007734,1001889,1010575,1007736,1001889
97,TX421391,TX421386,carbonyl ylide,B,near,1008372,1005524,1002564,,,
98,TX357998,TX358000,nitrone,D,far,1010855,1008015,1002187,1010855,1008016,1002187
99,TX187746,TX187750,azomethine ylide,B,far,1007090,1004253,1001273,1007089,1004253,1001273
100,TX325013,TX325014,nitrone,C,near,1005008,1005029,1002105,1005008,1005030,1002105
101,TX049854,TX049853,nitrile oxide,C,far,1009028,1006170,1000319,1009028,1006169,1000319
102,TX168137,TX168141,azomethine ylide,B,far,1004165,1007151,1001273,1004165,1007151,1001273
103,TX317301,TX317298,nitrone,B,near,1010578,1010607,1001888,1010578,1010605,1001888
104,TX101085,TX101087,azide,B,near,1009407,1009461,1000700,1009407,1009463,1000700
105,TX323511,TX323512,nitrone,C,near,1004998,1010807,1002105,,,
````

### `analysis/d1x/v2/v2_run.py`

````python
#!/usr/bin/env python3
"""v2_run.py - D1XV2 (docs/specs/D1XV2.md): task files, registration and submission gate of the 105 opposite-direction rows.

    export D1X_BASE=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2 D1X_RESULTS=$WT/analysis/d1x/v2/results     (every command)
    python v2_run.py plan      # rows_v2.csv -> $XWORK/S (d1x_manifest.csv, d1x_tasks.csv, n_heavy.tsv, pi_order.csv.gz, plan.json)
    python v2_run.py prereg    # results/PREREG_D1XV2.md, results/prereg_d1xv2.json (commit and push before `install`)
    python v2_run.py install   # check, then copy the planned files into $XRUN and $Q
    python v2_run.py check     # registration at HEAD + sha256 (exit 3 otherwise); called by every cycle job
    python v2_run.py status    # finished rows by side and class (no label value)

The files in $XWORK/S have the names and columns of analysis/d1x/sample.py, so collect.py and refs_cr.py run unchanged.
Runs in the D1 venv or in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/v2
D1X = HERE.parent
sys.path.insert(0, str(D1X))
import x_common as C  # noqa: E402

V1_BASE = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x")
V1_RES = D1X / "results"
if C.X == V1_BASE or C.RES == V1_RES:
    sys.exit("STOP: D1X_BASE / D1X_RESULTS point to D1X v1; export the v2 values first")
import prereg as PG  # noqa: E402
import sample as SM  # noqa: E402

ROWS = HERE / "rows_v2.csv"
ROWS_SHA = "4a83623fbbebeb2ec6c432cd05087182bd38221ae7a22ca3211d2574bc430d3d"
INTERIOR_SHA = "5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d"
N_ROWS, N_NEAR, N_FAR = 105, 44, 61
SW, Q = C.XWORK / "S", C.XS / "queue"
REG, REG_MD = C.RES / "prereg_d1xv2.json", C.RES / "PREREG_D1XV2.md"
PATH_EDITED = {"config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "ubai/bin/lfs", "ubai/quota_base.txt",
               "d1x_manifest.csv", "d1x_tasks.csv"}         # differ from v1 by path, quota baseline or row list only
CODE = ["analysis/d1x/v2/rows_v2.csv", "analysis/d1x/v2/v2_run.py", "analysis/d1x/v2/v2_judge.py",
        "analysis/d1x/v2/jobs/setup.slurm", "analysis/d1x/v2/jobs/cycle.slurm", "analysis/d1x/v2/jobs/post.slurm",
        "analysis/d1x/x_common.py", "analysis/d1x/sample.py", "analysis/d1x/collect.py", "analysis/d1x/refs_cr.py",
        "analysis/d1x/runtree_edit.py", "analysis/d1x/runtree/d1x_verify_only.sh", "analysis/d1x/jobs/py.slurm",
        "analysis/d1_ladder/refs_q.py", "analysis/d1_ladder/lad_common.py", "gnn3/gnn3/channels.py",
        "gnn3/gnn3/constants.py", "analysis/espb/results/P_reactions.csv", "analysis/d1x/results/labels_d1x_3ch.parquet"]


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(3)


def rows():
    if C.sha256(ROWS) != ROWS_SHA:
        stop(f"rows_v2.csv sha256 {C.sha256(ROWS)} != {ROWS_SHA}")
    return pd.read_csv(ROWS)


def cmd_plan():
    R = rows()
    src = V1_RES / "interior_manifest.csv.gz"
    if C.sha256(src) != INTERIOR_SHA:
        stop("interior_manifest.csv.gz differs from D1X v1")
    link = C.RES / src.name                                 # collect.py final reads it from $D1X_RESULTS
    C.RES.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(os.path.relpath(src, C.RES))
    M = pd.read_csv(src, keep_default_na=False, dtype=str)
    by = M[M.job_id.isin(set(R.job_id) | set(R.v1_job_id))].set_index("job_id")
    v1 = pd.read_csv(V1_RES / "d1x_status.csv", dtype=str, keep_default_na=False).set_index("job_id")
    a, b = by.loc[R.job_id], by.loc[R.v1_job_id]
    aryl = {"o", "m", "p"}
    checks = {
        "105 distinct rows": len(R) == N_ROWS and R.job_id.is_unique and R.v1_job_id.is_unique,
        "44 near, 61 far": (R.side == "near").sum() == N_NEAR and (R.side == "far").sum() == N_FAR,
        "same cell as the v1 row": list(a.cell_id) == list(b.cell_id),
        "other direction than the v1 row": all(x != y for x, y in zip(a.regio, b.regio)),
        "none submitted in v1": not set(R.job_id) & set(v1.index),
        "every v1 row is ok": set(v1.loc[R.v1_job_id, "class"]) == {"ok"},
        "both substituents are o/m/p aryl": set(a.attach_R1) | set(a.attach_R2) <= aryl,
        "dipole and skeleton": list(a.dipole) == list(R.dipole) and list(a.skeleton) == list(R.skeleton),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    if not all(checks.values()):
        stop("plan checks " + json.dumps(checks))
    SW.mkdir(parents=True, exist_ok=True)
    rank = dict(zip(R.job_id, (int(x) for x in R.order_rank)))
    man = M[M.job_id.isin(rank)].sort_values("job_id")
    C.write_atomic(SW / "d1x_manifest.csv", lambda p: man.to_csv(p, index=False))
    SM.write_csv(SW / "d1x_tasks.csv", SM.TASK_COLS, SM.tasks_rows(M, list(R.job_id), rank))
    C.write_atomic(SW / "n_heavy.tsv", "".join(f"{j}\t{h}\n" for j, h in zip(man.job_id, man.n_heavy)))
    order = R[["job_id", "dipole", "order_rank"]].sort_values("order_rank")
    C.write_atomic(SW / "pi_order.csv.gz", lambda p: order.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0}))
    names = ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz")
    plan = dict(spec="docs/specs/D1XV2.md", checks=checks, first_submit=len(R), manifest_rows=len(man),
                n_d={d: int((R.dipole == d).sum()) for d in C.DIPOLE_INDEX}, rows_sha256=ROWS_SHA,
                sha256={f: C.sha256(SW / f) for f in names}, interior_sha256=INTERIOR_SHA)
    C.write_json(SW / "plan.json", plan)
    print(json.dumps(plan, indent=1))
    return 0


def frozen_models():
    S = D1X / "surrogate" / "results"
    lam0 = C.read_json(S / "kfold" / "K_prep.json")["lam0_sha256"]
    K = pd.read_csv(S / "kfold" / "K_runs.csv")
    T = pd.read_csv(S / "transfer" / "T_runs.csv")
    k1 = K[K.ens == "K1_all"].sort_values("m")
    tl = T[T.arm == "TL"].sort_values("m")
    if not (len(lam0) == len(k1) == len(tl) == 5):
        stop("frozen model list is not 5 + 5 + 5 networks")
    return {"rel2 (D1 only)": lam0, "K1_all (D1 + D1X v1, joint)": {f"m{m}": s for m, s in zip(k1.m, k1.pt_sha256)},
            "TL (D1 then D1X v1)": {f"m{m}": s for m, s in zip(tl.m, tl.pt_sha256)}}


def cmd_prereg():
    import v2_judge as J
    plan = C.read_json(SW / "plan.json")
    v1 = C.read_json(V1_RES / "prereg_d1x.json")["sha256"]["files"]
    files, differ = {}, []
    for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz", "plan.json"):
        files[str(SW / f)] = C.sha256(SW / f)
    for rel in PG.XRUN_FILES:                               # the run chain: byte-equal to v1 except PATH_EDITED
        p = C.XRUN / rel
        if rel in ("d1x_manifest.csv", "d1x_tasks.csv") or not p.exists():
            continue
        files[str(p)] = C.sha256(p)
        want = v1.get(str(V1_BASE / "run" / rel))
        if rel not in PATH_EDITED and files[str(p)] != want:
            differ.append(rel)
    for path, sha in v1.items():                            # the D1 code that the chain imports: unchanged since v1
        if str(C.D1_EDA) in path:
            files[path] = C.sha256(path)
            if files[path] != sha:
                differ.append(path)
    if differ:
        stop("run files differ from D1X v1: " + ", ".join(differ))
    chk = C.read_json(C.RES / "runtree_check.json")
    if not chk["ok"]:
        stop("runtree_check.json is not ok")
    self = J.selftest()
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    reg = dict(spec="docs/specs/D1XV2.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head_before=head,
               rows=dict(n=N_ROWS, near=N_NEAR, far=N_FAR, sha256=ROWS_SHA, n_by_dipole=plan["n_d"]),
               rule=J.RULE, v1_reference=self, frozen_models=frozen_models(),
               sha256=dict(code={r: C.sha256(C.REPO / r) for r in CODE}, files=files))
    C.write_json(REG, reg)
    L = ["# PREREG_D1XV2 - 반대 방향 105개, 제출 전 등록", "",
         f"작성 {reg['at']}, 등록 직전 HEAD `{head}`, 지시서 `docs/specs/D1XV2.md`", "",
         f"- 목록: `analysis/d1x/v2/rows_v2.csv` sha256 `{ROWS_SHA}` (가까운 쪽 {N_NEAR}, 먼 쪽 {N_FAR}). 보충 없음."] + [
         f"- {k}: {v}" for k, v in J.RULE.items()] + [
         f"- v1에서 같은 계산을 한 값(이 규칙을 찾은 자료): {json.dumps(self, ensure_ascii=False)}", "",
         "고정한 모델 가중치와 코드, 실행 파일의 sha256은 `prereg_d1xv2.json`에 있다. `v2_run.py install/check`와 cycle job은 이 값과 HEAD를 확인하고, 다르면 exit 3으로 멈춘다."]
    C.write_atomic(REG_MD, "\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def prereg_ok():
    for p in (REG, REG_MD):
        rel = str(p.relative_to(C.REPO))
        if not p.is_file():
            print(f"STOP: {rel} 없음 (등록 전에는 제출하지 않는다)")
            return False
        for cmd in (["cat-file", "-e", f"HEAD:{rel}"], ["diff", "--quiet", "HEAD", "--", rel]):
            if subprocess.run(["git", "-C", str(C.REPO), *cmd]).returncode:
                print(f"STOP: {rel} 가 HEAD 와 다르거나 commit되지 않았다")
                return False
    S = C.read_json(REG)["sha256"]
    bad = [r for r, s in S["code"].items() if C.sha256(C.REPO / r) != s]
    bad += [p for p, s in S["files"].items() if not Path(p).exists() or C.sha256(p) != s]
    if bad:
        print("STOP: 등록된 sha256과 다르다: " + ", ".join(bad))
    return not bad


def cmd_install():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        shutil.copy2(SW / f, C.XRUN / f)
    Q.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SW / "n_heavy.tsv", Q / "n_heavy.tsv")
    C.write_atomic(Q / "max_inflight", f"{SM.MAX_INFLIGHT}\n")
    return cmd_check()


def cmd_check():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        if not (C.XRUN / f).is_file() or C.sha256(C.XRUN / f) != C.sha256(SW / f):
            print(f"STOP: $XRUN/{f} 가 등록한 목록과 다르다")
            return 3
    print(f"registration ok; tasks {len(SM.submitted_ids())}")
    return 0


def cmd_status():
    cls, side = SM.classes_now(), dict(zip(rows().job_id, rows().side))
    n = Counter((side[j], cls.get(j, "")) for j in side)
    out = dict(at=time.strftime("%F %T"), finished=sum(v for (_, c), v in n.items() if c in SM.FINAL), of=N_ROWS,
               by_side={s: {c: v for (t, c), v in sorted(n.items()) if t == s} for s in ("near", "far")})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    CMD = {"plan": cmd_plan, "prereg": cmd_prereg, "install": cmd_install, "check": cmd_check, "status": cmd_status}
    sys.exit(CMD[sys.argv[1]]())
````

### `analysis/d1x/v2/v2_judge.py`

````python
#!/usr/bin/env python3
"""v2_judge.py - D1XV2 (docs/specs/D1XV2.md 8): non-additivity of the new rows and the registered test.

    python v2_judge.py selftest   # the same calculation on the 94 v1 rows; must give the registered v1 values
    python v2_judge.py run        # after Phase C: results/V_na.csv, results/V_verdict.json

NA_c = E_c(X,Y) - E_c(X,H) - E_c(H,Y) + E_c(H,H) for c = strain, inter, solv, barrier (kcal/mol).
E(X,Y): labels_d1x_3ch.parquet; the three D1 references: analysis/espb/results/P_reactions.csv, by the rxn ids fixed in
rows_v2.csv before any new label existed. Runs in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

CH = ("strain", "inter", "solv", "barrier")
B, SEED = 10000, 20261222
MIN_CORES = 5
RULE_NA = {"near": -6.16, "far": -1.18}                      # mean barrier NA of the 94 v1 rows; frozen prediction
V1 = dict(n_near=55, n_far=39, D=-5.14, lo=-6.47, hi=-3.41, cores=10)
RULE = {
    "가까운 쪽 / 먼 쪽": "생성물에서 두 아릴 고리 사이의 최단 결합 수. 골격 A, B, C는 3이면 가까움, 4면 멂. 골격 D는 4면 가까움, 5면 멂 (rows_v2.csv의 side)",
    "비가산성": "NA = E(X,Y) - E(X,H) - E(H,Y) + E(H,H). 주 판정은 장벽 NA",
    "주 판정": "새 행만 쓴다. D = core(쌍극자/골격) 안에서 (가까운 쪽 평균 - 먼 쪽 평균)을 n1 n2/(n1+n2)로 가중 평균. "
             "core를 복원 추출한 bootstrap 10,000회(seed 20261222)의 95 % 구간 [L, U]",
    "판정 기준": "U < 0이면 '확인', L > 0이면 '반대', 그 밖은 '불분명'. 두 쪽이 다 있는 core가 5개 미만이면 '불분명'",
    "빼는 행": "ok가 아닌 행, 그리고 D1과 같이 flag_short_forming 또는 flag_regio_ambiguous인 ok 행",
    "보조 (판정에 쓰지 않음)": "채널별 D, 골격 D를 뺀 D, 같은 칸의 가까운 쪽 - 먼 쪽 (v1 행과 짝), 더하기 예측과 장벽 순서가 뒤집힌 칸 수, 규칙 예측의 MAE",
    "규칙이 미리 내는 예측": "가까운 쪽 NA = -6.16, 먼 쪽 NA = -1.18 kcal/mol (v1 94행의 평균)",
    "모델 비교 (다음 지시서)": "아래 고정한 가중치의 망 5개 평균으로 새 행의 NA를 예측해 MAE와 상관계수를 규칙 예측과 비교한다. "
                      "이 가중치는 새 라벨로 다시 학습하거나 고르지 않는다",
}


def d1_table():
    return pd.read_csv(C.REPO / "analysis" / "espb" / "results" / "P_reactions.csv",
                       usecols=["rxn_id", *CH], float_precision="round_trip").set_index("rxn_id")


def na_table(ids, side, core, anchors, labels, D1):
    """One row per id: E, additive value and NA for the four values. anchors = [(XH, HY, HH), ...] rxn ids."""
    out = []
    for j, s, k, (xh, hy, hh) in zip(ids, side, core, anchors):
        rec = dict(job_id=j, side=s, core=k)
        for c in CH:
            add = D1.at[xh, c] + D1.at[hy, c] - D1.at[hh, c]
            rec[f"E_{c}"], rec[f"add_{c}"], rec[f"NA_{c}"] = labels.at[j, c], add, labels.at[j, c] - add
        out.append(rec)
    return pd.DataFrame(out)


def interval(num, wt):
    """Weighted mean of per-core values num/wt with a core bootstrap: (estimate, L, U, cores used)."""
    num, wt = np.asarray(num, float), np.asarray(wt, float)
    if not (wt > 0).any():
        return dict(D=None, lo=None, hi=None, cores=0)
    W = np.random.default_rng(SEED).multinomial(len(wt), [1 / len(wt)] * len(wt), size=B)
    den = W @ wt
    keep = den > 0
    lo, hi = np.percentile((W @ num)[keep] / den[keep], [2.5, 97.5])
    return dict(D=float(num.sum() / wt.sum()), lo=float(lo), hi=float(hi), cores=int((wt > 0).sum()))


def near_minus_far(T, col="NA_barrier"):
    num, wt = [], []
    for _, g in T.groupby("core"):
        a, b = g.loc[g.side == "near", col], g.loc[g.side == "far", col]
        w = len(a) * len(b) / (len(a) + len(b))
        wt.append(w)
        num.append(w * (a.mean() - b.mean()) if w else 0.0)
    return interval(num, wt)


def verdict(r):
    if r["D"] is None or r["cores"] < MIN_CORES:
        return "불분명"
    return "확인" if r["hi"] < 0 else "반대" if r["lo"] > 0 else "불분명"


def v1_rows():
    R = pd.read_csv(HERE / "rows_v2.csv")
    R = R[R.v1_rxn_XH.notna()]
    L = pd.read_parquet(HERE.parent / "results" / "labels_d1x_3ch.parquet").set_index("job_id")
    other = {"near": "far", "far": "near"}
    anc = [tuple(int(x) for x in t) for t in R[["v1_rxn_XH", "v1_rxn_HY", "v1_rxn_HH"]].itertuples(index=False)]
    return na_table(R.v1_job_id, [other[s] for s in R.side], R.dipole + "/" + R.skeleton, anc, L, d1_table())


def selftest():
    T = v1_rows()
    r = near_minus_far(T)
    m = T.groupby("side").NA_barrier.mean()
    got = dict(n_near=int((T.side == "near").sum()), n_far=int((T.side == "far").sum()), mean_near=round(m["near"], 2),
               mean_far=round(m["far"], 2), **{k: round(v, 2) for k, v in r.items()})
    ok = (got["n_near"], got["n_far"], got["cores"]) == (V1["n_near"], V1["n_far"], V1["cores"]) \
        and all(abs(got[k] - V1[k]) <= 0.05 for k in ("D", "lo", "hi")) \
        and abs(got["mean_near"] - RULE_NA["near"]) <= 0.01 and abs(got["mean_far"] - RULE_NA["far"]) <= 0.01
    if not ok:
        print("STOP: selftest", got, "registered", V1, RULE_NA)
        raise SystemExit(3)
    return got


def run():
    ref = selftest()
    R = pd.read_csv(HERE / "rows_v2.csv").set_index("job_id", drop=False)
    L = pd.read_parquet(C.RES / "labels_d1x_3ch.parquet").set_index("job_id")
    rec = {r["job_id"]: r for r in json.loads((C.RES / "labels_d1x.json").read_text())}
    if set(L.index) != set(rec) or not set(L.index) <= set(R.job_id):
        print("STOP: labels_d1x.json / labels_d1x_3ch.parquet / rows_v2.csv do not match")
        return 3
    flagged = [j for j in L.index if any((rec[j].get("flags") or {}).get(f) for f in ("flag_short_forming", "flag_regio_ambiguous"))]
    use = R[R.job_id.isin(set(L.index) - set(flagged))]
    anc = [tuple(int(x) for x in t) for t in use[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)]
    T = na_table(use.job_id, use.side, use.dipole + "/" + use.skeleton, anc, L, d1_table())
    T["v1_job_id"] = list(use.v1_job_id)
    main = near_minus_far(T)
    # secondary: report only
    chan = {c: near_minus_far(T, f"NA_{c}") for c in ("strain", "inter", "solv")}
    no_d = near_minus_far(T[~T.core.str.endswith("/D")])
    P = T.merge(v1_rows(), left_on="v1_job_id", right_on="job_id", suffixes=("", "_v1"))
    sgn = np.where(P.side == "near", 1.0, -1.0)
    P["d_NA"] = sgn * (P.NA_barrier - P.NA_barrier_v1)       # near minus far in the same cell
    P["gap_dft"] = sgn * (P.E_barrier - P.E_barrier_v1)
    P["gap_add"] = sgn * (P.add_barrier - P.add_barrier_v1)
    g = P.groupby("core").d_NA
    pair = dict(n_cells=len(P), **interval(g.sum(), g.size()))
    flip = dict(n_cells=len(P), order_changed=int((np.sign(P.gap_dft) != np.sign(P.gap_add)).sum()),
                near_lower_dft=int((P.gap_dft < 0).sum()), near_lower_additive=int((P.gap_add < 0).sum()),
                note="칸마다 방향별 TS 하나씩만 비교한 전자 에너지 장벽이다. 선택성 비율이 아니다")
    pred = T.side.map(RULE_NA)
    mae = dict(rule=float((T.NA_barrier - pred).abs().mean()), additive=float(T.NA_barrier.abs().mean()))
    st = pd.read_csv(C.RES / "d1x_status.csv", dtype=str, keep_default_na=False)
    st["side"] = st.job_id.map(R.side)
    st["ok"] = st["class"] == "ok"
    done = {k: v.groupby("dipole").ok.agg(["sum", "size"]).to_dict("index") for k, v in st.groupby("side")}
    s = T.groupby("side").NA_barrier.agg(["size", "mean", "median", "std"]).to_dict("index")
    out = dict(spec="docs/specs/D1XV2.md 8", verdict=verdict(main), main=main, by_side=s, v1_reference=ref, channels=chan,
               without_skeleton_D=no_d, same_cell=pair, order=flip, mae_barrier_NA=mae, n_flagged=len(flagged), flagged=flagged,
               ok_by_side_dipole=done, B=B, seed=SEED)
    C.write_atomic(C.RES / "V_na.csv", lambda p: T.to_csv(p, index=False))
    C.write_json(C.RES / "V_verdict.json", out)
    f = lambda r: "없음" if r["D"] is None else f"{r['D']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] (core {r['cores']}개)"  # noqa: E731
    print("새 행 NA:", {k: (int(v["size"]), round(v["mean"], 2)) for k, v in s.items()})
    print("주 판정: 가까운 쪽 - 먼 쪽 =", f(main), "->", out["verdict"], "| v1:", ref["D"], [ref["lo"], ref["hi"]])
    print("채널별(보고만):", {k: f(v) for k, v in chan.items()})
    print("골격 D 제외:", f(no_d), "| 같은 칸 짝:", f(pair), f"n {len(P)}")
    print("장벽 순서가 더하기 예측과 다른 칸:", flip["order_changed"], "/", len(P), "| 규칙 MAE", round(mae["rule"], 2), "더하기 MAE", round(mae["additive"], 2))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        print("selftest ok", json.dumps(selftest()))
        sys.exit(0)
    sys.exit(run())
````

### `analysis/d1x/v2/jobs/setup.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1v2_set
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2/logs/%x_%j.out
# analysis/d1x/v2/jobs/setup.slurm - docs/specs/D1XV2.md 5: run tree of D1XV2 (jobs/xrun_setup.slurm with the v2 base).
# Copy of the D1 run tree with the same path-only edits, D1 dataset in $XS/d1, quota baseline, engine versions as in D1X 1-4.
# Idempotent. D1 and D1X v1 are only read.
set -euo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2; XRUN=$X/run; XS=$X/scratch
D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/v2/results PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
mkdir -p "$XRUN" "$XS/jobs" "$XS/logs" "$XS/queue/pbslog" "$XS/queue/log" "$XS/d1" "$X/work/M" "$X/home01/d1_ledger" "$D1X_RESULTS"

# engine and package versions: the D1X start conditions 1-4 and 1-5 (s0_start.py, unchanged)
"$PY" - "$WT/analysis/d1x" <<'PYEOF'
import json, sys
sys.path.insert(0, sys.argv[1])
import s0_start as S
r = {"1-4": S.c14(), "1-5": S.c15()}
S.C.write_json(S.C.RES / "S0_env.json", r)
print(json.dumps({k: v["ok"] for k, v in r.items()}))
sys.exit(0 if all(v["ok"] for v in r.values()) else 3)
PYEOF

if [ ! -e "$X/work/xrun_setup.done" ]; then          # once only: a second rsync would put D1's RETRIES.md etc. back
    rsync -a --exclude results/ --exclude '.git/' "$D1RUN/" "$XRUN/"
    "$PY" "$WT/analysis/d1x/runtree_edit.py" apply
    date -Is > "$X/work/xrun_setup.done"
fi
git -C "$WT" archive origin/d1-dataset D1_build/dataset | tar -x -C "$XS/d1" --strip-components=2
( cd "$XS/d1" && sha256sum -c SHA256SUMS | tail -3 )

# quota baseline for ubai/bin/lfs from block counts (D1X DECISIONS D-19, D-20)
if ! grep -q "src=find_blocks_job_" "$XRUN/ubai/quota_base.txt"; then
    t=$(date +%s)
    read -r kb f < <(find /gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    read -r dkb df < <(find "$X" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "%d %d\n", s / 2, n}')
    echo "kb_used=$kb kb_soft=314572800 kb_hard=325058560 f_used=$f f_soft=10240000 t=$t src=find_blocks_job_$SLURM_JOB_ID du_kb=$dkb du_f=$df t_du=$t" > "$XRUN/ubai/quota_base.txt.tmp"
    mv "$XRUN/ubai/quota_base.txt.tmp" "$XRUN/ubai/quota_base.txt"
fi
cat "$XRUN/ubai/quota_base.txt"
kb=$(grep -o 'kb_used=[0-9]*' "$XRUN/ubai/quota_base.txt" | cut -d= -f2)
[ "$kb" -le 283115520 ] || { echo "STOP: used $((kb / 1048576)) GiB > 270 GiB (workers stop claiming at 280 GiB)"; exit 3; }
"$PY" "$WT/analysis/d1x/runtree_edit.py" check
echo "SETUP OK $(date)"
````

### `analysis/d1x/v2/jobs/cycle.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1v2_cyc
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2/logs/%x_%j.out
# analysis/d1x/v2/jobs/cycle.slurm - docs/specs/D1XV2.md 7: unattended run of the 105 rows (no session, no login-node daemon).
# Each run: queue the next run (+1 h) -> put back rows cut by a worker's 48 h wall (D-30) -> interim rule (D-26) ->
# registration check -> keep W_RUN workers and one afterany successor each within MaxSubmit 20 (options = fill_excl.slurm).
# No row left -> v2/jobs/post.slurm. $X/work/M: CYCLE_STOP = no more cycles; W_RUN = number of workers (default 10).
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2; XRUN=$X/run; Q=$X/scratch/queue; M=$X/work/M
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/v2/results PYTHONDONTWRITEBYTECODE=1
CAP=20; KEEP=1; EXCL=n116; LIMIT_DAYS=12
W_RUN=$(cat "$M/W_RUN" 2>/dev/null || echo 10)
LOG=$M/submissions.tsv
echo "host $(hostname) start $(date) W_RUN=$W_RUN"
mkdir -p "$M" "$Q/pbslog"
[ -f "$M/CYCLE_STOP" ] && { echo "CYCLE_STOP: $(head -1 "$M/CYCLE_STOP")"; exit 0; }
[ -f "$Q/STOP" ] && { echo "STOP: $(head -3 "$Q/STOP")"; exit 0; }
"$PY" "$WT/analysis/d1x/v2/v2_run.py" check || exit 3
[ -f "$M/first_fill" ] || date +%s > "$M/first_fill"
if [ $(( $(date +%s) - $(cat "$M/first_fill") )) -gt $(( LIMIT_DAYS * 86400 )) ]; then
    echo "LIMIT: more than $LIMIT_DAYS days since the first fill" | tee "$M/CYCLE_STOP"; exit 0
fi
renew() {
    local try nxt
    for try in 1 2 3; do
        nxt=$(sbatch --parsable -p cpu1,cpu2 --begin=now+1hour "$WT/analysis/d1x/v2/jobs/cycle.slurm" 2>&1) && { echo "next cycle $nxt"; return 0; }
        echo "renew try $try: $nxt"; sleep 60
    done
    echo "NOT RENEWED"; return 1
}

# 1) a failed mark written within 15 min of the end of a worker that hit its wall is a cut, not a result (D-30)
undecided=0
is_cut() {   # $1 worker job id, $2 mtime of the mark -> 0 cut, 1 result, 2 not decidable yet
    local st end e
    [[ "$1" =~ ^[0-9]+$ ]] || return 1
    IFS='|' read -r st end < <(sacct -j "$1" -X -n -P -o State,End 2>/dev/null | head -1)
    case "${st:-}" in
        TIMEOUT*) e=$(date -d "$end" +%s 2>/dev/null) || return 2
                  [ "$2" -ge $(( e - 900 )) ] && return 0; return 1 ;;
        ""|RUNNING*|COMPLETING*) [ $(( $(date +%s) - $2 )) -lt 900 ] && return 2; return 1 ;;
        *) return 1 ;;
    esac
}
for f in "$Q"/failed/*; do
    [ -e "$f" ] || continue
    t=${f##*/}
    w=$(awk 'NR==1{print $1}' "$f"); [ -n "$w" ] || w=$(awk 'NR==1{print $1}' "$Q/claims/$t/owner" 2>/dev/null)
    w=${w%%.*}
    is_cut "$w" "$(stat -c %Y "$f")"; r=$?
    if [ $r -eq 0 ]; then
        mv "$f" "$M/failed_$t.walltime_$(date +%Y%m%d%H%M%S)" && echo "$t: cut by the wall of worker $w, put back"
        rm -f "$Q/workers/$w".cleared.*
    elif [ $r -eq 2 ]; then undecided=$((undecided + 1)); echo "$t: mark of worker $w not decidable yet"; fi
done
left=$(( $(awk -F, 'NR>1{print $1}' "$XRUN/d1x_tasks.csv" | while read -r t; do
             [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || echo "$t"; done | wc -l) + undecided ))
if [ "$left" -eq 0 ]; then
    echo "no row left"
    [ -f "$M/post_submitted" ] && { echo "post already submitted: $(cat "$M/post_submitted")"; exit 0; }
    j=$(sbatch --parsable -p cpu1,cpu2 "$WT/analysis/d1x/v2/jobs/post.slurm" 2>&1) && echo "$j" > "$M/post_submitted" && echo "post $j" && exit 0
    echo "post not submitted: $j"; renew; exit 1
fi
renew || exit 1

# 2) interim rule: the D1 check that the workers run at 50 finished rows; the ok fraction is not a STOP reason (D-12, D-26)
"$PY" - "$XRUN/results/INTERIM_state.json" "$Q/STOP" <<'PYEOF'
import json, os, sys
src, stop = sys.argv[1:]
keep = ("같은 사유 pipeline", "라벨 게이트 탈락", "infra_fail", "입체 행 stereo_mismatch")
st = json.load(open(src, encoding="utf-8")) if os.path.isfile(src) else []
hits = [h for e in st if (e.get("threshold") or 0) >= 50 for h in e.get("hits", []) if h.startswith(keep)]
if hits:
    open(stop, "w", encoding="utf-8").write("D1XV2 interim STOP:\n" + "\n".join(hits) + "\n")
    print("STOP written:", hits)
PYEOF
[ -f "$Q/STOP" ] && { echo "STOP: $(head -3 "$Q/STOP")"; exit 0; }

# 3) workers
submit_worker() {   # $1 = dependency job id or empty
    local dep=() out rc
    [ -n "$1" ] && dep=(--dependency="afterany:$1")
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="$gen" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$XRUN/d1x_tasks.csv" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J d1v2w -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL "${dep[@]}" -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    rc=$?
    echo -e "$(date -Is)\t$gen\t$1\t$rc\t$out" >> "$LOG"
    echo "worker ${1:+after $1 }rc $rc $out"
    return $rc
}
gen=v$(date +%m%d%H%M)
mapfile -t RUN < <(squeue -h -u "$USER" -n d1v2w -t R -o %A)
mapfile -t PEND < <(squeue -h -u "$USER" -n d1v2w -t PD -o "%A %E")
n_all=$(squeue -h -u "$USER" -r | wc -l)
free=$(( CAP - KEEP - n_all ))
imm=0; for p in "${PEND[@]}"; do [[ "$p" == *afterany* ]] || imm=$((imm + 1)); done
echo "left $left (undecided $undecided) running ${#RUN[@]} pending ${#PEND[@]} (no dependency $imm) all jobs $n_all free $free"
need=$(( W_RUN - ${#RUN[@]} - imm )); [ "$need" -gt "$left" ] && need=$left
while [ "$need" -gt 0 ] && [ "$free" -gt 0 ]; do
    submit_worker "" || break
    need=$((need - 1)); free=$((free - 1))
done
for r in "${RUN[@]}"; do
    [ "$free" -gt 0 ] && [ "$left" -gt "${#RUN[@]}" ] || break
    has=0; for p in "${PEND[@]}"; do [[ "$p" == *"afterany:$r"* ]] && has=1; done
    [ $has -eq 1 ] && continue
    submit_worker "$r" || break
    free=$((free - 1))
done
"$PY" "$WT/analysis/d1x/v2/v2_run.py" status
echo "end $(date)"
````

### `analysis/d1x/v2/jobs/post.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1v2_post
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2/logs/%x_%j.out
# analysis/d1x/v2/jobs/post.slurm - docs/specs/D1XV2.md 8: labels, 3 channels and the registered test. Stops at the first error.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2; A=$WT/analysis/d1x
D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$A/v2/results PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
step "$D1PY" "$A/v2/v2_run.py" check
step "$D1PY" "$A/collect.py" agg
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
step python "$A/refs_cr.py" run
step python "$A/collect.py" final
step python "$A/v2/v2_judge.py" run
echo "POST OK $(date)"
````
