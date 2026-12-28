# D1XREST — 남은 칸도 모델 하나로 채우기 위한 xTB 계산 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XALL의 commit `2f1de67` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XREST.md`로 commit한다. **D1XALL의 다음 계산이다.** 지금 도는 D1XALL은 멈추지도 고치지도 않는다.
**새 코드와 결과:** `analysis/d1x/tfr/`, `analysis/d1x/tfr/results/`
**scratch:** `$A=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr` (새로 만든다)
**읽기만 하는 것 (수정·삭제 금지):** `analysis/d1x/`와 `analysis/deploy/`의 기존 코드와 결과. 특히 **`analysis/d1x/tfa/`와 `/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa`(돌고 있는 D1XALL)**. `DECISIONS.md`에 한 행을 더하는 것만 예외다. D1XEZ의 scratch, D1의 xTB 구조와 실행 환경도 읽기만 한다.
**순서:** 단계 0 점검 → 1 결정·코드 commit → 2 준비 잡 → 3 기다리는 잡 하나 제출(세션 종료, 나머지는 저절로 이어짐) → 4 확인·보고 commit → **멈춤**

> **사용자 결정 (2026-12-27 10:25 KST):** "나는 여기에서 생성된 데이터셋 자체도 논문의 하나의 novelty라고 생각되는데(sn2, e2 논문처럼) 그렇다면 일관적으로 가져가야하지 않나?" 그래서 D1 값의 더하기로 채우려던 칸과, D1 값이 하나만 있어 비워 두었던 칸도 같은 모델로 채운다.
> **Claude가 정한 값 (사용자 확인 전):** 계산 순서(1절의 묶음 4~7), D1XALL이 끝난 뒤에 시작, 추첨 번호 20261227, 기준이 하나일 때 X,H를 먼저 쓰는 것, 일꾼 수 8.

- 8절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`로 한다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고 python은 돌리지 않는다. 상주 프로세스는 두지 않는다. MaxJobs 10, MaxSubmit 20이다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- **할 일.** D1XALL이 구조를 만들지 않는 칸 가운데 모델로 채울 수 있는 50,704칸에서, 칸마다 가까운 쪽 전이상태 하나와 먼 쪽 전이상태 하나를 xTB로 찾는다(전이상태 101,408개). DFT는 돌리지 않는다. 모델 예측도 하지 않는다.
- **끝나면.** 표 128,000칸 가운데 97,931칸(D1XALL 47,227 + 이 계산 50,704)을 모델 하나로 채울 수 있다.

| 묶음 (이 순서로 계산) | 칸 | 전이상태 | 예상 core-h |
|---|---|---|---|
| 4. DFT로 확인한 골격 조합 10개의 두 아릴 칸 가운데 D1 기준이 하나씩만 있는 칸 | 3,828 | 7,656 | 8,400 |
| 5. D1XALL이 더하기로 채운 칸(한쪽 이상이 고리 없는 direct 치환기). 더하기 값을 낸 것과 **같은 전이상태 두 개** | 26,547 | 53,094 | 37,400 |
| 6. D1 기준이 두 방향 모두 하나씩만 있는 다른 칸, 양쪽 치환기에 고리가 있음 | 11,001 | 22,002 | 24,200 |
| 7. D1 기준이 두 방향 모두 하나씩만 있는 다른 칸, 한쪽 이상이 고리 없는 direct | 9,328 | 18,656 | 13,000 |
| **합** | **50,704** | **101,408** | **83,000** |

- **순서의 뜻.** 묶음 4가 끝나면(약 이틀) 주장에 쓰는 골격 조합 10개의 두 아릴 칸 36,000칸 가운데 35,758칸에 구조가 있다(D1XALL의 묶음 0·1 31,880칸, 묶음 2의 50칸, 이 묶음 3,828칸).
- **더하기 값은 남긴다.** 묶음 5의 더하기 값은 `tfa/results/sums_all.csv.gz`에 있다. 같은 전이상태를 쓰므로 모델 값과 칸마다 바로 견줄 수 있다. 데이터셋에는 모델 값을 넣고 더하기는 비교용 열로 둔다.
- **기준이 하나인 칸.** 모델의 장벽은 (D1 기준값 + 예측한 차이)이고, 기준이 둘이면 두 값의 평균이다. 기준이 하나여도 계산할 수 있다. 두 방향은 같은 종류의 기준(둘 다 X,H 또는 둘 다 H,Y)을 쓴다. X,H를 먼저 쓴다(23,159칸). H,Y만 있는 칸은 아자이드, 나이트릴 옥사이드에서만 쓴다(998칸).
- **그래도 비는 30,069칸.** 약 21,900칸은 한 방향 이상에 D1 기준이 없다(대부분 일라이드). 약 6,200칸은 기준들의 E/Z 형이나 접근 방향이 서로 다르다. 약 1,900칸은 기준이 하나 있지만 두 방향이 같은 종류가 아니거나 형·방향을 정할 수 없다.
- **확인된 정도.** 이미 있는 DFT에서 기준 하나로 줄여 본 60행의 장벽 평균 오차는 X,H만 쓸 때 0.98, H,Y만 쓸 때 1.21, 둘 다 쓸 때 0.98 kcal/mol이다(등록하지 않은 사후 분석, 아조메타인 일라이드는 없음). 나이트릴 옥사이드 + 사이클로옥타인은 두 방향의 DFT가 다 있는 칸이 2개뿐인데, 묶음 4의 2,700칸이 여기에 든다. 양쪽 모두 고리가 없는 칸의 DFT는 3행뿐이다. 결과를 쓸 때 묶음 번호를 함께 적는다.
- **예상 기간.** D1X 첫 묶음 269행에서 잰 평균(고리 없음 0.36, 한쪽 0.75, 양쪽 1.10 core-h)으로 어림했다. 24코어 일꾼 8개가 쉬지 않고 돌면 약 18일이다. 대기 시간은 넣지 않았다. D1XALL이 끝난 뒤에 시작한다.
- **하지 않는 것.** 모델 학습과 예측, DFT, 실패한 행을 다른 전이상태로 채우기, D1XALL의 파일을 고치기.

## 2. 이름과 경로

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x A=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr ALL=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa
cd $WT
```

| 이름 | 뜻 |
|---|---|
| `tfr/results/rows_rest.csv.gz` | 전이상태 101,408개의 목록. `layer` = 묶음 4~7, `refs` = 쓰는 기준(XH+HY, XH, HY), `block`, `chunk` |
| `tfr/rest_run.py` | D1XALL의 `tfa/all_run.py`를 **그대로 불러** 이 목록과 이 폴더에서 돌린다. 방법과 판정은 D1XALL과 같다 |
| chunk (0–509) | 200행(100칸). 일꾼 하나가 한 번에 맡는 크기 |
| block (`$A/b00`–`b26`) | 최대 4,000행. 다 끝나면 토큰을 만들고 구조를 압축 파일로 묶어 확인한 뒤 풀린 파일을 지운다 |
| 기다리는 잡 | `wait.slurm`(1코어, 1분 이내). 6시간마다 D1XALL의 마지막 chunk가 나갔는지 보고, 나갔으면 첫 일꾼을 낸다 |
| 일꾼 | `work.slurm` 잡 하나(24코어, 48시간). D1XALL의 일꾼과 같은 방식으로 이어진다 |
| `$A/ctl/` | 조절하는 파일: `GO`(D1XALL을 기다리지 않고 시작), `W_RUN`(일꾼 수), `NC`(일꾼당 코어), `HOLD`(새 일을 맡지 않음), `STOP`(프로그램이 멈춘 까닭) |
| kept / rebuilt / wrong / failed | autodE가 원하는 형을 줌 / 다른 형이 나와 다시 만듦 / 접근 방향이 다름 / 구조를 얻지 못함. 뒤의 둘은 예측하지 않는다 |

## 3. 방법

- D1XALL과 같은 코드와 같은 설정이다. 전이상태는 `analysis/deploy/g2_deploy.py`(autodE 1.4.5(Young 2021), GFN2-xTB(Bannwarth 2019), ALPB 물)로 반응당 한 번 찾는다. 다른 E/Z 형은 `ez_build.py`로 다시 만들고, 접근 방향이 목록과 다른 행은 쓰지 않는다. 토큰과 게이트도 같다.
- E/Z 형과 접근 방향은 기준 D1 반응에서 읽는다. H,Y 기준만으로는 나이트론과 일라이드의 형을 알 수 없어 그런 칸은 목록에 넣지 않았다.

## 4. 단계 0–2 — 점검, commit, 준비

**단계 0 (점검)**

1. `git fetch origin d1x && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor 2f1de67 HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 46). **이 지시서의 결정 번호는 D-(N+1)이다.** 표에 "D1XREST"가 이미 있으면 STOP.
3. `$A`나 `analysis/d1x/tfr`가 이미 있으면 STOP.
4. `ls analysis/d1x/tfa/results/{pool,pool_rest,rows_all,sums_all}.csv.gz $ALL/queue >/dev/null`이 실패하면 STOP(D1XALL의 준비 잡이 남긴 파일이다).
5. `cat $ALL/ctl/STOP 2>/dev/null`에 줄이 있으면 D1XALL이 멈춘 것이다. 그 내용을 사용자에게 보고하고 STOP.

**단계 1 (commit)**

1. 이 파일을 `docs/specs/D1XREST.md`로 둔다. 11절의 파일은 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 7줄 모두 OK가 아니면 STOP.

```bash
mkdir -p analysis/d1x/tfr/jobs
awk -v q='````' '/^### `analysis\/d1x\/tfr\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XREST.md
sha256sum -c analysis/d1x/tfr/SHA256SUMS
```

2. 9절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XREST 1: D-<n>, rules and code (before any structure)` → push. `git show --stat HEAD`에 `analysis/d1x/tfa/`의 파일이 있으면 STOP.

**단계 2 (준비 잡, 약 5분)**

1. `mkdir -p $A/logs && sbatch -p cpu1,cpu2 analysis/d1x/tfr/jobs/prep.slurm`
2. 로그 `$A/logs/d1rest_prep_*.out`에 아래가 모두 있어야 한다. 아니면 STOP.
   - `code and rules ok`가 두 번(이 계산의 파일, 그다음 D1XALL의 파일)
   - `refs {(4, 'XH'): 3828, (5, 'XH+HY'): 26547, (6, 'HY'): 17, (6, 'XH'): 10984, (7, 'HY'): 981, (7, 'XH'): 8347}`로 시작하는 줄
   - `cells 50704 | transition states 101408 | by layer {4: 7656, 5: 53094, 6: 22002, 7: 18656} | blocks 27 | chunks 510`
   - `prep ok 101408 rows in 27 blocks | pieces left to D1XTF: 0`, 마지막 줄 `PREP OK`
3. commit `D1XREST 2: the list of 101,408 transition states` → push. 넣을 것은 `tfr/results/`의 `rows_rest.csv.gz`, `count_rest.csv`다.

`… is not the registered list`로 멈추면 목록이 클러스터 밖에서 만든 것과 다르다는 뜻이다. 목록이나 sha256을 고치지 말고 STOP.

## 5. 단계 3 — 제출

```bash
mkdir -p $A/ctl && echo 8 > $A/ctl/W_RUN
sbatch -p cpu1,cpu2 analysis/d1x/tfr/jobs/wait.slurm
```

- **기다리는 잡 하나만 낸다.** D1XALL의 마지막 chunk가 일꾼에게 넘어가면 첫 일꾼을 내고, 그 일꾼이 `W_RUN`개까지 스스로 늘린다. 세션이나 상주 프로세스가 필요 없다.
- 로그 `$A/logs/d1rest_wait_*.out`에 `D1XALL: … of 474 chunks taken`과 `WAIT END submitted …`가 있는지 한 번만 본다. 아직 대기 중이면 기다리지 않는다.
- 사용자에게 아래 표를 알리고 **세션을 끝낸다.** 기다리거나 되풀이해 조회하지 않는다.
- 계산이 도는 동안 `$WT`에서 브랜치를 바꾸거나 `analysis/d1x/tfa/`, `analysis/d1x/tfr/`의 등록된 파일을 고치지 않는다. 다른 commit은 해도 된다.

| 하고 싶은 것 | 명령 |
|---|---|
| D1XALL을 기다리지 않고 바로 시작하기 | `touch $A/ctl/GO`, 그리고 `sbatch -p cpu1,cpu2 --exclude=n116 analysis/d1x/tfr/jobs/work.slurm`. 자리는 D1XALL과 나눠 쓰므로 두 `W_RUN`의 합을 8로 맞춘다 |
| 얼마나 됐는지 보기 | `cat $A/progress.txt` (시작한 뒤에 생긴다) |
| 다른 잡에 자리 내주기, 다시 늘리기 | `echo 4 > $A/ctl/W_RUN`, `echo 8 > $A/ctl/W_RUN` |
| 모두 멈추기 | `touch $A/ctl/HOLD`. 일꾼은 맡은 chunk까지만 하고, 기다리는 잡은 다음 차례에 끝난다 |
| 다시 시작하기 | `rm $A/ctl/HOLD`, 그리고 위의 `sbatch … wait.slurm` 한 줄 |

## 6. 단계 4 — 확인과 보고

**세션이 할 일 (사용자가 물었거나 이어서 하라고 했을 때)**

1. `cat $A/progress.txt; cat $A/ctl/STOP 2>/dev/null; squeue -u $USER -n d1rest,d1rest_wait`.
2. **`STOP`이 있으면** 그 줄과 가리키는 로그(`$A/b??/run/logs/rxn/<행>.log`)를 읽고 무엇이 어긋났는지 보고한다. 고친 뒤에는 `rm $A/ctl/STOP`(노드 때문이었으면 `rm $A/ctl/bad_nodes/*`도) 하고 5절의 `sbatch` 한 줄을 낸다. 등록된 파일을 고쳐야 하면 사용자에게 먼저 묻는다.
3. **기다리는 잡도 일꾼도 없고 `STOP`도 `HOLD`도 없는데 chunk가 남았으면**(클러스터 점검 등) 5절의 `sbatch` 한 줄을 다시 낸다.
4. **모두 끝났으면**(`$A/queue/done/final`이 있음) `tfr/results/REPORT_D1XREST.md`(한국어, 표 위주, 한 쪽)를 쓴다. 묶음과 골격 조합마다 kept, rebuilt, wrong, failed 수(`forms_all.csv.gz`), 두 방향이 모두 있는 칸 수, 토큰 수(`tokens_all.csv.gz`), 토큰 단계가 `FAILED`인 block, 실제 core-h와 날짜(`sacct`). commit `D1XREST 3: xTB structures and tokens` → push. 넣을 것은 `tfr/results/`의 `forms_all.csv.gz`, `tokens_all.csv.gz`, 보고서다. **여기서 멈춘다.** `$A`는 지우지 않는다.

## 7. 시험한 것과 처음 돌리는 것

| 시험한 것 (클러스터 밖) | 클러스터에서 처음 도는 것 |
|---|---|
| 목록 만들기 전체를 실제 매니페스트와 D1XALL의 목록으로 돌림. numpy 1.26.4 / pandas 2.3.3과 numpy 2.5.5 / pandas 3.1.2에서 목록이 같다. 모든 칸이 두 방향을 하나씩 갖고, D1XALL과 겹치는 행이 없다 | 이 묶음들의 계산. 방법은 D1XALL과 같지만 고리 없는 치환기의 비중이 크다 |
| 잡 파일을 가짜 Slurm에서 160행으로 돌림(반응과 토큰 단계는 흉내). 정상, D1XALL이 끝날 때까지 기다렸다가 시작, 시간 초과로 이어받기, 흔적 없이 죽은 일꾼, 모두 실패하면 STOP | 실제 Slurm에서 `--begin=now+6hours`로 이어지는 기다리는 잡 |
| 11절의 파일을 4절의 명령으로 꺼내 sha256이 맞는지 확인 | 디스크: 일꾼이 12시간마다 전체 사용량을 재서 275 GiB를 넘으면 STOP |

## 8. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `2f1de67`의 후손이 아님, 마지막 결정 번호 < 46, "D1XREST"가 이미 있음, `$A`나 `analysis/d1x/tfr`가 이미 있음, D1XALL의 준비 파일이 없음, D1XALL이 STOP 상태 |
| 1 | 11절 파일의 sha256 불일치, commit에 `analysis/d1x/tfa/`의 파일이 들어감 |
| 2 | `prep.slurm`이 `PREP OK`로 끝나지 않음 |
| 도는 중 (프로그램이 `$A/ctl/STOP`에 적고 새 일을 멈춤) | chunk 하나에서 세 번 뒤에도 20 % 넘게 결과가 없음, 노드 4개가 오류를 냄, 같은 일을 12번 맡아도 안 끝남, 토큰 단계가 block 2개에서 실패, 사용량 275 GiB 초과 |
| 언제든 | 목록·규칙·방법을 바꾸고 싶어짐, 실패한 행을 다른 전이상태로 채우고 싶어짐, 기존 파일을 고쳐야 함, 사용자의 다른 잡을 건드려야 함, force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 9. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 결정(2026-12-27 10:25 KST): 채운 표를 데이터셋으로도 내므로 한 방법으로 일관되게 채운다. 고리 유무에 대한 결론은 표를 다 채운 뒤에 분석한다. 실행 지시서 `docs/specs/D1XREST.md`(D1XALL 다음). | (1) **목록(구조를 만들기 전 고정).** 50,704칸, 전이상태 101,408개(seed 20261227). 묶음 4 = DFT로 확인한 골격 조합 10개의 두 아릴 칸 가운데 D1 기준이 하나뿐인 3,828칸, 5 = D1XALL이 더하기로 채운 26,547칸의 같은 전이상태, 6과 7 = 기준이 하나뿐인 나머지 20,329칸(양쪽에 고리 11,001, 그 밖 9,328). D1XALL과 합쳐 97,931칸을 모델 하나로 채운다. 더하기 값은 비교용 열로 남긴다. (2) **기준.** 두 방향이 같은 종류의 기준을 쓰고 X,H를 먼저 쓴다. (3) **방법.** D1XALL의 프로그램을 고치지 않고 불러 쓴다. 보충하지 않는다. (4) **순서.** D1XALL의 마지막 chunk가 나간 뒤 시작한다. (5) **범위.** 구조와 토큰까지. 예측은 모델이 확정된 뒤 따로 하고, 모든 칸의 예측을 확정된 모델 하나에서 낸다. |

## 10. 참고문헌 (DOI는 OpenAlex에서 확인)

- Young, T. A., Silcock, J. J., Sterling, A. J. & Duarte, F. autodE: automated calculation of reaction energy profiles—application to organic and organometallic reactions. *Angew. Chem. Int. Ed.* (2021). https://doi.org/10.1002/anie.202011941
- Bannwarth, C., Ehlert, S. & Grimme, S. GFN2-xTB—an accurate and broadly parametrized self-consistent tight-binding quantum chemical method with multipole electrostatics and density-dependent dispersion contributions. *J. Chem. Theory Comput.* (2019). https://doi.org/10.1021/acs.jctc.8b01176

## 11. 파일 (4절의 명령으로 꺼낸다)

### `analysis/d1x/tfr/SHA256SUMS`

````text
f121aa27eec103c02809ee20595b5be4ea78f56d3961ef982f49a1ffd55a9aca  analysis/d1x/tfr/rules_rest.json
c1d4d72215402ee998809674ff4da7215b51116ff098bfe49addb1350ae56d3f  analysis/d1x/tfr/rest_list.py
efde9d8b3ff71c0e7df9df14a36a6ab9b80b20a8a5edf2cf4ba9be62bed34ace  analysis/d1x/tfr/rest_run.py
cc42af3dd1a5a125668894d3d60d1d19cfc683ade4fb68c358a5d1b2a4b6757a  analysis/d1x/tfr/jobs/env_rest.sh
8d5c149affabb2e3895868ff25d26fcfdbd07eac22f0294839a788bc0d0298bc  analysis/d1x/tfr/jobs/prep.slurm
f07cd4e4c44446d4a8e9af3b14554802431a705dcdba88d1e6884e6b115d08e8  analysis/d1x/tfr/jobs/wait.slurm
72ac5a1939736fef53d65c30c9122f186a24aefa3022f03605102f24546e7ea1  analysis/d1x/tfr/jobs/work.slurm
````

### `analysis/d1x/tfr/rules_rest.json`

````json
{
 "spec": "docs/specs/D1XREST.md",
 "seed": 20261227,
 "block_rows": 4000,
 "chunk_rows": 200,
 "n_rows": 101408,
 "n_cells": 50704,
 "n_blocks": 27,
 "n_chunks": 510,
 "rows_sha256": "eb201665c6f5f17a91c462af1049048967e4a1618e95148857bd338768e3cf8e"
}
````

### `analysis/d1x/tfr/rest_list.py`

````python
#!/usr/bin/env python3
"""rest_list.py - D1XREST: the cells that D1XALL leaves without a structure, so that one model fills the whole table.

    python rest_list.py          # -> results/rows_rest.csv.gz, count_rest.csv (needs tfa/results of the D1XALL prep job)

One near and one far transition state per cell, as in D1XALL.
  layer 4  two-aryl cells of the ten checked combinations with only one of the two references (X,H) and (H,Y)
  layer 5  the cells that D1XALL filled with the sum of the D1 effects (a ring-free substituent bound directly): the very two
           transition states whose sum is in tfa/results/sums_all.csv.gz, so sum and model can be compared cell by cell
  layer 6  other cells with only one reference, a ring in both substituents
  layer 7  the same with a ring-free direct substituent
A cell with one reference has the same kind in both directions: (X,H) where it can, else (H,Y). refs = XH+HY, XH or HY.
Left out: no reference of one kind in both directions; references on different approach sides; an E/Z form that no reference
gives ((H,Y) alone with a nitrone or an ylide, whose form is that of the substituted dipole). No label is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfr
sys.path.insert(0, str(HERE.parent / "tfa"))
import all_list as A  # noqa: E402                           the registered list of D1XALL, unchanged
import tf_list as L  # noqa: E402

RES, RULES = HERE / "results", HERE / "rules_rest.json"


def table():
    """all 473,600 transition states of the table with their references"""
    I = pd.read_csv(L.D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    P = pd.concat([A.read("pool.csv.gz"), A.read("pool_rest.csv.gz")], ignore_index=True)
    if len(P) != len(I) or set(P.job_id) != set(I.index):
        L.stop("pool.csv.gz and pool_rest.csv.gz are not the whole table")
    for c in ("R1", "R2", "attach_R1", "attach_R2"):
        P[c] = I[c].loc[P.job_id].to_numpy()
    ring = [P[f"attach_{r}"].isin(L.ARYL) | P[r].isin(A.RING) for r in ("R1", "R2")]
    aryl = P.attach_R1.isin(L.ARYL) & P.attach_R2.isin(L.ARYL)
    return P.assign(rings=ring[0] & ring[1], ten=aryl & P.core.isin(L.CORES), bent=P.core.str.split("/").str[0].isin(L.BENT))


def with_one(P, kind):
    """transition states that can be predicted from this kind of reference alone"""
    side = P.sides.str.replace("-", "").str.split("/").map(lambda v: len(set(v) - {""})) <= 1
    ok = (P[f"rxn_{kind}"] != "") & (P.approach != "unknown") & side
    return ok & ~P.bent if kind == "HY" else ok


def main():
    rule = json.loads(RULES.read_text())
    P, S, D = table(), A.read("sums_all.csv.gz"), A.read("rows_all.csv.gz")
    d = S[S.layer == "direct"].reset_index(drop=True)
    W = d.rename(columns=dict(job_near="job_id_near", job_far="job_id_far"))
    W["rank"] = W.groupby("core").cumcount() + 1           # the random order of the draw, kept by all_list.py
    sums = A.rows_of(W, P).assign(refs="XH+HY", layer=5)
    free = P[~P.cell_id.isin(set(S.cell_id))]
    both = free[(free.rxn_XH != "") & (free.rxn_HY != "")]
    free = free[~free.cell_id.isin(set(both.cell_id[both.groupby("cell_id").side.transform("nunique") == 2]))]      # two references that do not fit
    n0, got = free.cell_id.nunique(), []
    for kind in ("XH", "HY"):
        K = free.assign(clean=with_one(free, kind).astype(int))
        w = L.pairs(K, rule["seed"] + (5 if kind == "XH" else 6))
        got.append(A.rows_of(w, K).assign(refs=kind))
        free = free[~free.cell_id.isin(set(w.cell_id))]
    one = pd.concat(got, ignore_index=True)
    q = P.set_index("job_id").loc[one.job_id]
    one["layer"] = np.where(q.ten, 4, np.where(q.rings, 6, 7))
    part = [one[one.layer == 4], sums, one[one.layer == 6], one[one.layer == 7]]
    R, b = [], 0
    for T in part:
        T = T.sort_values(["rank", "core", "cell_id"], kind="stable")
        R.append(T.assign(block=b + np.arange(len(T)) // rule["block_rows"]))
        b = int(R[-1].block.max()) + 1
    R = pd.concat(R, ignore_index=True)
    i = R.groupby("block").cumcount() // rule["chunk_rows"]
    R["chunk"] = (R.block.astype(str) + "-" + i.astype(str)).factorize()[0]
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or set(R.job_id) & set(D.job_id) or (g.size() != 2).any() or (g.side.nunique() != 2).any() or (g[["form", "refs", "chunk"]].nunique() != 1).any().any():
        L.stop("a row twice or already in D1XALL, a cell without both directions, in two forms, with two kinds of reference or in two chunks")
    for k in ("XH", "HY"):
        if (R[f"rxn_{k}"][R.refs.str.contains(k)] == "").any():
            L.stop("a missing reference")
    RES.mkdir(exist_ok=True)
    A.write_gz(RES / "rows_rest.csv.gz", R)
    C = R.groupby(["layer", "core"]).cell_id.nunique().unstack(0, fill_value=0)
    C.to_csv(RES / "count_rest.csv", lineterminator="\n")
    print(C.to_string())
    print("refs", R.drop_duplicates("cell_id").groupby(["layer", "refs"]).size().to_dict(), "| cells without two references that stay empty", n0 - one.cell_id.nunique())
    print("cells", g.ngroups, "| transition states", len(R), "| by layer", R.layer.value_counts().sort_index().to_dict(), "| blocks", R.block.max() + 1, "| chunks", R.chunk.max() + 1)


if __name__ == "__main__":
    main()
````

### `analysis/d1x/tfr/rest_run.py`

````python
#!/usr/bin/env python3
"""rest_run.py - D1XREST (docs/specs/D1XREST.md): tfa/all_run.py (D1XALL), unchanged, on the list results/rows_rest.csv.gz.

    python rest_run.py <command of all_run.py>
    python rest_run.py turn      # reactot: "go" when D1XALL has taken its last chunk or $TFR/ctl/GO exists, else "not yet"

Only the list, the rules, the folders, the names of the layers and the check of the registered files differ. D1XALL_SCRATCH is the
scratch folder of this calculation (jobs/env_rest.sh); the queue of D1XALL is read by turn and never written.
"""
from __future__ import annotations

import gzip
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfr
sys.path.insert(0, str(HERE.parent / "tfa"))
import all_run as X  # noqa: E402

if "D1XALL_SCRATCH" not in os.environ or X.A.name != "tfr":
    raise SystemExit("STOP: D1XALL_SCRATCH must be the tfr folder (jobs/env_rest.sh)")
X.HERE, X.RES, X.RULES = HERE, HERE / "results", HERE / "rules_rest.json"
ALL = Path(os.environ.get("D1XALL_FIRST", "/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa"))
LIST = "rows_rest.csv.gz"
NAME = {4: "ten combinations, one ref.", 5: "sum cells of D1XALL", 6: "one reference, two rings", 7: "one reference, other cells"}
_read, _open, _check = pd.read_csv, gzip.open, X.cmd_check


def own(path):
    """all_run.py asks for rows_all.csv.gz in its results folder: here that is the list of this calculation"""
    return X.RES / LIST if isinstance(path, Path) and path == X.RES / "rows_all.csv.gz" else path


pd.read_csv = lambda path, *a, **k: _read(own(path), *a, **k)
gzip.open = lambda path, *a, **k: _open(own(path), *a, **k)


def cmd_check():
    _check()                                              # files of tfr
    X.HERE = HERE.parent / "tfa"                          # and the program of D1XALL that runs here
    _check()
    X.HERE = HERE


def cmd_progress():
    W, done = X.rows(), X.Q / "done"
    S = [_read(p, dtype=str, keep_default_na=False) for b in sorted(set(W.block)) for p in X.blk(b).glob("status_*.csv")]
    T = pd.concat(S) if S else W.iloc[:0].assign(result="")
    good = T.result.isin(["kept", "rebuilt"])
    T["both"] = T.cell_id.map(T[good].groupby("cell_id").size()).fillna(0) == 2
    out = [f"{time.strftime('%F %T')}  W_RUN {X.text(X.CTL / 'W_RUN') or 8}  HOLD {(X.CTL / 'HOLD').exists()}  STOP {X.text(X.CTL / 'STOP') or 'no'}  disk {X.text(X.CTL / 'disk.txt')}"]
    for k, g in W.groupby("layer"):
        t = T[T.layer.astype(int) == k]
        out.append(f"layer {k} {NAME[k]:28s} cells {g.cell_id.nunique():6d} | calculated {t.cell_id.nunique():6d} | both directions usable "
                   f"{t[t.both].cell_id.nunique():6d} | failed or wrong rows {int((~t.result.isin(['kept', 'rebuilt'])).sum())}")
    when = sorted(p.stat().st_mtime for p in done.glob("chunk-*"))
    left, late = W.chunk.nunique() - len(when), [t for t in when if t > time.time() - 3 * 86400]
    out.append(f"chunks open {left} of {W.chunk.nunique()} | token blocks done {len(list(done.glob('tokens-*')))} of {W.block.nunique()}")
    if len(late) > 3 and left:
        rate = (len(late) - 1) / max((time.time() - late[0]) / 86400, 1e-6)
        out.append(f"at the speed of the last three days ({rate:.1f} chunks a day) {left / rate:.0f} more days")
    (X.A / "progress.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def cmd_turn():
    """D1XALL comes first: go when every chunk of it is done or in the hands of a worker"""
    if (X.CTL / "GO").exists():
        print("go")
        return
    q = ALL / "queue"
    n = _read(HERE.parent / "tfa" / "results" / "rows_all.csv.gz", usecols=["chunk"]).chunk.nunique()
    taken = {p.name.rsplit(".g", 1)[0] for p in (q / "claims").glob("chunk-*") if not (p / "back").is_file()} | {p.name for p in (q / "done").glob("chunk-*")}
    print(f"D1XALL: {len(taken)} of {n} chunks taken")
    print("go" if len(taken) >= n else "not yet")


X.cmd_progress = cmd_progress                             # cmd_final calls it


if __name__ == "__main__":
    CMD = {k[4:]: v for k, v in [*vars(X).items(), *globals().items()] if re.match(r"cmd_[a-z]+$", k)}
    a = sys.argv[1:]
    if not a or a[0] not in CMD:
        raise SystemExit(__doc__)
    CMD[a[0]](*map(int, a[1:]))
````

### `analysis/d1x/tfr/jobs/env_rest.sh`

````bash
# analysis/d1x/tfr/jobs/env_rest.sh - sourced by the D1XREST jobs: tfa/jobs/env_all.sh with the paths of this calculation
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
export D1XALL_SCRATCH=${D1XREST_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr} PYTHONDONTWRITEBYTECODE=1
SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez; A=$D1XALL_SCRATCH; P=$WT/analysis/d1x/tfr; T0=$(date +%s); NC=${SLURM_CPUS_PER_TASK:-4}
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

### `analysis/d1x/tfr/jobs/prep.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rest_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/prep.slurm - docs/specs/D1XREST.md 4: the list and the folders of its blocks
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
step rx rest_run.py check
for f in pool pool_rest; do      # left there by the prep job of D1XALL, not in git
    [ -s "$WT/analysis/d1x/tfa/results/$f.csv.gz" ] || { echo "STOP: tfa/results/$f.csv.gz is missing"; exit 3; }
done
step rx rest_list.py
step rx rest_run.py prep
echo "PREP OK $(date)"
````

### `analysis/d1x/tfr/jobs/wait.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rest_wait
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/wait.slurm - docs/specs/D1XREST.md 5: looks every 6 hours whether D1XALL has given out its last chunk (one core,
# under a minute), then submits the first worker and is gone. $A/ctl/GO = start now, $A/ctl/HOLD = stop looking.
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
step rx rest_run.py check
[ -e "$A/ctl/HOLD" ] && { echo "WAIT END HOLD"; exit 0; }
say=$(rx rest_run.py turn) || { echo "$say"; echo "STOP: turn"; exit 3; }
echo "$say"
if [ "$(tail -1 <<< "$say")" = go ]; then job=(--exclude=n116 "$P/jobs/work.slurm"); else job=(--begin=now+6hours "$P/jobs/wait.slurm"); fi
for k in 1 2 3 4 5; do
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="${SBATCH_PATH:-/usr/bin:/bin}" LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 "${job[@]}" 2>&1) \
        && { echo "WAIT END submitted ${job[-1]##*/} $out"; exit 0; }
    echo "not submitted: $out"; sleep "${NAP:-60}"
done
echo "STOP: nothing submitted"; exit 3
````

### `analysis/d1x/tfr/jobs/work.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rest
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/work.slurm - docs/specs/D1XREST.md 5: one worker, the same program as tfa/jobs/work.slurm (D1XALL) on the list
# of this calculation. $A/ctl: W_RUN, NC, HOLD, STOP as there.
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
CAP=${CAP:-19}; EXCL=n116; ID=${SLURM_JOB_ID:?}; LAST=${LAST:-42}
num() { local v; v=$(tr -dc 0-9 < "$A/ctl/$1" 2>/dev/null); echo "${v:-$2}"; }
top_up() {   # $1 = 1 when this worker is about to end
    local want open n all nc x out k
    [ -e "$A/ctl/STOP" ] || [ -e "$A/ctl/HOLD" ] && return
    want=$(num W_RUN 8); nc=$(num NC 24); open=$(rx rest_run.py open | tail -1)
    [[ "$open" =~ ^[0-9]+$ ]] || return
    [ "$want" -le "$open" ] || want=$open
    x=$( (echo $EXCL; ls "$A/ctl/bad_nodes") | paste -sd,)
    for k in 1 2 3 4 5 6 7 8 9 10; do
        n=$(squeue -h -u "$USER" -n d1rest -o %A) && all=$(squeue -h -u "$USER" -r -o %A) || { echo "squeue failed"; return; }
        n=$(($(wc -w <<< "$n") - $1)); all=$(wc -w <<< "$all")
        [ "$n" -lt "$want" ] && [ "$all" -lt "$CAP" ] || return
        out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="${SBATCH_PATH:-/usr/bin:/bin}" LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 \
              --cpus-per-task="$nc" --mem="$((nc * 4))G" --exclude="$x" "$P/jobs/work.slurm" 2>&1) || { echo "not submitted: $out"; sleep "${NAP:-60}"; continue; }
        echo "worker $out submitted ($((n + 1)) of $want), without $x"
    done
}
one_chunk() {   # $1 chunk, $2 block
    use_block "$2"
    step rx rest_run.py ids "$1"
    try d1 "$WT/analysis/deploy/g2_deploy.py" pool "$B/ids_$1.csv" $((NC / 4)) 4 $M
    step rx rest_run.py scan "$1"
    try d1 "$WT/analysis/d1x/ez/ez_build.py" pool $((NC / 4)) 4 --todo "$B/todo_$1.csv" --donors "$SE/donors.csv" $M
    try rx rest_run.py status "$1"
}
tokens() {      # $1 block; every stage keeps what it has finished
    use_block "$1"
    [ -e "$B/PACKED" ] && { try rx rest_run.py pack "$1"; return; }
    try rx rest_run.py collect "$1" && try d1 "$WT/analysis/d1x/g2/m_x.py" run \
        && try ft d1all_F ../deploy/feat_lf.py slice 0 1 ::: ../deploy/feat_lf.py merge || return
    try ft d1all_T ../deploy/tokens_lf.py atoms 0 1 ::: ../deploy/tokens_lf.py gate ::: ../deploy/tokens_lf.py tokens    # judged by gate
    try rx rest_run.py gate "$1" && try rx rest_run.py pack "$1"
}
step rx rest_run.py check
top_up 0
while [ $(($(date +%s) - T0)) -lt $((LAST * 3600)) ]; do
    rank=$(squeue -h -u "$USER" -n d1rest -t R -o %A | sort -n | grep -n "^$ID\$" | cut -d: -f1)
    [ "${rank:-1}" -le "$(num W_RUN 8)" ] || { echo "WORK END more workers than W_RUN $(date)"; exit 0; }
    said=$(rx rest_run.py claim) || { echo "$said"; echo "claim failed"; exit 3; }
    said=$(tail -1 <<< "$said"); echo "== next: $said $(date '+%F %T')"
    read -r what n b <<< "$said"
    case $what in
        chunk)  one_chunk "$n" "$b"; rc=$?
                [ $rc -eq 5 ] && { echo "WORK END this node gives errors $(date)"; top_up 1; exit 0; }
                [ $rc -eq 0 ] || { echo "STOP: rc $rc: chunk $n"; exit 3; } ;;
        tokens) tokens "$n"; rx rest_run.py tokened "$n" $? ;;
        final)  rx rest_run.py final ;;
        wait)   echo "WORK END the rest is in the hands of other workers $(date)"; exit 0 ;;
        *)      echo "WORK END $said $(date)"; exit 0 ;;
    esac
    rx rest_run.py progress > /dev/null
    top_up 0
done
top_up 1
echo "WORK END, time is up $(date)"
````

