# D1XRC — 실험 비율이 있는 반응 3개를 라벨과 같은 방법으로 계산하기 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XEZ의 마지막 commit `2514ff6` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XRC.md`로 commit한다.
**새 코드와 결과:** `analysis/d1x/rc/`, `analysis/d1x/rc/results/`
**scratch:** `$X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc` (새로 만든다)
**읽기만 하는 것 (수정·삭제 금지):** D1X v1과 v2의 scratch(`/gpfs/tmp_cpu2/yeseo1ee/d1x`, `/gpfs/tmp_cpu2/yeseo1ee/d1x_v2`)와 결과 폴더(`DECISIONS.md`에 한 행을 더하는 것만 예외), `analysis/d1x/`의 기존 코드, D1 실행 트리와 환경 `/gpfs/tmp_cpu2/yeseo1ee/d1`.
**순서:** 단계 0 점검 → 1 결정·스크립트 commit → 2 준비 잡·등록 commit(**제출 전**) → 3 제출(세션 종료) → 4 판정·보고 commit → **멈춤**

> **사용자 결정 (2026-12-25 23:42 KST):** 표를 모델로 채우기 전에, 실험 비율이 알려진 반응 3개를 먼저 계산한다. 결과를 보고 채울 계열을 사용자가 정한다.
> **Claude가 정한 값 (사용자 확인 전):** 판정 기준 2.18과 1.74 kcal/mol, 보고만 하는 세 계산(자유 에너지, 실험 용매, D3 항).

- 8절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 계산은 모두 `sbatch`(`--time=48:00:00`)로 한다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고 python은 돌리지 않는다. 상주 프로세스는 두지 않는다. MaxJobs 10, MaxSubmit 20이다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- **문제.** D1 합은 치환기를 한쪽씩 바꾼 효과를 더한 장벽이다. 우리 DFT 라벨에서는 아릴 두 개가 가까운 쪽의 장벽이 이 합보다 더 낮았고, 그 정도가 먼 쪽보다 4.36 kcal/mol 컸다(`analysis/d1x/ez/results/H1_clean.json`의 `primary_clean`, 95 % 구간 3.39–5.46). 그런데 촉매 없이 잰 실험 비율은 우리 DFT가 아니라 D1 합에 가깝다.
- **할 일.** 실험 비율이 있는 반응 3개를 두 방향 모두, 라벨과 같은 방법으로 계산한다. 전이상태 6개다. 우리 DFT가 실험 비율을 맞히는지 본다.

아래 값은 모두 "가까운 쪽 − 먼 쪽"의 장벽 차이(kcal/mol)다. 음수면 가까운 쪽 생성물이 많다.

| | 반응 | 가까운 쪽 / 먼 쪽 행 | 실험 비율 (가까운 쪽 : 먼 쪽) | 실험 차이 | D1 합 | 합 + 라벨에서 본 차이 |
|---|---|---|---|---|---|---|
| R1 | 페닐 아자이드 + 페닐아세틸렌 | TX104832 (1,5) / TX104831 (1,4) | 59 : 41, 톨루엔 110 °C | −0.28 | −0.14 | −4.50 |
| R2 | 4-나이트로페닐 아자이드 + 4-메틸페닐아세틸렌 | TX107580 (1,5) / TX107579 (1,4) | 72 : 28, 톨루엔 110 °C | −0.72 | −0.51 | −4.87 |
| R3 | 4-클로로벤조나이트릴 옥사이드 + 페닐아세틸렌 | TX042751 (3,4) / TX042752 (3,5) | 먼 쪽만 나옴, 1,2-다이클로로에테인 실온 | +1.74 이상 | +3.80 | −0.56 |

- R1과 R2의 비율은 Ben El Ayouchia 등(2018)의 표 1(반응 혼합물의 ¹H NMR), R3은 Grecian과 Fokin(2008)의 촉매 없는 대조 실험이다. 두 논문은 검색으로 찾은 본문 구절을 읽었고 전문은 아직 읽지 않았다. 논문에 인용하기 전에 전문을 읽는다.
- 실험 차이 = −RT ln(가까운 쪽 / 먼 쪽). R1은 −0.001987 × 383.15 × ln(59 / 41) = −0.28이다. R3은 가까운 쪽이 검출되지 않았으므로 5 % 미만으로 놓았다: 0.001987 × 298.15 × ln(95 / 5) = 1.74.
- 세 반응에서 (X,H)와 (H,H)의 기준 반응은 두 방향이 같다. 그래서 D1 합의 차이는 E(H,Y)의 두 방향 차이와 같다. R3은 14.91 − 11.11 = +3.80이다.
- **예상.** 같은 골격에서 이미 계산한 비슷한 크기의 행이 17.6, 26.5, 30.8 core-h였다. 6개에 약 150 core-h, 하나에 2–6시간이고, 6개를 함께 돌리면 대기를 빼고 하루 안에 끝난다.
- **하지 않는 것.** 모델 학습과 예측, 표 채우기, 반응 추가, 실패한 행을 다른 반응으로 채우기. 이 6개는 학습 라벨로 쓰지 않는다.

## 2. 이름과 경로

모든 명령은 아래를 먼저 실행한 셸에서 낸다. 두 변수가 빠지면 `rc_run.py`가 멈춘다.

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/rc/results
cd $WT
```

| 이름 | 뜻 |
|---|---|
| 가까운 쪽 / 먼 쪽 | 생성물에서 두 아릴 고리를 잇는 최단 결합 수가 3이면 가까운 쪽, 4면 먼 쪽(세 반응 모두 골격 C) |
| `rc/rows_rc.csv` | 전이상태 6개의 목록, 기준 반응, 실험 비율과 출처 |
| worker | D1의 `nurion/worker.pbs` 잡(이름 `d1rcw`). 반응 하나를 8코어로 계산한다 |

## 3. 방법

- **라벨과 같은 것.** 전이상태는 autodE 1.4.5(Young 2021)로 반응당 한 번 찾는다. 이론 수준, 키워드, 입체 확인, 기준 구조, 단일점, 게이트, 인프라 재실행 1회 규칙은 D1XV2와 같다(`docs/specs/D1XV2.md` 3절). 실행 파일의 sha256이 v1 등록값과 같은지 `rc_run.py prereg`가 검사한다. 수집(`collect.py`)과 기준 구조 통일(`refs_cr.py`)도 기존 코드를 고치지 않고 쓴다.
- **재는 값.** 차이 = E(가까운 쪽 전이상태) − E(먼 쪽 전이상태). B3LYP-D3(BJ)/def2-TZVP, SMD(water) 전자 에너지다. 두 방향의 반응물이 같으므로 반응물 에너지는 지워진다.
- **채널은 셋만 쓴다.** strain, inter, solv와 그 합인 장벽이다.
- **보고만 하는 것 (판정에 쓰지 않음).** 어긋났을 때 까닭을 좁히려고 함께 잰다.

| 값 | 어떻게 |
|---|---|
| 실험 온도의 자유 에너지 차이 | 전이상태의 autodE 열 보정값을 더한다. 25 °C의 엔탈피와 엔트로피가 110 °C에서도 같다고 놓은 어림값이다 |
| 실험 용매에서의 차이 | 같은 구조에서 용매만 톨루엔(R1, R2) 또는 1,2-다이클로로에테인(R3)으로 바꾼 단일점 6개. 판정이 나온 뒤 `post.slurm`이 이어서 돌린다 |
| D3 항의 몫 | 위 단일점 출력의 분산 보정값 차이. 구조는 그대로 둔다 |

## 4. 단계 0–2 — 점검, commit, 준비와 등록

**단계 0 (점검)**

1. `git fetch origin d1x d1-dataset && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor 2514ff6 HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 44). **이 지시서의 결정 번호는 D-(N+1)이다.** 표에 "D1XRC"가 이미 있으면 STOP.
3. `$X`나 `analysis/d1x/rc`가 이미 있으면 STOP.
4. `squeue -u $USER -r`로 다른 잡의 수를 센다. 12개를 넘으면(제출 잡 1개, worker 6개, 후속 잡 1개를 낼 자리가 없으면) STOP.

**단계 1 (commit)**

1. 이 파일을 `docs/specs/D1XRC.md`로 둔다. 11절의 파일은 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 6줄 모두 OK가 아니면 STOP.

```bash
mkdir -p analysis/d1x/rc/jobs
awk -v q='````' '/^### `analysis\/d1x\/rc\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XRC.md
sha256sum -c analysis/d1x/rc/SHA256SUMS
```

2. 9절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XRC 1: D-<n>, 6 transition states with measured ratios and scripts (before any submission)` → push.

**단계 2 (준비 잡과 등록)**

1. `mkdir -p $X/logs && sbatch -p cpu1,cpu2 analysis/d1x/rc/jobs/prep.slurm`
2. 잡이 끝나면 로그 `$X/logs/d1rc_prep_*.out`를 본다. 아래가 모두 있어야 한다. 아니면 STOP.
   - `SETUP OK`(엔진·패키지 버전, 데이터셋 sha256, 사용량 270 GiB 이하, 경로 수정 밖의 차이 없음)
   - `checks` 5개가 모두 true, `first_submit` 6, `n_d`가 아자이드 4, 나이트릴 옥사이드 2
   - 1절 표와 같은 실험 차이와 D1 합, `PREREG OK`, 마지막 줄 `PREP OK`
3. commit `D1XRC 2: registration before any submission` → push. 넣을 것은 `analysis/d1x/rc/results/` 전부다(`interior_manifest.csv.gz`는 v1 파일을 가리키는 링크 그대로 넣는다).

**이 push가 끝나기 전에는 5절로 가지 않는다.** 제출 잡은 등록 파일이 HEAD에 있고 sha256이 모두 맞을 때만 worker를 낸다(아니면 exit 3). commit한 뒤에는 `prep.slurm`을 다시 내지 않는다.

## 5. 단계 3 — 제출

1. `sbatch -p cpu1,cpu2 analysis/d1x/rc/jobs/submit.slurm`
2. 로그 `$X/logs/d1rc_sub_*.out`에 `registration ok; tasks 6`, `worker rc 0 <번호>` 6줄, `SUBMIT OK round 1, workers 6, post <번호>`가 있는지 한 번 본다.
3. 사용자에게 "제출했고 하루 안에 판정까지 저절로 끝난다"고 알리고 **세션을 끝낸다.** 기다리거나 되풀이해 조회하지 않는다.

worker 6개가 모두 끝나면 `post.slurm`이 시작한다. 끝났다는 표시가 없는 행이 있으면(노드가 죽은 경우) 그 행만 다시 제출하고, 세 번 뒤에도 남으면 멈춘다. 계산이 도는 동안 `$WT`에서 브랜치를 바꾸거나 등록된 파일을 고치지 않는다.

## 6. 단계 4 — 판정과 보고

`post.slurm`이 차례로 한다: 등록 확인 → `collect.py agg` → `refs_cr.py run` → `collect.py final` → `rc_judge.py run`(판정, `VERDICT OK`) → 실험 용매 단일점 → `rc_judge.py extra`(보고만, `POST OK`).

**판정 규칙 (등록됨. 결과를 본 뒤 바꾸지 않는다)**

| 반응 | 맞힘 | 가까운 쪽을 너무 낮게 봄 | 그 밖 |
|---|---|---|---|
| R1 | 차이가 −0.28에서 2.18 안 (−2.46 ~ +1.90) | −2.46보다 낮음 | +1.90보다 높으면 "먼 쪽을 너무 낮게 봄" |
| R2 | 차이가 −0.72에서 2.18 안 (−2.90 ~ +1.46) | −2.90보다 낮음 | +1.46보다 높으면 "먼 쪽을 너무 낮게 봄" |
| R3 | 차이가 +1.74 이상 | 0 이하 | 0과 +1.74 사이면 "가름 못 함" |

- 2.18은 라벨에서 본 차이 4.36의 절반이다. DFT가 실험에서 이보다 크게 어긋나면, 4.36이라는 효과의 절반 넘게가 계산의 오차일 수 있다.
- 이 기준은 넉넉하다. 차이가 −2.4면 계산으로는 가까운 쪽이 96 %인데 실험은 59 %다. 그래서 판정 이름만 적지 않고 차이와 비율을 함께 적는다.
- 전이상태 하나라도 ok가 아니거나 D1의 두 표시(`flag_short_forming`, `flag_regio_ambiguous`)가 붙으면 그 반응은 "계산 실패"다.

**결론과 다음 (제안이다. 어느 계열을 채울지는 사용자가 정한다)**

| 전체 결론 | 조건 | 뜻 | 표 채우기 제안 |
|---|---|---|---|
| 세 반응 모두 맞힘 | 셋 다 "맞힘" | 우리 DFT가 실험 비율을 재현한다. 이 세 조합에는 4.36만큼 큰 효과가 없다 | 아자이드 + 알카인은 합이 이미 맞으므로 채우지 않는다. 나이트론 + 알켄은 채우되, 나이트론은 실험과 맞춰 보지 않았다고 적는다 |
| 가까운 쪽을 너무 낮게 보는 반응이 있음 | 하나라도 그 판정 | "합이 틀린다"는 결과가 그 계열에서는 계산의 오차일 수 있다 | 두 계열 모두 채우지 않는다. 나이트론은 실험 비율이 있는 반응으로 따로 확인하기 전에는 채우지 않는다. 주장도 다시 쓴다 |
| 정하지 못함 | 그 밖 | 계산 실패나 가름 못 함이 있다 | 까닭을 보고하고 사용자가 정한다 |

**나이트론 + 알켄은 이 세 반응으로 확인되지 않는다.** 어느 결론이 나와도 이 문장을 보고서에 적는다.

**세션이 할 일 (사용자가 끝났는지 물었거나 이어서 하라고 했을 때)**

1. `ls -t $X/logs/d1rc_post_*.out | head -1 | xargs tail -40`. 마지막 줄이 `POST OK`여야 한다. `NOT FINISHED`면 다시 제출된 것이니 `squeue`만 한 번 보고 알린다. 그 밖은 8절.
2. `results/C_report.json`의 `all_pass`가 true이고 `R_report.json`에 멈춤 표시가 없는지 본다.
3. 보고서 `results/REPORT_D1XRC.md`(한국어, 표 위주, 한 쪽)를 쓴다. 판정 표, 전체 결론, 세 채널의 차이(`RC_verdict.json`의 `channels`), 보고만 하는 표(`RC_extra.json`), 실제 core-h와 날짜, 실패한 행, 한계(방향마다 전이상태 하나, 전자 에너지, 나이트론 없음). 용매 단일점의 `epsilon`이 톨루엔 약 2.4, 1,2-다이클로로에테인 약 10.1인지 보고 다르면 그 열을 빼고 그렇게 적는다.
4. commit `D1XRC 3: labels and registered verdict (RC_verdict.json)` → push. `results/` 전부를 넣는다. **여기서 멈춘다.** 사용자에게 두 표와 전체 결론을 보여 준다.

## 7. 시험한 것과 처음 돌리는 것

| 시험한 것 (클러스터 밖, 만든 값으로) | 클러스터에서 처음 도는 것 |
|---|---|
| 목록 검사 5개(실제 목록 파일), 등록, 등록 뒤 파일이 바뀌면 멈춤, 판정 8가지 경우, 제출·재제출 3회·실패 행 처리, 용매 입력 쓰기와 출력 읽기 | `prep.slurm`의 앞부분은 D1XV2에서 쓴 `setup.slurm`과 경로만 다르다. 1,2-다이클로로에테인과 톨루엔의 SMD 단일점은 이 저장소에서 처음이다(보고만 하는 값이라 실패해도 판정은 남는다) |

## 8. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `2514ff6`의 후손이 아님, 마지막 결정 번호 < 44, "D1XRC"가 이미 있음, `$X`나 `analysis/d1x/rc`가 이미 있음, 제출할 자리가 없음 |
| 1 | 11절 파일의 sha256 불일치 |
| 2 | `prep.slurm`이 `PREP OK`로 끝나지 않음 |
| 3 | 제출 잡이 `STOP`을 찍음 |
| 4 | `post.slurm`이 `VERDICT OK` 전에 0이 아닌 값으로 끝남, 게이트 실패 |
| 언제든 | 계산 방법·목록·판정 규칙을 바꾸고 싶어짐, 실패한 행을 다른 반응으로 채우고 싶어짐, v1·v2·D1의 파일을 고쳐야 함, 사용자의 다른 잡을 건드려야 함, force push가 필요함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다. `post.slurm`은 원인을 고친 뒤 같은 명령으로 다시 내면 된다: `sbatch -p cpu1,cpu2 analysis/d1x/rc/jobs/post.slurm`.

## 9. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 결정(2026-12-25 23:42 KST, "3개 먼저 계산"). 표를 모델로 채우기 전에 본 문헌의 촉매 없는 비율이 우리 DFT 라벨이 아니라 D1 합에 가까웠다(아릴 아자이드 + 아릴알카인, 10.1002/slct.201702588; 4-클로로벤조나이트릴 옥사이드 + 페닐아세틸렌, 10.1002/anie.200801920). 실행 지시서 `docs/specs/D1XRC.md`. | (1) **목록.** 실험 비율이 있는 반응 3개의 두 방향, 전이상태 6개(`analysis/d1x/rc/rows_rc.csv`). 보충하지 않는다. (2) **방법.** D1XV2와 같다. 실행 파일의 sha256이 v1 등록값과 같음을 확인한다. (3) **판정(제출 전 고정).** 라벨 수준의 E(가까운 쪽 TS) − E(먼 쪽 TS)를 실험 차이와 비교한다. 아자이드 둘은 2.18 kcal/mol(라벨에서 본 차이 4.36의 절반) 안이면 맞힘, 나이트릴 옥사이드는 +1.74 이상이면 맞힘, 0 이하면 가까운 쪽을 너무 낮게 봄. (4) **보고만.** 실험 온도의 자유 에너지, 실험 용매, D3 항. (5) **그 뒤.** 채울 계열은 사용자가 정한다. 나이트론 + 알켄은 이 세 반응으로 확인되지 않는다. 6개는 학습 라벨로 쓰지 않는다. |

## 10. 참고문헌 (DOI는 OpenAlex에서 확인)

- Ben El Ayouchia, H. et al. Experimental and theoretical MEDT study of the thermal [3+2] cycloaddition reactions of aryl azides with alkyne derivatives. *ChemistrySelect* (2018). https://doi.org/10.1002/slct.201702588 (본문 구절과 표 1을 읽음, 전문은 아직)
- Grecian, S. & Fokin, V. V. Ruthenium-catalyzed cycloaddition of nitrile oxides and alkynes: practical synthesis of isoxazoles. *Angew. Chem. Int. Ed.* (2008). https://doi.org/10.1002/anie.200801920 (본문 구절을 읽음, 전문은 아직)
- Young, T. A., Silcock, J. J., Sterling, A. J. & Duarte, F. autodE: automated calculation of reaction energy profiles—application to organic and organometallic reactions. *Angew. Chem. Int. Ed.* (2020년 온라인). https://doi.org/10.1002/anie.202011941

## 11. 파일 (4절의 명령으로 꺼낸다)

### `analysis/d1x/rc/SHA256SUMS`

````text
5472533916df17b8dd234cd216497c79bb0764bdf7e262a3e0586c980ac4c8a8  analysis/d1x/rc/rows_rc.csv
66187035c025f6fcafc742bd4aa9cb925c640f602b59ab38ba60cd570359cb2d  analysis/d1x/rc/rc_run.py
9c84fc17d993cf82c5d497e2423a7f67ab3d7a0fab621233c9049f42e562f8f4  analysis/d1x/rc/rc_judge.py
180ee349ffa60fd28e8c915adf629329358cc7846f0a590b7e6ed4a0c205511b  analysis/d1x/rc/jobs/prep.slurm
4a318c78e67c856f7ef778e3973940ba4a4fc0659935aff90c8790d4cd7f1104  analysis/d1x/rc/jobs/submit.slurm
4b55a0d5bf9cb32d35461070f03e82060182870c91dee90f293531bceff95993  analysis/d1x/rc/jobs/post.slurm
````

### `analysis/d1x/rc/rows_rc.csv`

````text
order_rank,reaction,job_id,side,cell_id,dipole,skeleton,rxn_HY,T_K,solvent,near_pct,far_pct,source
1,R1,TX104832,near,AZ5-C_Ph_Ph,azide,C,1000898,383.15,toluene,59,41,10.1002/slct.201702588
2,R1,TX104831,far,AZ5-C_Ph_Ph,azide,C,1000897,383.15,toluene,59,41,10.1002/slct.201702588
3,R2,TX107580,near,AZ5-C_p-NO2_p-Me,azide,C,1003816,383.15,toluene,72,28,10.1002/slct.201702588
4,R2,TX107579,far,AZ5-C_p-NO2_p-Me,azide,C,1003815,383.15,toluene,72,28,10.1002/slct.201702588
5,R3,TX042751,near,NO3-C_p-Cl_Ph,nitrile oxide,C,1000361,298.15,"1,2-dichloroethane",<5,>95,10.1002/anie.200801920
6,R3,TX042752,far,NO3-C_p-Cl_Ph,nitrile oxide,C,1000362,298.15,"1,2-dichloroethane",<5,>95,10.1002/anie.200801920
````

### `analysis/d1x/rc/rc_run.py`

````python
#!/usr/bin/env python3
"""rc_run.py - D1XRC (docs/specs/D1XRC.md): task files, registration and submission gate of the 6 transition states.

    export D1X_BASE=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc D1X_RESULTS=$WT/analysis/d1x/rc/results     (every command)
    python rc_run.py plan      # rows_rc.csv -> $XWORK/S (d1x_manifest.csv, d1x_tasks.csv, n_heavy.tsv, pi_order.csv.gz, plan.json)
    python rc_run.py prereg    # results/PREREG_D1XRC.md, results/prereg_d1xrc.json (commit and push before `install`)
    python rc_run.py install   # check, then copy the planned files into $XRUN and $Q
    python rc_run.py check     # registration at HEAD + sha256 (exit 3 otherwise)
    python rc_run.py left      # job ids without a finished or failed mark, one per line (no label value)
    python rc_run.py solvent   # ORCA inputs of the finished rows in the solvent of the experiment -> $XWORK/SOLV (report only)

Same files in $XWORK/S as analysis/d1x/sample.py and v2/v2_run.py, so collect.py and refs_cr.py run unchanged. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/rc
D1X = HERE.parent
sys.path.insert(0, str(D1X))
import x_common as C  # noqa: E402

V1_BASE = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x")
V1_RES = D1X / "results"
if C.X.name != "d1x_rc" or C.RES != HERE / "results":
    sys.exit("STOP: export D1X_BASE and D1X_RESULTS of D1XRC first (they point elsewhere)")
import prereg as PG  # noqa: E402
import sample as SM  # noqa: E402

ROWS = HERE / "rows_rc.csv"
ROWS_SHA = "5472533916df17b8dd234cd216497c79bb0764bdf7e262a3e0586c980ac4c8a8"
INTERIOR_SHA = "5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d"
SW, Q, SOLV = C.XWORK / "S", C.XS / "queue", C.XWORK / "SOLV"
REG, REG_MD = C.RES / "prereg_d1xrc.json", C.RES / "PREREG_D1XRC.md"
PATH_EDITED = {"config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "ubai/bin/lfs", "ubai/quota_base.txt",
               "d1x_manifest.csv", "d1x_tasks.csv"}         # differ from v1 by path, quota baseline or row list only
CODE = ["analysis/d1x/rc/rows_rc.csv", "analysis/d1x/rc/rc_run.py", "analysis/d1x/rc/rc_judge.py",
        "analysis/d1x/rc/jobs/prep.slurm", "analysis/d1x/rc/jobs/submit.slurm", "analysis/d1x/rc/jobs/post.slurm",
        "analysis/d1x/x_common.py", "analysis/d1x/sample.py", "analysis/d1x/collect.py", "analysis/d1x/refs_cr.py",
        "analysis/d1x/runtree_edit.py", "analysis/d1x/runtree/d1x_verify_only.sh",
        "analysis/d1_ladder/refs_q.py", "analysis/d1_ladder/lad_common.py", "gnn3/gnn3/channels.py",
        "gnn3/gnn3/constants.py", "analysis/espb/results/P_reactions.csv"]
SP_HEAD = '! B3LYP D3BJ def2-TZVP NoSym TightSCF\n%maxcore 3500\n\n%cpcm\n  smd true\n  smdsolvent "{solvent}"\nend\n\n* xyz 0 1\n'


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(3)


def rows():
    if C.sha256(ROWS) != ROWS_SHA:
        stop(f"rows_rc.csv sha256 {C.sha256(ROWS)} != {ROWS_SHA}")
    return pd.read_csv(ROWS)


def cmd_plan():
    R = rows()
    src = V1_RES / "interior_manifest.csv.gz"
    if C.sha256(src) != INTERIOR_SHA:
        stop("interior_manifest.csv.gz differs from D1X v1")
    C.RES.mkdir(parents=True, exist_ok=True)
    link = C.RES / src.name                                 # collect.py final reads it from $D1X_RESULTS
    if not link.exists():
        link.symlink_to(os.path.relpath(src, C.RES))
    M = pd.read_csv(src, keep_default_na=False, dtype=str)
    a = M[M.job_id.isin(R.job_id)].set_index("job_id").loc[R.job_id]
    used = set()
    for d in ("results", "v2/results"):
        used |= set(pd.read_csv(D1X / d / "d1x_status.csv", dtype=str).job_id)
    checks = {
        "6 distinct rows, 3 reactions": len(R) == 6 and R.job_id.is_unique and R.reaction.nunique() == 3,
        "one near and one far row per reaction": all(sorted(g.side) == ["far", "near"] for _, g in R.groupby("reaction")),
        "same cell, dipole and skeleton as the manifest": list(a.cell_id) == list(R.cell_id)
        and list(a.dipole) == list(R.dipole) and list(a.skeleton) == list(R.skeleton),
        "same reactants in both directions": all(a.loc[g.job_id, "rxn_smiles"].str.split(">>").str[0].nunique() == 1
                                                 for _, g in R.groupby("reaction")),
        "never computed before": not used & set(R.job_id),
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
    plan = dict(spec="docs/specs/D1XRC.md", checks=checks, first_submit=len(R), manifest_rows=len(man),
                n_d={d: int((R.dipole == d).sum()) for d in C.DIPOLE_INDEX}, rows_sha256=ROWS_SHA, interior_sha256=INTERIOR_SHA)
    C.write_json(SW / "plan.json", plan)
    print(json.dumps(plan, indent=1))
    return 0


def cmd_prereg():
    import rc_judge as J
    self = J.selftest()
    v1 = C.read_json(V1_RES / "prereg_d1x.json")["sha256"]["files"]
    files, differ = {}, []
    for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz", "plan.json"):
        files[str(SW / f)] = C.sha256(SW / f)
    for rel in PG.XRUN_FILES:                               # the run chain: byte-equal to v1 except PATH_EDITED
        p = C.XRUN / rel
        if rel in ("d1x_manifest.csv", "d1x_tasks.csv") or not p.exists():
            continue
        files[str(p)] = C.sha256(p)
        if rel not in PATH_EDITED and files[str(p)] != v1.get(str(V1_BASE / "run" / rel)):
            differ.append(rel)
    for path, sha in v1.items():                            # the D1 code that the chain imports: unchanged since v1
        if str(C.D1_EDA) in path:
            files[path] = C.sha256(path)
            if files[path] != sha:
                differ.append(path)
    if differ:
        stop("run files differ from D1X v1: " + ", ".join(differ))
    if not C.read_json(C.RES / "runtree_check.json")["ok"]:
        stop("runtree_check.json is not ok")
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    reg = dict(spec="docs/specs/D1XRC.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head_before=head, rows_sha256=ROWS_SHA,
               rule=J.RULE, half=J.HALF, bound=J.BOUND, shift=J.SHIFT, before_the_run=self,
               sha256=dict(code={r: C.sha256(C.REPO / r) for r in CODE}, files=files))
    C.write_json(REG, reg)
    L = ["# PREREG_D1XRC - 실험 비율이 있는 반응 3개, 제출 전 등록", "",
         f"작성 {reg['at']}, 등록 직전 HEAD `{head}`, 지시서 `docs/specs/D1XRC.md`", "",
         f"- 목록: `analysis/d1x/rc/rows_rc.csv` sha256 `{ROWS_SHA}`"] + [f"- {k}: {v}" for k, v in J.RULE.items()] + ["",
         "계산 전에 아는 값 (가까운 쪽 - 먼 쪽, kcal/mol):", "",
         "| 반응 | 실험 | D1 합 | D1 합 + 라벨에서 본 차이 |", "|---|---|---|---|"] + [
         f"| {r['name']} | {r['exp_text']} | {r['gap_sum']:+.2f} | {r['gap_sum_shift']:+.2f} |" for r in self["reactions"]]
    C.write_atomic(REG_MD, "\n".join(L) + "\n")
    print("\n".join(L))
    print("PREREG OK")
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


def cmd_check():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        if not (C.XRUN / f).is_file() or C.sha256(C.XRUN / f) != C.sha256(SW / f):
            print(f"STOP: $XRUN/{f} 가 등록한 목록과 다르다")
            return 3
    print(f"registration ok; tasks {len(SM.submitted_ids())}")
    return 0


def cmd_install():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        shutil.copy2(SW / f, C.XRUN / f)
    Q.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SW / "n_heavy.tsv", Q / "n_heavy.tsv")
    C.write_atomic(Q / "max_inflight", f"{SM.MAX_INFLIGHT}\n")
    return cmd_check()


def cmd_left():
    for j in rows().job_id:
        if not (Q / "done" / j).exists() and not (Q / "failed" / j).exists():
            print(j)
    return 0


def cmd_solvent():
    R = rows().set_index("job_id")
    SOLV.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in C.read_json(C.RES / "labels_d1x.json"):
        j = r["job_id"]
        xyz = (C.XS / "geometries" / j / "ts.xyz").read_text().splitlines()
        atoms = [ln.split()[:4] for ln in xyz[2:2 + int(xyz[0])]]
        body = "".join(f"  {s:<4}{float(x):16.8f}{float(y):14.8f}{float(z):14.8f}\n" for s, x, y, z in atoms)
        C.write_atomic(SOLV / f"{j}.inp", SP_HEAD.format(solvent=R.at[j, "solvent"]) + body + "*\n")
        n += 1
    print(f"{n} inputs in {SOLV}")
    return 0


if __name__ == "__main__":
    CMD = {"plan": cmd_plan, "prereg": cmd_prereg, "install": cmd_install, "check": cmd_check, "left": cmd_left,
           "solvent": cmd_solvent}
    sys.exit(CMD[sys.argv[1]]())
````

### `analysis/d1x/rc/rc_judge.py`

````python
#!/usr/bin/env python3
"""rc_judge.py - D1XRC (docs/specs/D1XRC.md 6): does the label method give the measured near:far ratio?

    python rc_judge.py selftest   # values known before the run + the gap formula on a pair that is already labelled
    python rc_judge.py run        # after collect.py final: results/RC_verdict.json (registered rule)
    python rc_judge.py extra      # report only: free-energy term, solvent of the experiment, D3 part -> results/RC_extra.json

gap = E_AB(near TS) - E_AB(far TS) in kcal/mol at the label level. Both directions start from the same two reactants, so
their energies cancel. gap < 0: the near side is favoured. Runs in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

KCAL, RGAS, T0 = 627.5094740631, 1.987204259e-3, 298.15
CH = ("strain", "inter", "solv", "barrier")
SHIFT = -4.36                      # near - far NA of the new clean rows: ez/results/H1_clean.json, primary_clean
HALF = 2.18                        # half of it
BOUND = 1.74                       # R3: near < 5 % at 298.15 K, RT ln(95/5)
NAME = {"R1": "페닐 아자이드 + 페닐아세틸렌", "R2": "4-나이트로페닐 아자이드 + 4-메틸페닐아세틸렌",
        "R3": "4-클로로벤조나이트릴 옥사이드 + 페닐아세틸렌"}
KNOWN_SUM = {"R1": -0.14, "R2": -0.51, "R3": 3.80}
PAIR = ("TX046385", "TX046386", -1.93)                     # near, far, gap of the stored barriers (v1 / v2 labels)
OK, LOW, HIGH, MID, FAIL = "맞힘", "가까운 쪽을 너무 낮게 봄", "먼 쪽을 너무 낮게 봄", "가름 못 함", "계산 실패"
V_ALL, V_LOW, V_ELSE = "세 반응 모두 맞힘", "가까운 쪽을 너무 낮게 보는 반응이 있음", "정하지 못함"
RULE = {
    "재는 값": "차이 = E(가까운 쪽 전이상태) - E(먼 쪽 전이상태). 라벨과 같은 수준의 전자 에너지(kcal/mol). 음수면 가까운 쪽이 유리하다",
    "실험값": "R1, R2는 실험 비율에서 -RT ln(가까운 쪽 / 먼 쪽), 110 °C. R3은 먼 쪽만 나왔으므로 1.74 이상(가까운 쪽 5 % 미만, 25 °C)으로 놓는다",
    "R1, R2의 판정": "|차이 - 실험값| <= 2.18이면 '맞힘'. 차이가 실험값보다 2.18 넘게 낮으면 '가까운 쪽을 너무 낮게 봄', 넘게 높으면 '먼 쪽을 너무 낮게 봄'. "
                "2.18은 라벨에서 본 가까운 쪽과 먼 쪽의 차이 -4.36(H1_clean.json, primary_clean)의 절반이다",
    "R3의 판정": "차이 >= 1.74면 '맞힘', 차이 <= 0이면 '가까운 쪽을 너무 낮게 봄', 그 사이는 '가름 못 함'",
    "계산 실패": "두 전이상태 가운데 하나라도 ok 라벨이 없거나 flag_short_forming / flag_regio_ambiguous가 붙으면 '계산 실패'. 다른 반응으로 채우지 않는다",
    "전체 결론": "하나라도 '가까운 쪽을 너무 낮게 봄'이면 그 이름 그대로 결론으로 쓴다. 아니고 셋 다 '맞힘'이면 '세 반응 모두 맞힘'. 그 밖은 '정하지 못함'",
    "나이트론": "세 반응에 나이트론이 없다. 어느 결론이 나와도 나이트론 + 알켄은 직접 확인되지 않은 채로 남는다",
    "판정에 쓰지 않는 값": "채널 셋의 차이, 자유 에너지 항, 실험 용매, D3 항은 보고만 한다",
}


def rows():
    return pd.read_csv(HERE / "rows_rc.csv")


def d1_table():
    return pd.read_csv(C.REPO / "analysis" / "espb" / "results" / "P_reactions.csv",
                       usecols=["rxn_id", *CH], float_precision="round_trip").set_index("rxn_id")


def ratio(gap, T):
    """share of the near product in % for a gap in kcal/mol at T"""
    return 100 / (1 + math.exp(gap / (RGAS * T)))


def known():
    """[{reaction, name, T, exp_gap, exp_text, gap_sum, gap_sum_shift, sum_channels}]: everything known before the run.
    (X,H) and (H,H) are the same D1 rows in both directions, so the D1 sum gives gap = E(H,Y) near - E(H,Y) far."""
    D1, out = d1_table(), []
    for r, g in rows().groupby("reaction"):
        n, f = g[g.side == "near"].iloc[0], g[g.side == "far"].iloc[0]
        T = float(n.T_K)
        ch = {c: float(D1.at[n.rxn_HY, c] - D1.at[f.rxn_HY, c]) for c in CH}
        if r == "R3":
            e, text = None, f">= +{BOUND} (가까운 쪽 5 % 미만)"
        else:
            e = -RGAS * T * math.log(float(n.near_pct) / float(n.far_pct))
            text = f"{e:+.2f} ({n.near_pct}:{n.far_pct})"
        out.append(dict(reaction=r, name=NAME[r], near=n.job_id, far=f.job_id, T_K=T, solvent=n.solvent, exp_gap=e, exp_text=text,
                        gap_sum=ch["barrier"], gap_sum_shift=ch["barrier"] + SHIFT, sum_channels=ch, source=n.source))
    return out


def gap_of(near, far):
    return (float(near["e_ab_eh"]) - float(far["e_ab_eh"])) * KCAL


def call(reaction, gap, exp_gap):
    if gap is None:
        return FAIL
    if reaction == "R3":
        return OK if gap >= BOUND else LOW if gap <= 0 else MID
    d = gap - exp_gap
    return OK if abs(d) <= HALF else LOW if d < 0 else HIGH


def overall(calls):
    return V_LOW if LOW in calls else V_ALL if all(c == OK for c in calls) else V_ELSE


def selftest():
    K = known()
    bad = [r["reaction"] for r in K if abs(r["gap_sum"] - KNOWN_SUM[r["reaction"]]) > 0.011]
    lab = {}
    for d in ("results", "v2/results"):
        lab.update({r["job_id"]: r for r in json.loads((HERE.parent / d / "labels_d1x.json").read_text()) if r["job_id"] in PAIR[:2]})
    n, f = lab[PAIR[0]], lab[PAIR[1]]
    g, b = gap_of(n, f), float(n["barrier_kcal"]) - float(f["barrier_kcal"])
    if bad or abs(g - PAIR[2]) > 0.011 or abs(g - b) > 0.05:
        print("STOP: selftest", bad, g, b)
        raise SystemExit(3)
    return dict(reactions=K, labelled_pair=dict(near=PAIR[0], far=PAIR[1], gap=g, gap_barrier=b))


def run():
    K = selftest()["reactions"]
    lab = {r["job_id"]: r for r in json.loads((C.RES / "labels_d1x.json").read_text())}
    ch3 = pd.read_parquet(C.RES / "labels_d1x_3ch.parquet").set_index("job_id")
    st = pd.read_csv(C.RES / "d1x_status.csv", dtype=str, keep_default_na=False).set_index("job_id")
    out = []
    for r in K:
        n, f = lab.get(r["near"]), lab.get(r["far"])
        why = [f"{j}: {st.at[j, 'class'] if j in st.index else 'no status'}" for j, x in ((r["near"], n), (r["far"], f)) if x is None]
        why += [f"{x['job_id']}: {k}" for x in (n, f) if x for k in ("flag_short_forming", "flag_regio_ambiguous") if (x.get("flags") or {}).get(k)]
        gap = None if why else gap_of(n, f)
        rec = {**r, "gap": gap, "call": call(r["reaction"], gap, r["exp_gap"]), "failed": why}
        if gap is not None:
            db = float(n["barrier_kcal"]) - float(f["barrier_kcal"])
            rec.update(near_pct=ratio(gap, r["T_K"]), minus_exp=None if r["exp_gap"] is None else gap - r["exp_gap"],
                       minus_sum=gap - r["gap_sum"], gap_barrier=db, reference_note=None if abs(db - gap) <= 0.05 else "기준 반응물이 두 방향에서 다르다",
                       channels={c: float(ch3.at[r["near"], c] - ch3.at[r["far"], c]) for c in CH},
                       forming_A={s: [float(x["formed_d1"]), float(x["formed_d2"])] for s, x in (("near", n), ("far", f))})
        out.append(rec)
    v = dict(spec="docs/specs/D1XRC.md 6", verdict=overall([r["call"] for r in out]), reactions=out, shift=SHIFT, half=HALF, bound=BOUND, rule=RULE)
    C.write_json(C.RES / "RC_verdict.json", v)
    show(out)
    print("전체 결론:", v["verdict"])
    return 0


def show(out):
    print("| 반응 | DFT 차이 | 실험 | D1 합 | 합 + 라벨 차이 | DFT의 가까운 쪽 % | 판정 |")
    print("|---|---|---|---|---|---|---|")
    for r in out:
        g = r["gap"]
        print(f"| {r['name']} | {'없음' if g is None else f'{g:+.2f}'} | {r['exp_text']} | {r['gap_sum']:+.2f} | {r['gap_sum_shift']:+.2f} | "
              f"{'' if g is None else round(r['near_pct'], 1)} | {r['call']}{'' if not r['failed'] else ' (' + '; '.join(r['failed']) + ')'} |")


def orca(path):
    """(final energy, D3 term, dielectric constant) of a normally terminated ORCA output, else None."""
    t = path.read_text(errors="replace") if path.is_file() else ""
    if "ORCA TERMINATED NORMALLY" not in t:
        return None
    last = lambda rx: (lambda m: float(m[-1]) if m else None)(re.findall(rx, t, re.M))  # noqa: E731
    return dict(e=last(r"^FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)"), d3=last(r"^Dispersion correction\s+(-?\d+\.\d+)"),
                eps=last(r"^\s*Epsilon\s+\.+\s+(\d+\.\d+)"))


def extra():
    """Report only. free energy: autodE's thermal terms of the two TS (B3LYP/def2-SVP, 298.15 K), H and S kept constant up to T."""
    V, out = C.read_json(C.RES / "RC_verdict.json"), []
    for r in V["reactions"]:
        if r["gap"] is None:
            continue
        rec, pair = dict(reaction=r["reaction"], gap=r["gap"], T_K=r["T_K"], solvent=r["solvent"], missing=[]), (r["near"], r["far"])
        ts = [C.XS / "jobs" / j / "ts_result.json" for j in pair]
        try:
            a, b = [C.read_json(p)["ts"] for p in ts]
            dh, dg = [(a[k] - b[k]) * KCAL for k in ("h_cont_eh", "g_cont_eh")]
            rec["gap_free_energy"] = r["gap"] + dh - r["T_K"] / T0 * (dh - dg)
            rec["thermal_298K"] = dg
        except (OSError, KeyError, TypeError) as e:
            rec["missing"].append(f"thermal: {type(e).__name__}")
        s = [orca(C.XWORK / "SOLV" / f"{j}.out") for j in pair]
        if all(s) and all(x["e"] is not None for x in s):
            rec["gap_in_solvent"] = (s[0]["e"] - s[1]["e"]) * KCAL
            rec["epsilon"] = [x["eps"] for x in s]
            if all(x["d3"] is not None for x in s):
                rec["d3_part"] = (s[0]["d3"] - s[1]["d3"]) * KCAL
                rec["gap_without_d3"] = r["gap"] - rec["d3_part"]
        else:
            rec["missing"].append("solvent single point")
        out.append(rec)
    C.write_json(C.RES / "RC_extra.json", dict(note="보고만 한다. 판정에 쓰지 않는다", reactions=out))
    print("| 반응 | DFT 차이 | 실험 온도의 자유 에너지 | 실험 용매 | D3 항의 몫 | D3를 뺀 값 | 빠진 것 |")
    print("|---|---|---|---|---|---|---|")
    f = lambda v: "" if v is None else f"{v:+.2f}"  # noqa: E731
    for r in out:
        print(f"| {NAME[r['reaction']]} | {f(r['gap'])} | " + " | ".join(f(r.get(k)) for k in ("gap_free_energy", "gap_in_solvent", "d3_part", "gap_without_d3"))
              + f" | {', '.join(r['missing'])} |")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        print("selftest ok", json.dumps(selftest(), ensure_ascii=False))
        sys.exit(0)
    sys.exit({"run": run, "extra": extra}[sys.argv[1]]())
````

### `analysis/d1x/rc/jobs/prep.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rc_prep
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/prep.slurm - docs/specs/D1XRC.md 4: run tree, row list and registration of D1XRC (nothing is submitted here).
# v2/jobs/setup.slurm with the D1XRC paths (copy of the D1 run tree with path-only edits, D1 dataset, quota baseline, engine
# versions), then rc_run.py plan and prereg. Idempotent until the registration is committed. D1, D1X v1 and v2 are only read.
set -euo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; XRUN=$X/run; XS=$X/scratch
D1RUN=/gpfs/tmp_cpu2/yeseo1ee/d1/d1_run
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
export D1X_BASE=$X D1X_RESULTS=$WT/analysis/d1x/rc/results PYTHONDONTWRITEBYTECODE=1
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
set +eu; source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot; set -eu
python "$WT/analysis/d1x/rc/rc_run.py" plan
python "$WT/analysis/d1x/rc/rc_run.py" prereg
echo "PREP OK $(date)"
````

### `analysis/d1x/rc/jobs/submit.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rc_sub
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/submit.slurm - docs/specs/D1XRC.md 5: registration check, one worker for each unfinished row, then post.slurm.
# Worker options are those of D1XV2 (v2/jobs/cycle.slurm). post.slurm submits this file again when a row has no mark, 3 rounds at most.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; XRUN=$X/run; Q=$X/scratch/queue; M=$X/work/M
PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python; RC=$WT/analysis/d1x/rc
export D1X_BASE=$X D1X_RESULTS=$RC/results PYTHONDONTWRITEBYTECODE=1
MAX_ROUND=3; EXCL=n116
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
mkdir -p "$M" "$Q/pbslog"
if [ -n "$(squeue -h -u "$USER" -n d1rcw,d1rc_post -o %A)" ]; then echo "STOP: D1XRC jobs are already in the queue"; exit 3; fi
"$PY" "$RC/rc_run.py" install || exit 3
left=$("$PY" "$RC/rc_run.py" left) || { echo "STOP: rc_run.py left"; exit 3; }
LEFT=(); [ -n "$left" ] && mapfile -t LEFT <<< "$left"
echo "left ${#LEFT[@]}: ${LEFT[*]:-}"
round=$(( $(cat "$M/round" 2>/dev/null || echo 0) + 1 ))
if [ "${#LEFT[@]}" -gt 0 ] && [ "$round" -gt "$MAX_ROUND" ]; then echo "STOP: rows left after $MAX_ROUND rounds: ${LEFT[*]}"; exit 3; fi
gen=rc$round; ids=()
for _ in "${LEFT[@]}"; do
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C \
          GEN="$gen" SLOTS=1 NC=8 WALL_H=48 SIZE_MIN=0 SIZE_MAX=999 TASKS="$XRUN/d1x_tasks.csv" MANIFEST="$XRUN/d1x_manifest.csv" \
          PACK="$XRUN/d1x_verify_only.sh" SPEED=4 QUOTA_KB_FRAC=0.9333 TMP_MIN_GB=20 INTERIM_FIRST=50 INTERIM_EVERY=100 \
          sbatch --parsable -J d1rcw -p cpu1,cpu2 --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=48:00:00 \
                 --no-requeue --exclude="$EXCL" --export=ALL -o "$Q/pbslog/%j.OU" "$XRUN/nurion/worker.pbs" 2>&1)
    rc=$?
    echo -e "$(date -Is)\t$gen\t$rc\t$out" >> "$M/submissions.tsv"
    echo "worker rc $rc $out"
    if [ $rc -eq 0 ]; then ids+=("${out%%;*}"); else break; fi
done
if [ "${#LEFT[@]}" -gt 0 ]; then
    [ "${#ids[@]}" -gt 0 ] || { echo "STOP: no worker was submitted"; exit 3; }
    echo "$round" > "$M/round"
fi
dep=(); [ "${#ids[@]}" -gt 0 ] && dep=(--dependency="afterany$(printf ':%s' "${ids[@]}")")
p=$(sbatch --parsable -p cpu1,cpu2 "${dep[@]}" "$RC/jobs/post.slurm" 2>&1) || { echo "STOP: post.slurm not submitted: $p"; exit 3; }
echo "SUBMIT OK round $round, workers ${#ids[@]}, post $p $(date)"
````

### `analysis/d1x/rc/jobs/post.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1rc_post
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc/logs/%x_%j.out
# analysis/d1x/rc/jobs/post.slurm - docs/specs/D1XRC.md 6: labels, registered verdict, then the report-only part. Stops at the first error.
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
X=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc; A=$WT/analysis/d1x; S=$X/work/SOLV
D1PY=/gpfs/tmp_cpu2/yeseo1ee/d1/home01/d1_env/venv/bin/python
ORCA_DIR=/home1/yeseo1ee/orca_6_1_1_avx2
export D1X_BASE=$X D1X_RESULTS=$A/rc/results PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
echo "host $(hostname) start $(date) HEAD $(git -C "$WT" rev-parse HEAD)"
step() { echo "== $*"; "$@"; local rc=$?; [ $rc -eq 0 ] || { echo "STOP: rc $rc: $*"; exit $rc; }; }
step "$D1PY" "$A/rc/rc_run.py" check
left=$("$D1PY" "$A/rc/rc_run.py" left) || { echo "STOP: rc_run.py left"; exit 3; }
LEFT=(); [ -n "$left" ] && mapfile -t LEFT <<< "$left"
if [ "${#LEFT[@]}" -gt 0 ]; then                       # a worker ended without a mark: one more round (submit.slurm stops after 3)
    echo "rows without a mark: ${LEFT[*]}"
    j=$(sbatch --parsable -p cpu1,cpu2 --dependency=afterany:"$SLURM_JOB_ID" "$A/rc/jobs/submit.slurm" 2>&1) || { echo "STOP: $j"; exit 3; }
    echo "NOT FINISHED, submit again: $j"; exit 0
fi
step "$D1PY" "$A/collect.py" agg
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot || exit 1
step python "$A/refs_cr.py" run
step python "$A/collect.py" final
step python "$A/rc/rc_judge.py" run
echo "VERDICT OK $(date)"

# report only: the same TS in the solvent of the experiment, serial ORCA (as in analysis/d1_hf), 6 at once
step python "$A/rc/rc_run.py" solvent
export LD_LIBRARY_PATH=$ORCA_DIR:${LD_LIBRARY_PATH:-} OMP_STACKSIZE=4G
ulimit -s unlimited 2>/dev/null || true
for f in "$S"/*.inp; do
    b=${f%.inp}
    grep -q "ORCA TERMINATED NORMALLY" "$b.out" 2>/dev/null && continue
    ( cd "$S" && "$ORCA_DIR/orca" "$f" > "$b.out" 2> "$b.err" ) &
done
wait
grep -L "ORCA TERMINATED NORMALLY" "$S"/*.out | sed 's/^/not finished: /'
rm -f "$S"/*.tmp "$S"/*.densities* "$S"/*.gbw
step python "$A/rc/rc_judge.py" extra
echo "POST OK $(date)"
````
