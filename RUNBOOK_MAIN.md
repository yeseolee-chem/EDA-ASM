# D1 본실험 운영 안내 (누리온) — 세대 방식

작성 2026-10-04, 세대 방식으로 고침 2026-10-05.

모든 명령은 **ttyd(로그인 노드)** 에서 `cd /scratch/e1977a01/d1_run` 한 뒤 친다.

- 스크립트는 반드시 `/bin/bash` 로 실행한다. login05 의 ttyd 에서는 그냥 `bash 파일` 이라고 치면 그 파일을 실행하지 않는다. 출력도 오류도 없이 끝난다.
- qsub 은 현재 위치가 /scratch 일 때만 받는다. /home01 에서는 거부된다.

## 0-ALL. 사용자 결정 (2026-10-05 21:50 KST): 11,596건 전부를 한 번에 — FIX1 §8 (1단계만) · §9 (카르보닐 일라이드 보류)를 덮어씀

- 작업 목록 `tasks_all.csv` = tasks.csv − T02935 (파일럿에서 도는 중), 행마다 예상 시간 `pred_h` (make_tasks_all.py, 추정 ±50%), 큰 것부터.
- 보류 규칙 꺼짐 (`run.hold_rule: false`) — tasks.csv 의 우선순위 열은 부착 단계(1–4)라 켜 두면 2·3단계를 통째로 보류한다.
- 한 번의 cycle 이 세 풀을 함께 낸다 (모두 같은 claim 을 쓰므로 한 행은 한 번만 돈다):

| 풀 | 큐 · 잡 | 맡는 행 | 채우는 양 |
|---|---|---|---|
| long | `-q long` 120 h, 최대 30잡, 크기 구간별 칸 (8·8·6·4) | 카르보닐 일라이드 D 골격 642행 (+ parked) — 끝내면 남은 행을 거둔다 | 예상 × 2 를 칸 × 100 h 로 |
| SKL | `-q norm_skl` 48 h, 5잡 × 5칸 (40코어) | 가장 큰 행 (KNL 예상 합이 5잡 × 5칸 × 36 h × 5.5) — 끝내면 남은 행을 돕는다 | 칸당 36 h |
| KNL normal | `-q normal` 48 h, 구간별 노드 | 나머지 전부 | 칸당 예상 36 h (`run.fill_h`) |

- 칸은 남은 시간 안에 끝날 행만 큰 것부터 잡는다 (pred_h ÷ 속도 × 1.3 ≤ 남은 시간 − 2 h). 예상보다 길어 남은 행은 long 잡이 거둔다.
- 순서는 아래 0-FIX1 그대로 (S0 PASS · D0 대조 PASS 뒤에 cycle 한 번).

## 0-DPP. 사용자 결정 (2026-10-06 15:16 KST): 아직 시작하지 않은 D'' 행(DppC · DppT) 634행을 이번 세대에서 뺌

- 까닭: autodE 가 형태를 만들 때 3,8-다이메틸사이클로옥타인의 두 메틸 입체중심 배치를 지키지 못한다. 돌고 있는 D'' 120행 표본(저장소 입체 게이트와 같은 판정)에서 TS 출발 구조가 다른 이성질체인 행이 DppC 37% · DppT 38% → 입체 게이트에서 버려진다.
- 기준 구조도 같다: `make_reference.py` 는 다이폴라로파일 기준 구조로 autodE 반응물을 그대로 쓰고, 반응하는 결합이 C=C 일 때만 배치를 비교한다 (D'' 는 삼중결합이라 검사 없음). 표본에서 반응물이 다른 이성질체인 행 DppC 37% · DppT 60% → 게이트를 통과한 D'' 라벨도 d2(`frag2_rel`)가 틀릴 수 있다. **D'' 라벨은 기준 구조를 이성질체별로 한 번 다시 계산해 바로잡기 전에는 쓰지 않는다.**
- 한 것: `$Q/parked/<id>` 634개 (normal · SKL 풀이 건너뜀) + `$Q/long/tasks.csv` 에서 그 행 제거 (long 풀은 parked 를 건너뛰지 않는다). 돌고 있는 D'' 651행은 그대로.
- 기록 · 백업: `$Q/log/dpp_parked_20261006_061650.txt` (행 목록), `$Q/log/long_tasks.csv.bak_dpp_20261006_061650`.
- 되돌리기 (worker 가 읽는 중이어도 안전하게 임시 파일 → mv):
  `cd /scratch/e1977a01/d1_scratch/queue && grep -v '^#' log/dpp_parked_20261006_061650.txt | xargs -I{} rm -f parked/{} && cp log/long_tasks.csv.bak_dpp_20261006_061650 long/.tasks.csv.undo && mv long/.tasks.csv.undo long/tasks.csv`
- **다음 cycle 전에 정할 것:** `cycle_tools.py` longplan 은 parked 행을 다음 세대 long 목록에 넣는다 — 그대로 cycle 하면 이 634행이 long 풀에서 돈다. 보고서(aggregate_run)는 이 행들을 "parked — 48시간 안에 끝나지 않음" 으로 적는다 (문구만 다름).

## 0-TOPUP. 사용자 결정 (2026-10-06 16시대 KST): normal 을 동시 실행 한도까지 보충 — 363 잡

- 까닭: 실측이 예측보다 느리다 (같은 시각에 시작한 KNL 행의 ts 통과 비율로 본 실제/예측 ≈ 1.4–2.0; 처음 끝난 10건의 0.84 는 가장 빠른 행만 본 값).
- 한도 (nurion/limits_raw/qstat_Qf_normal.txt): normal 사용자당 동시 실행 800 · 실행+대기 1,000. 제출 때 normal 437 (d1w 436 + 파일럿 d1B) → 363.
- 명령: `cd /scratch/e1977a01/d1_run && D1_TOPUP_MAX=363 /bin/bash nurion/main_submit.sh topup`
  - `cycle_tools.py topplan` 은 `D1_TOPUP_MAX` 가 있으면 합을 그 수로 줄이고, 구간 몫을 대기 행 예상 합 ÷ 칸에 비례해 나누며, 한 줄에 잡 하나씩 구간을 섞어 적는다 (qsub 이 도중에 멈춰도 구간 비율이 같다). 없으면 예전과 같다 (구간마다 ⌈행 / 칸⌉).
  - 보충 잡은 normal 풀 규칙 그대로: 아무도 잡지 않은 행만 claim (done · failed · parked · long · SKL 목록 제외) — 같은 행을 두 번 계산하지 않는다.
- 바뀌기 전 파일: `cycle_tools.py.bak_20261006_071403`.

### 0-TOPUP-2. 첫 normal 잡 · SKL 잡이 벽시계로 끝난 뒤 (10/8 07:30 이후) · 보충 잡 363개가 끝난 뒤 (10/8 16:45 이후)

잘린 행(주인 잡이 끝난 claim)은 체크포인트가 남아 있지만, 남은 시간이 짧은 잡은 '남은 시간 안에 끝날 행만' 규칙 때문에 넘겨받지 못한다. 새 48시간 잡을 내서 넘겨받게 한다.

```
cd /scratch/e1977a01/d1_run
find /scratch/e1977a01/d1_scratch/queue/workers -maxdepth 1 -name '*.alive' ! -newermt "@$(( $(date +%s) - 900 ))" -printf '%f\n' | wc -l
NN=$(qstat -u $USER | awk '$1 ~ /^[0-9]/ && $3=="normal"' | wc -l); echo "normal $NN → 여유 $((800-NN))"
D1_TOPUP_ORPHANS=1 D1_TOPUP_MAX=$((800-NN)) QSUB_PAUSE=2 /bin/bash nurion/main_submit.sh topup --reclaim-skl 2>&1 | tee ~/d1_topup_$(date +%m%d_%H%M).log
```

- 첫 줄(find)은 worker 가 죽은 잡을 찾는 식과 같다: 07:30 에는 수백(첫 잡 436 + SKL 5)이 나와야 하고 오류가 없어야 한다. 0 이거나 오류면 넘겨받기가 안 되니 보충하지 않는다.
- 여유가 0 이하면 내지 않는다.
- `D1_TOPUP_ORPHANS=1` 이면:
  - SKL 잡이 qstat 에 하나라도 있으면, 또는 SKL 회수가 실패하면 보충하지 않는다 (main_submit.sh).
  - 끝난 지 15분이 안 된 잡의 claim 이나 벽시계가 지났는데 qstat 에 남은 잡이 있으면 "아직 하지 않는다 — 15분쯤 뒤 같은 명령을 다시" 로 멈춘다 (cycle_tools.py).
  - 넘겨받을 수 있는 claim 만 센다 (주인 잡이 qstat 에 없고, owner 파일과 .alive 가 15분 넘게 그대로, 그 행이 주인의 .claims 에 있음).
  - 새 잡의 크기 구간 이름은 014 · 019 · 024 · 099 로 따로 쓴다. 맡는 구간은 같다 (worker 가 숫자로 비교). 예전 잡이 남긴 '넘겨받을 것 없음' 표시(`workers/<잡>.cleared.<구간>`)가 새 잡을 막지 않게 하려는 것이다. 2026-10-07 검토에서 재현하고 고쳤다.
- 출력에서 볼 것: `SKL 회수: …` · `보충 계획 … (그중 주인 잡이 끝난 claim K건) → 노드 X개` · `보충 잡 제출 X 개`.
- 20–40분 뒤: 새 잡 로그의 `stale claim 인계` 수가 K 에 가까워야 한다.
- 바뀌기 전 파일: `cycle_tools.py.bak_20261007_134504`, `nurion/main_submit.sh.bak_20261007_134504`.
- 새 잡도 세대 1 이라 `cycle` 은 모든 d1w 잡이 끝난 뒤(10/10 무렵)에만 칠 수 있다.
- 2026-10-08 08:0x 실제로 실행: 주인 없는 claim 496 · 551행 → KNL 98노드. 새 잡이 7분 만에 85행을 넘겨받았다 (누리온에서 처음).

### 0-TOPUP-4. 잘린 행은 넘겨받기 대신 claim 풀기로 (2026-10-08 사용자 허락)

10/8 08:03–08:08 에 끝난 잡 288개 전부가 새 구간 이름(014 · 019 · 024 · 099)으로도 '넘겨받을 것 없음' 표시가 되었다. 그 뒤로는 넘겨받기가 한 건도 없었고, 잘린 391행이 남았다.
- worker 는 칸 하나가 넘겨받기에 실패하면, 아직 행이 남은 죽은 잡까지 한꺼번에 표시한다.
- 누리온 qstat 이 그 반복문의 입력을 먹는 것으로 보인다 (추정).
- worker_pool.sh 는 FP 파일이라 고치지 않는다.

```
cd /scratch/e1977a01/d1_run && /bin/bash nurion/main_submit.sh release-orphans 2>&1 | tee ~/d1_release_$(date +%m%d_%H%M).log
```

- `cycle_tools.py orphanrelease` 는 cycle close 와 같은 일을 주인 잡이 끝난 claim 에만 한다.
  - 대상: 주인 잡이 qstat 에 없고, owner 파일과 .alive 가 15분 넘게 그대로이며, 그 행이 주인의 .claims 에 있다.
  - 시도 기록에 `closed_by=release` 끝 줄을 남기고, `.packlock` 을 정리하고, claim 폴더를 `$Q/released/<행>.<시각>` 으로 옮긴다.
  - worker 가 넘겨받을 때 쓰는 표식 폴더로 경합을 막는다.
- 막 끝난 잡(15분 안)이나 벽시계가 지났는데 qstat 에 남은 잡이 있으면 아무것도 풀지 않는다. 15분 뒤 다시 친다.
- 풀린 행은 아무도 잡지 않은 행이 된다. 빈 칸은 IDLE_WAIT_S(10분) 안에 새 claim 으로 잡고, run_task.sh 가 체크포인트에서 이어 간다. 표시와 qstat 은 상관없다.
- 15분쯤 뒤에도 남은 대기 행은 보충으로 낸다. 0-TOPUP-2 의 NN 줄과 topup 줄을 쓰되, SKL 잡이 도는 동안에는 `--reclaim-skl` 을 뺀다.
- 16:40 이후 보충 잡 363개가 끝난 뒤에도 같은 순서로 한다: release-orphans → 15분 → topup.
- 바뀌기 전 파일: `cycle_tools.py.bak_20261008_035752`, `nurion/main_submit.sh.bak_20261008_035752`.

### 0-TOPUP-3. 대기 행을 남은 잡에 모두 연결 + SKL 최대 (2026-10-08 사용자)

10/8 08:44 기준 대기 177행은 모두 long 목록(카르보닐 일라이드 D · Dp)에 있었다. normal · SKL worker 는 long 목록 행을 건너뛰므로, long 칸 158개가 다 찬 동안 기다리기만 했다.

```
cd /scratch/e1977a01/d1_run
NN=$(qstat -u $USER | awk '$1 ~ /^[0-9]/ && $3=="normal"' | wc -l); echo "normal $NN → 여유 $((800-NN))"
D1_TOPUP_RELEASE_LONG=1 D1_TOPUP_SKL=5 D1_TOPUP_ORPHANS=1 D1_TOPUP_MAX=$((800-NN)) QSUB_PAUSE=2 /bin/bash nurion/main_submit.sh topup 2>&1 | tee ~/d1_topup_$(date +%m%d_%H%M).log
```

- `D1_TOPUP_RELEASE_LONG=1`: `cycle_tools.py longrelease` 가 long 목록에서 아직 아무도 잡지 않은 행을 뺀다.
  - 끝난 것 · 잡힌 것 · parked 는 남긴다.
  - 백업은 `$Q/log/long.list.bak_release_<시각>` 이다.
  - long/tasks.csv 는 그대로라 long 칸이 비면 long 도 계속 잡는다. claim 이 하나뿐이라 두 번 돌지 않는다.
- `D1_TOPUP_SKL=5`: norm_skl 에 d1S 잡을 5개까지 낸다.
  - norm_skl 은 사용자당 동시 실행 5개라, 이미 돌고 있는 것을 빼고 낸다.
  - 작업 목록은 전체(tasks_all.csv)를 쓴다. skl/tasks.csv 는 sklreclaim 이 SKL 목록에 남은 행만으로 줄여 두었기 때문이다.
  - 크기 구간 이름은 0-0999 를 쓴다.
- KNL 은 남은 대기 행마다 한 칸씩 계획한다. SKL 25칸이 그중 일부를 먼저 잡으면 남는 KNL 노드는 20–30분 뒤 스스로 끝난다.
- **이 SKL 잡이 도는 동안에는 `--reclaim-skl` 을 붙이지 않는다.** D1_TOPUP_ORPHANS=1 일 때 `--reclaim-skl` 은 SKL 잡이 qstat 에 있으면 보충을 거부한다. 16:45 이후 보충(0-TOPUP-2)도 `--reclaim-skl` 없이 친다.
- 바뀌기 전 파일: `cycle_tools.py.bak_20261007_235055`, `nurion/main_submit.sh.bak_20261007_235055`.

## 0-FIX1. SPEC_D1_FIX1 (2026-10-05) 순서 — 아래 §0 보다 먼저

본실험은 **1단계(tasks_m1.csv, 2,954행)** 만 돈다. 반응당 8코어 (= cpus_per_task), EDA 8프로세스, 노드당 8·8·6·4칸.

| 순서 | 할 일 | 명령 (ttyd, `cd /scratch/e1977a01/d1_run &&` 뒤에) | 통과 조건 |
|---|---|---|---|
| 1 | 카나리아(4코어 · 옛 설정)를 멈춘다. 파일럿 잡(T02935)은 끝까지 둔다 | `qdel $(qstat -u $USER \| awk '$4=="d1c"{print $1}')` | — |
| 2 | S0 를 빈 폴더에서 (FIX1 §6) | `qsub nurion/s0.pbs` | `S0_REPORT.md` 마지막 줄 `## S0 PASS` |
| 3 | D0 대조 2건을 EDA 8코어로 (FIX1 §4.2) | `/bin/bash nurion/main_submit.sh d0check` → 끝나면 `source nurion/env.sh && $D1_PY d0_recheck.py` | `results/D0_RECHECK.md` PASS |
| 4 | 하드웨어 진단 (FIX1 §10, 보고만) | `qsub nurion/hw_diag.pbs` | `results/HW_REPORT.md` |
| 5 | 파일럿 보고서 다시 만들기 (FIX1 §7) | `source nurion/env.sh && $D1_PY aggregate_run.py --pilot --manifest pilot_manifest.csv` | P1–P7 표 |
| 6 | 본실험 1단계 세대 1 | `/bin/bash nurion/main_submit.sh cycle` | preflight 가 S0 PASS · D0 대조 PASS 를 확인한 뒤에만 제출 |

- 2·3·4 는 동시에 내도 된다 (서로 다른 폴더). 3 이 불합격이면 `sp_stage.eda_nprocs` 를 1 로 되돌리고 본실험을 시작하지 않는다.
- cycle 이 하는 일 (FIX1): 끝난 파일럿 D1 행 채택(done + 정리 · 거두기, 다시 계산하지 않음) → 10건 초기 점검 · 보류 판정 →
  잔재 규칙(지문이 바뀌었으면 끝나지 않은 폴더 → `$SCRATCH/jobs_stale/<job>_<날짜>/`, T02935 는 예외) → 우선순위 상한 1 →
  계획 · 제출 (우선순위 0 탐침 3행 + 1 의 2,362행).
- 보류 판정 (FIX1 §9): 탐침 3행과 T02935 가 끝난 뒤 첫 중간 점검(또는 cycle)에서 한 번. 결과는 `$Q/hold_decision.json`,
  보류한 행은 `tasks_held.csv` 로 옮겨지고, 남은 우선순위 2·3 은 `$Q/max_priority=3` 으로 풀린다 (다음 세대 또는 노는 칸이 잡는다).
- 초기 점검 (FIX1 §8): 새로 끝난 작업 10건에서 한 번 (`results/INITIAL_10.md`). 어긋나면 `$Q/STOP`.
- 작업 풀 밖에서 계산을 돌리지 않는다 (FIX1 §3). 기록: 각 반응의 `attempts.tsv` (단계 시작), `timing.tsv` (단계 끝, sp 포함).

## 0. 순서 — 건너뛰지 않는다

| 단계 | 조건 | 명령 |
|---|---|---|
| 1. 파일럿 판정 | P2–P6 통과 | `source nurion/env.sh && $D1_PY aggregate_run.py --pilot --manifest pilot_manifest.csv` |
| 2. 카나리아 (세대 0) | 크기 구간마다 노드 1개, 32건 | `/bin/bash nurion/main_submit.sh canary` |
| 3. 카나리아 판정 | C1–C5 PASS, C7(메모리) PASS, C6 숫자를 사용자와 확인 | `$D1_PY canary_report.py` |
| 4. 본실험 세대 1 | 사용자 승인 | `/bin/bash nurion/main_submit.sh cycle` |
| 5. 그 뒤 48시간마다 | 그 세대의 잡이 모두 끝남 | `/bin/bash nurion/main_submit.sh cycle` |
| 6. 최종 | 남은 반응 0 | `$D1_PY aggregate_run.py --final` |

제출하는 명령(`canary`, `cycle`, `submit`)은 먼저 `preflight.py` 를 돌린다. 점검이 하나라도 FAIL 이면 제출하지 않는다.
파일럿 D1 10행이 끝나지 않았으면 본실험은 막힌다. 같은 반응 폴더를 두 잡이 쓰게 되기 때문이다.

## 1. 무엇이 어떻게 도는가

- **세대:** 한 세대는 벽시계 48시간이다. 그 세대의 잡이 모두 끝나면 사용자가 `cycle` 을 한 번 친다.
  - worker 는 아무것도 제출하지 않는다.
  - 세대 사이에는 아무 잡도 돌지 않는다. 그래서 정리와 거두기가 다른 프로세스와 겹치지 않는다.
- **worker 잡 하나 = KNL 노드 하나.**
  - 칸 여러 개가 각자 반응 하나씩을 `run_task.sh` 로 돈다. 사슬은 `ts → stereo → ref → inputs → sp → label` 이다.
  - 반응당 4코어이고, 실측 효율은 72% 이다.
- **크기 구간:** 노드는 분자 크기(무거운 원자 수)별로 따로 띄운다. 구간은 `config_run.yaml` 의 `run.bands` 에 있다.

  | 무거운 원자 | 노드당 칸 |
  |---|---|
  | 0–14 | 16 |
  | 15–19 | 16 |
  | 20–24 | 12 |
  | 25–30 | 8 |

  큰 분자는 Hessian 단계에서 칸 하나가 메모리를 7–10 GB 쓴다. 그래서 칸을 줄였다. 한 노드의 반응들이 비슷한 때 끝나서, 빨리 끝난 노드는 일찍 내려온다.
- **끝난 반응:** `pack_job.sh` 가 다음 순서로 처리한다.
  1. 독립 검사를 해서 `verify.json` 을 쓴다. 검사 내용은 SMD 3곳, 유전율, label 숫자 대조다.
  2. gbw 를 지운다.
  3. 하위 폴더를 `archive.tgz` 하나로 묶는다.
- **노드 로컬 작업 폴더:** TS 단계의 autodE 트리와 SP 단계의 ORCA 작업 폴더는 노드 메모리(`$TMPDIR`, tmpfs 84.7 GB)에 둔다.
  - 트리는 반응당 파일 400–800개를 쓰는데, /scratch 에는 단계마다 tar 한 파일(`ts.tar`, `sp.tar`)만 둔다. 10분마다, 바뀌었을 때만 갱신한다.
  - 그래서 진행 중 반응 하나가 /scratch 에 쓰는 파일이 1,300개 쪽에서 약 100개로 줄었고, 동시에 띄울 수 있는 반응이 열 배쯤 늘었다.
  - 단계가 끝나면 TS 트리는 `ts.tar` 로만 남는다(정리 때 `archive.tgz` 안에 들어간다). SP 결과는 /scratch 의 `sp/` 로 되돌린다.
  - 잡이 잘리거나 노드가 죽으면 노드 메모리의 것은 사라진다. 다음 시도는 마지막 tar(최대 10분 전)에서 이어 간다.
  - 캠페인 도중에는 끄지 않는다. 잘린 반응의 ts/·sp/ 가 노드 로컬 링크와 tar 로만 남아 있어, 끄면 그 반응들이 이어지지 못하고 실패한다.
    끄려면 캠페인을 시작하기 전에 `run.local_trees: []` 와 `run.row_growth_files: 1300` 으로 한다.
  - 노드 메모리는 ORCA 프로세스와 tmpfs(ORCA 임시 파일, 노드 로컬 폴더)가 같이 쓴다. 카나리아 C7 이 실제 가용 메모리를 본다.
- **48시간에 잘린 반응:** claim 이 남는다.
  - 다음 `cycle` 이 시도 기록에 적고, claim 을 지운다.
  - 다음 세대가 이어 받는다. 끝난 계산은 autodE 가 건너뛴다.
  - 같은 반응이 진전 없이 두 세대 연달아 잘리면 **parked** 로 빠진다. 계산 하나가 48시간보다 길다는 뜻이다. long 큐(120시간) 후보로 보고한다.
- **동시 진행 상한:** `cycle` 이 남은 반응과 /scratch 파일 여유로 정한다.
  - 모두 받을 수 있으면 남은 반응 전부를 한꺼번에 띄운다.
  - 아니면 동시 상한 M 을 정하고, 칸이 비면 같은 구간의 다음 반응을 잡는다.

## 2. 48시간마다 할 일 (명령 하나 + 옮기기)

```bash
/bin/bash nurion/main_submit.sh status        # 잡이 다 끝났는지 본다 ("다음:" 줄을 읽는다)
/bin/bash nurion/main_submit.sh cycle         # 세대 교대
```

`cycle` 은 잡이 하나라도(대기 포함) 남아 있으면 아무것도 하지 않는다. 두 번 쳐도 안전하다. 순서는 이렇다.

1. **지난 세대 닫기:** 잘린 반응의 시도 기록을 적고 claim 을 지운다. 오래 걸리는 반응은 park 한다. worker 로그는 `outbox/d1_gNN_workerlogs.tar` 하나로 묶는다.
2. **정리 실패 다시 정리.** 빠진 중간 점검(§9.4)이 있으면 지금 돌린다.
3. **끝난 반응 거두기:**
   - 라벨이 나온 반응과, "TS 없음" 같은 과학적 판정으로 끝난 반응을 500건씩 `outbox/` 에 묶는다.
   - 묶음을 다시 읽어 파일마다 md5 를 대조한 뒤에만 원본을 지운다.
   - 장부(`/home01/e1977a01/d1_ledger`, 15일 삭제 대상 아님)에 무엇을 어디로 보냈는지 남긴다.
   - **실패(infra·pipeline)와 미완료, parked 는 남긴다.**
4. **다음 세대 제출:** STOP 이 없을 때만 한다. 점검(preflight)을 하고, 남은 반응만 제출한다.

`cycle --no-submit` 은 1–3 만 하고 제출하지 않는다.

qsub 이 중간에 실패했으면 `/bin/bash nurion/main_submit.sh submit` 을 친다. 계획 중 아직 못 낸 것만 낸다.

## 3. outbox 옮기기

- **무엇을 옮기나:** `/scratch/e1977a01/d1_scratch/outbox/` 의 `<묶음>.tar`, `<묶음>.sha256`, `<묶음>.manifest.tsv`
- **확인:** 옮긴 곳에서 `sha256sum -c <묶음>.sha256` 이 `OK` 인지 본다. 그다음 /scratch 의 것을 지운다.
- **기한:** 15일 안에 옮긴다. /scratch 는 15일 동안 안 쓴 파일을 지운다. `status` 가 7일 넘은 묶음을 경고한다.
- **묶음 안의 구조:**
  - `jobs/<반응>/`: label.json, *_result.json, *.xyz, verify.json, .done_*/.fail_*, archive.tgz
  - `logs/<반응>.log`
  - `attempts/<반응>`
- **되살리기:** `tar -xf <묶음>.tar && tar -xzf jobs/<반응>/archive.tgz -C jobs/<반응>`
  노드 로컬로 돈 반응은 그 안에 `ts.tar` 가 있다: `tar -xf jobs/<반응>/ts.tar -C jobs/<반응>` → `ts/`.
- **장부에 남는 것:** 반응별 작은 결과(archive 를 뺀 것)도 `/home01/.../d1_ledger/summary/` 에 남는다. 최종 집계는 이것으로 한다.

## 4. 상태 보기 (한 번짜리 명령)

```bash
/bin/bash nurion/main_submit.sh status
qstat -u $USER
tail -50 /scratch/e1977a01/d1_scratch/queue/log/worker.<잡번호>.log    # worker 로그 (도는 동안에도 보인다)
ls /scratch/e1977a01/d1_scratch/queue/log/ | tail                      # 반응별 로그 T*.log
/bin/bash nurion/main_submit.sh attempts T00123                             # 한 반응의 시도 기록
```

worker 로그에는 2분마다 `[상태] 메모리 … · TMPDIR … · 바쁜 칸 …` 줄이 남는다.

## 5. 멈추기와 다시 시작

| 상황 | 명령 |
|---|---|
| 새 작업을 그만 잡게 (도는 것은 끝까지) | `/bin/bash nurion/main_submit.sh stop "사유"` |
| 도는 계산까지 멈춤 (반응은 다음 세대가 이어 받음) | `/bin/bash nurion/main_submit.sh stop-now "사유"` |
| 원인을 확인했고 다시 진행 | `/bin/bash nurion/main_submit.sh resume` 후 `/bin/bash nurion/main_submit.sh cycle` |
| 세대를 지금 끝내고 교대 | `qdel $(qstat -u $USER \| awk '$4=="d1w"{print $1}')` 후 `cycle` |

## 6. 자동 STOP 이 생겼을 때

`STOP` 파일의 첫 줄이 사유다. 중간 점검(§9.4) 기준은 실행 전에 정한 값이고, **결과를 보고 바꾸지 않는다.**

중간 점검의 STOP 은 §9.4 그대로 새 작업만 멈춘다(`run.interim_stop_kills: false`, 2026-10-05). 11,600건이 함께 도는 세대에서
오경보 한 번에 도는 계산을 모두 죽이면 수천 노드시간을 잃기 때문이다. 도는 계산까지 멈추려면 사람이 `stop-now` 를 친다.

| 사유 | 할 일 |
|---|---|
| 같은 사유의 pipeline 실패 ≥ 3 | 그 사유의 반응 로그(`queue/log/T*.log`)를 보고 원인을 고친 뒤 재개 |
| 라벨 게이트 탈락 > 2% (독립 검사 포함) | `results/INTERIM_k.md` 의 "라벨 게이트 탈락" 목록과 게이트 잔차 확인 |
| 구간 ok 비율 < 70% | 분류별 건수 확인 (no_ts 가 많은지, engine_abnormal 인지) |
| infra_fail > 5% | 노드·파일시스템 문제인지 `RETRIES.md` 확인 |
| 입체 행(입체 중심 ≥ 2) stereo_mismatch > 15% | 형제 쌍 결과 확인 |
| 중간 점검이 3번 실패 | `queue/log/interim_<문턱>.log` 의 오류 |
| 차단기 (failed ≥ 50 이고 > 20%) | `queue/failed/` 의 작업들 로그 확인 |

## 7. 하지 말 것

- `pilot.pbs` 나 `run_task.sh` 를 본실험 작업에 손으로 돌리지 않는다. 같은 폴더를 두 프로세스가 쓰게 된다.
- 돌고 있는 동안 `run_task.sh`, `worker_pool.sh`, `env.sh` 를 그 자리에서 고쳐 쓰지 않는다. bash 는 스크립트를 읽으면서 실행한다. 고칠 때는 새 파일을 쓰고 `mv` 로 바꿔치기한다.
- `queue/claims/` 를 손으로 지우지 않는다.
  - 세대 안에서 죽은 worker 의 claim 은 같은 세대의 다른 worker 가 15분 뒤 넘겨받는다.
  - 남은 것은 `cycle` 이 정리한다.
- outbox 의 묶음을 옮기기 전에 지우지 않는다. 원본은 이미 지워졌다.

## 8. 끝난 뒤

```bash
source nurion/env.sh
$D1_PY aggregate_run.py --final
```

`--final` 은 장부(/home01)의 요약과 /scratch 에 남은 반응(실패·parked)을 함께 읽는다. 결과는 `results/` 에 생긴다.

- `labels_d1.json`
- `d1_status.csv`: 코어시간, 실패 단계, 묶음 이름 포함
- `geometries/`
- `RUN_REPORT.md`: §10.3 형제 중복 포함
- `RETRIES.md`

## 9. long 큐 풀 (120시간)

가장 큰 분자는 48시간 세대마다 잘리면 손해가 크다. long 큐(벽시계 120시간, 사용자당 30잡)에 따로 돌린다.

- **켜기:** 카나리아 C6 를 보고 사용자가 정한다(무거운 원자 25–30 반응이 48시간을 넘으면 켠다). `config_run.yaml` 의 `run.long_pool.enabled: true`.
- **long 목록:** `cycle` 이 매번 다시 짠다. 순서는 이렇다.
  1. 예전 long 목록 중 안 끝난 것
  2. parked 반응 전부
  3. 남은 칸(30잡 × 8칸 = 240)만큼, 가장 큰 분자부터
  
  normal 세대는 이 목록을 건너뛴다.
- **잡:** 이름 `d1L`, `-q long`, 120시간. `cycle` 은 d1L 이 돌고 있어도 진행한다. d1L 이 쥔 반응과 하트비트는 건드리지 않는다.
- **long 잡만 다시 채우기** (예: 세대 중간에 long 잡이 끝났을 때): `/bin/bash nurion/main_submit.sh long`. 살아 있는 d1L 을 세어 한도 30 안에서만 낸다.
- **상태:** `status` 의 "long 풀:" 줄. 목록은 `queue/long.list`, 작업 목록은 `queue/long/tasks.csv`.

## 10. 남은 일 (필요해지면 만든다)

- **failed 되살리기 (`revive`):** 원인을 고친 뒤에만 한다. 지금은 손으로 한다.
  1. `.fail_<단계>` 와 `.retry1_<단계>` 를 옆으로 옮긴다.
  2. 정리된 반응이면 `archive.tgz` 를 풀고 `.packed`, `verify.json`, `engine_scan.json` 을 옮긴다.
  3. `queue/failed/<T>` 를 `queue/failed_old/` 로 옮긴다.
  4. 이 내용을 `RETRIES.md` 에 적는다.
