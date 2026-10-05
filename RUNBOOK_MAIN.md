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
