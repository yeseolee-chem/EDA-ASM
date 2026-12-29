# D1XALL W-1 — 반응 하나에 8시간 제한

지시서 `docs/specs/D1XALL.md`에서 벗어난 점이다. DECISIONS.md에는 D1XALL 몫의 행(D-46)만 둘 수 있어서 여기에 적는다. 사용자 승인: 2026-12-28 "추천 옵션으로 진행".

## 왜

- chunk 4(묶음 0)의 TX047902는 2026-12-27 10:45에 전이상태 확인용 정방향·역방향 최적화를 마쳤다. 그 뒤로 파일을 하나도 쓰지 않고 python 한 스레드만 100 %로 돌았다. 12-28 00:12에는 13.7시간째였다.
- 그때까지 끝난 3,385행의 반응 시간(`deploy_times.json`)은 중앙값 9.5분, 99 % 56분, 최대 2.4시간이었다.
- `analysis/deploy/g2_deploy.py`에는 반응 하나의 시간 제한이 없다. 이런 반응이 하나 있으면 일어나는 일:
  1. 그 일꾼은 48시간 한도까지 남는 코어를 놀린다.
  2. chunk가 끝나지 않아 그 block의 토큰 단계가 시작되지 않는다.
  3. 다음 일꾼이 같은 행에서 다시 멈춘다.
  4. 네 번 끝나지 못하면 `all_run.py take`가 STOP을 써서 계산 전체가 멈춘다.

## 규칙

- D1XALL block(`$A/bNN/run`)의 반응이 **8시간 이상** 돌면 다음과 같이 처리한다.
  - `g2lf_final/<rxn_id>/.fail_timeout`을 쓰고, 그 반응과 딸린 프로세스를 끝낸다.
  - 그 행은 failed(구조 없음)가 된다. 다시 계산하지 않고, 다른 전이상태로 채우지도 않는다.
- 4시간 이상 돈 반응은 기록만 한다.
- 다른 폴더의 g2_deploy와 사용자의 다른 잡은 건드리지 않는다.
- 등록된 `analysis/d1x/tfa/`와 `analysis/deploy/` 파일은 바꾸지 않았다.

## 어떻게

- `kill_long.sh`: 한 노드에서 위 규칙을 실행한다(`srun --overlap`으로 그 노드의 d1all 잡 안에서).
- `watch.slurm`(잡 이름 `d1all_watch`)은 일꾼이면서 감시를 함께 맡는다.
  - 등록된 `work.slurm`을 그대로 돌린다. `CAP=0`이라서 다른 일꾼은 내지 않는다.
  - 옆에서 30분마다, d1all 잡이 도는 모든 노드에 `kill_long.sh`를 돌린다.
  - 다음 감시 잡은 시작할 때 `afterany`로 미리 낸다.
- 일꾼 수는 `W_RUN` = 9(일반 일꾼)에 감시 일꾼 1을 더한 10이다.
- 기록: `$A/watch/watch.log`, `$A/logs/d1all_watch_<job>.out`.

## 조절

| 하고 싶은 것 | 명령 |
|---|---|
| 감시를 멈추기 | `touch $A/ctl/WATCH_OFF`. 지금 감시 일꾼이 맡은 일을 끝내면 다음 감시 잡을 내지 않는다 |
| HOLD나 STOP 뒤 다시 시작하기 | 5절의 `sbatch` 한 줄에 더해 `sbatch -p cpu1,cpu2 --exclude=n116 analysis/d1x/tfa_watch/watch.slurm` |

## D1XREST에도 적용 (2026-12-28)

- D1XREST(`docs/specs/D1XREST.md`, D-47)는 D1XALL과 같은 g2_deploy를 쓴다. 그래서 같은 규칙을 적용한다. 등록된 `analysis/d1x/tfr/` 파일은 바꾸지 않았다.
- `kill_long.sh`는 `tfa/bNN/run`과 `tfr/bNN/run`의 반응을 함께 본다. `watch.slurm`은 `d1all`과 `d1rest` 일꾼이 도는 노드를 모두 본다.
- 감시 일꾼은 D1XALL의 마지막 chunk가 나갈 때까지는 `tfa/jobs/work.slurm`을 돌린다. 그 뒤로는 `tfr/jobs/work.slurm`을 돌린다. 둘 다 `CAP=0`이고, 판단은 `tfr/rest_run.py turn`으로 한다.
- 일꾼 수는 D1XREST에서도 `W_RUN` = 9에 감시 일꾼 1을 더한 10이다.
- 감시는 D1XREST의 `final`이 생기면 끝난다. 그 전이라도 하던 계산의 `ctl/STOP`이나 `ctl/HOLD`가 생기면 끝난다.

## W-2 — 나쁜 노드 표시는 12시간만 (2026-12-29)

사용자 승인: 2026-12-29 "다시만들기". 지시서 8절의 "노드 4개가 오류를 냄 → STOP"을 "12시간 안에 노드 4개"로 바꾼 것이다.

**왜.** 한 chunk에서 결과 없는 행이 20 %를 넘으면 `all_run.py status`가 그 노드를 `ctl/bad_nodes`에 적는다. 이 표시는 지워지지 않아서, 계산이 길면 드문드문 생긴 일시적인 오류 4번으로도 전체가 멈춘다. D1XALL은 49시간 동안 2개가 쌓였다(n113, n114). 두 번 모두 로그에 `Cannot allocate memory`가 있다. 일시적인 부족이었다: n114의 다른 일꾼(1180971)은 35분 뒤 같은 노드에서 같은 chunk를 다시 돌려 정상으로 끝냈다.

**규칙.** `watch.slurm`이 30분마다 12시간 지난 표시를 지운다. 그 노드는 다시 쓴다. 등록된 `all_run.py`와 `work.slurm`은 바꾸지 않았다.

**함께 고친 것**

- 다음 감시 잡의 제출이 한 번 실패하면 감시가 거기서 끊겼다. 이제 30분마다 확인해서 없으면 다시 낸다.
- 8시간 제한(W-1)이 형태를 다시 만드는 단계(`ez_build.py`)에는 걸리지 않았다. 이제 함께 본다. 그때까지 끝난 462행은 가장 긴 것이 0.8시간이었다.
- 번들의 `setup_part.sh`는 다시 시작할 때 나쁜 노드 표시를 비운다. `STOP`이나 `HOLD`가 남아 있으면 시작하지 않는다.
