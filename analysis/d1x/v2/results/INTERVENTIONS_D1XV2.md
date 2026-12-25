# INTERVENTIONS_D1XV2 - 실행 중 사람이 한 조치 (TX097270의 라벨이 생기기 전에 기록)

기록 2026-12-25 11:10 KST. 이 시각에 `$X2/scratch/jobs/TX097270/`에는 `.done_*` 표시가 하나도 없다(ts 계산 중).
첫 기록은 `$X2/work/M/INTERVENTIONS.md`(12-25 07:44)이고, 그 기록의 틀린 두 문장은 아래 "정정"에서 고친다.

## 1. TX097270 - 버려진 claim을 넘겨받게 함 (12-25 07:45 KST)

**경위 (행 로그 `$X2/scratch/queue/log/TX097270.log`, `worker.1163523.log` 기준)**

| 시각 | 일 |
|---|---|
| 12-23 14:53 | worker 1163523(n047)이 ts 시작 |
| 12-23 22:19–22:20 | 노드 n047 메모리 고갈(노드 전체 716 GB 사용. 이 잡의 MaxRSS 24 GB, 요청 48 GB이므로 다른 잡). 돌던 OptTS conformer ORCA 계산(31 cycle)이 22:20:29 SIGBUS로 깨지고 autodE가 `OSError: [Errno 12] Cannot allocate memory`로 끝남 |
| 12-23 22:20:34 | run_task.sh §9.3: 인프라 실패로 판정, 1회 재실행(`.fail_ts` → `.retry1_ts`, `$X2/run/RETRIES.md` 23–26행) |
| 12-23 22:20:35 | 재실행한 run_ts.py가 1초 만에 pandas import 단계에서 죽음(`failed to map segment from shared object`, 같은 메모리 고갈). run_task.sh가 `ts 재실행도 실패 (infra_fail)`을 적음(after_retry, rc 11; 행 로그 1434행) |
| 12-23 22:20–22:21 | run_task.sh와 worker_pool.sh가 fork에 실패(ENOMEM). 칸이 `failed/TX097270`을 쓰기 전에 죽고, worker는 "정상 종료"로 끝나며 `.alive`를 지움. `claims/TX097270`만 남음 |
| 12-23 22:21 – 12-25 07:45 | D1 코드의 dead_owner 인계는 `.alive`가 오래된 worker만 보므로 아무도 넘겨받지 않음(대기 worker들은 "잡을 작업이 없다"로 끝남). 그대로 두면 12일 한도까지 남은 행으로 남아 post.slurm이 돌지 않음 |
| 12-25 07:45 | 조치: `touch -d '2026-12-23 22:21:29' $X2/scratch/queue/workers/1163523.alive` |
| 12-25 07:50:53 | worker 1174571(n046)이 넘겨받음(`queue/attempts/TX097270`: `end ... reason=dead_owner by=1174571`). 체크포인트 `ts.tar`에서 이어 감(609 항목) |

**바꾸지 않은 것.** 코드, 등록 파일, 계산 방법·키워드·게이트, 목록, 사용자의 다른 잡. 12-25 점검에서 `prereg_d1xv2.json`의 sha256은 code 19/19, files 43/43이 일치했고 cycle의 등록 확인도 매시간 통과했다.

**이어 간 계산.** 12-23의 앞 단계(반응물·생성물 conformer, TS guess, constrained opt, Hessian, OptTS, 약 5.7 h)는 체크포인트의 파일을 그대로 쓴다. 다시 도는 것은 체크포인트가 없던 TS conformer 단계뿐이다(siman conformer 300개를 새로 만들고, 깨졌던 OptTS conformer ORCA 계산은 1 cycle부터 다시).

## 2. 정정

07:44 기록은 "재실행이 worker_pool.sh의 fork 실패로 1초 만에 죽었고, 넘겨받은 worker는 끊긴 재실행을 이어 간다(같은 1회 규칙)"고 적었다. 로그는 다르다.

- 재실행은 import 단계의 메모리 매핑 실패로 죽었다.
- run_task.sh는 칸이 죽기 전에 그 재실행을 `infra_fail`로 판정까지 했다. 쓰이지 못한 것은 queue의 `failed/` 표시뿐이다.

따라서 지금의 계산은 ts의 세 번째 실행이다. 글자 그대로의 규칙으로는 이 행은 infra_fail이다.

## 3. 결정 (TX097270의 라벨이 생기기 전)

이 행의 결과를 같은 방법으로 계산한 행으로 센다. 이번 실행이 실패하면 after_retry가 행을 닫고 더 재실행하지 않는다(`.retry1_ts`가 있으므로 retry_ok가 거짓).

근거:

1. 그 재실행은 계산을 하나도 하지 않았다. 첫 실패와 같은 노드 전체 메모리 고갈로 2초 안에 죽었다. 인프라 절단은 계산 결과가 아니라는 D-30의 원칙과 같다. v1·v2의 다른 infra_fail 행은 재실행이 실제로 4–24분 돌았고 메모리도 정상이었다.
2. 디스크에 남은 상태(`.retry1_ts`만 있고 `.fail_ts`도 queue 표시도 없음)에서, 등록된 run_task.sh는 이 행을 다시 실행하도록 되어 있다. "재실행 도중 끊겨 다시 들어온 경우" 분기와 run_stage의 "a crash without .fail_ts is retried on resubmit"가 그 근거다.
3. 어느 쪽을 택해도 사람의 조치가 필요했다. 조치는 설계된 인계 경로를 쓰게 한 것뿐이다.

다른 선택지는 글자 그대로 infra_fail로 닫는 것이다. 이 선택은 사용자가 이 행이 끝나기 전에 고를 때만 따른다. 결과를 본 뒤에는 포함 여부를 바꾸지 않는다.

**v1 선례.** v1의 dead_owner 인계 39건(32행)에는 `.retry1_*`가 있는 행이 없었다. v1 D-30이 그대로 둔 infra_fail 4행(TX080451, TX404654, TX225399, TX422182)은 재실행이 실제로 돌다 실패했고 `failed/` 표시가 남은 경우라 이번과 다르다.

**판정에 주는 영향.** TX097270은 azide/B core의 가까운 쪽 행이다. 두 쪽이 다 있는 core는 이 행이 어떻게 끝나도 10개다(기준 5개 이상).
