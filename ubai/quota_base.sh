#!/bin/bash
# ubai/quota_base.sh — lfs shim 의 기준을 만든다: ubai/quota_login.txt (로그인 노드에서 mmlsquota 를 한 번 읽은 값) + 지금 B 크기.
# 로그인에서 읽은 뒤 B 에 쓰는 잡이 없었을 때만 맞다 → 그 읽기 바로 뒤에 내는 첫 잡(ubai/check.slurm)의 맨 앞에서 부른다.
# 이미 기준이 있으면 아무것도 하지 않는다 (다시 만들려면 quota_login.txt 를 새로 읽고 quota_base.txt 를 지운 뒤, 잡이 없을 때).
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; U=$B/d1_run/ubai
[ -s "$U/quota_base.txt" ] && { echo "기준 있음: $(cat "$U/quota_base.txt")"; exit 0; }
[ -s "$U/quota_login.txt" ] || { echo "quota_login.txt 가 없다"; exit 1; }
t=$(date +%s)
m=$(find "$B" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "du_kb=%d du_f=%d", s / 2, n}')
echo "$(cat "$U/quota_login.txt") $m t_du=$t" > "$U/quota_base.txt.tmp" && mv "$U/quota_base.txt.tmp" "$U/quota_base.txt"
echo "기준: $(cat "$U/quota_base.txt")"
