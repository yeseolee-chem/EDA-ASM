#!/bin/bash
# nopack.sh — D0 대조 재계산(d1v 잡, SPEC_D1_FIX1 §4.2) 에서 worker 가 pack_job.sh 대신 부른다.
# 대조행(C0020 · C0105)은 데이터셋이 아니고, d0_recheck.py 가 sp/ 의 ORCA 출력을 그대로 읽어야 하므로 묶지 않는다.
echo "[$(date +%H:%M:%S)] ${1:-?} 정리하지 않음 (D0 대조 재계산 — d0_recheck.py 가 sp/ 를 읽는다)"
exit 0
