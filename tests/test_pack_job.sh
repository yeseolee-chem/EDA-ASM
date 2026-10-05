#!/bin/bash
# =====================================================================
# test_pack_job.sh — pack_job.sh 를 실제 파일럿 반응(T00879)의 사본으로 시험한다.
# 원본 반응 폴더는 읽기만 한다. 모든 쓰기는 $T 아래 (config 의 scratch 도 $T).
#
#   bash tests/test_pack_job.sh [pack_job.sh 경로]      (1~2분)
#
#   S1 정상: 검사 통과(label 대조 포함) · 묶음 목록 = 원본 목록 · 하위 폴더 0
#   S2 원본 삭제 도중 끊김 (.archive_ok 있음) → 압축은 그대로, 정리만 마저
#   S3 예전 판에서 원본 삭제 도중 끊김 (.archive_ok 없음, 원본 ⊂ 압축) → 압축을 지우지 않고 마저
#   S4 압축에 원본이 빠짐 → 옆으로 치우고(archive.stale.*) 새로 묶음
#   S5 압축이 깨짐 → archive.bad.* 로 치우고 새로 묶음
#   S6 두 정리가 동시에 → 하나는 rc=3, 결과 압축은 완전
#   S7 오래된 잠금 → 넘겨받음
#   S8 안 끝난 반응 → rc=2, 손대지 않음
#   S9 label.json 숫자가 출력과 다름 → verify.json pass=false (정리는 함)
#   S10 TS 실패 반응 → engine_scan.json 을 쓰고 정리
#   S11 노드 로컬 방식의 반응 (ts.tar · 끊긴 링크) → ts.tar 를 함께 묶고 링크는 지움
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
PACK=${1:-$RUN_DIR/pack_job.sh}
SRC=/scratch/e1977a01/d1_scratch/jobs/T00879
T=${TMPDIR:-/tmp}/d1_packtest.$$
case "$T" in /scratch/e1977a01/d1_scratch*|/scratch/e1977a01/d1_run*) echo "시험 폴더가 실제 경로 안이다: $T"; exit 2;; esac
rm -rf "$T"; mkdir -p "$T/scratch/jobs"
export LC_ALL=C
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1  ($2)"; fi; }
[ -f "$SRC/.done_label" ] || { echo "원본 $SRC 가 끝난 반응이 아니다"; exit 2; }

python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T/scratch" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["scratch"] = sys.argv[3]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY
export D1P_CONFIG=$T/config.yaml SCRATCH_OVERRIDE=$T/scratch RUN_DIR D1_PY=python3

fresh() {   # $1 = 이름 → 원본 사본 (packed 표시·검사 결과는 뺀다)
    local d=$T/scratch/jobs/$1; rm -rf "$d"; cp -a "$SRC" "$d"
    rm -f "$d/.packed" "$d/verify.json" "$d/archive.tgz" "$d/.archive_ok"; rm -rf "$d/.packlock"
    echo "$d"
}
listing() { ( cd "$1" && find . -mindepth 2 \( -type f -o -type l \) ! -name '*.gbw' | sed 's|^\./||' | sort ); }   # gbw 는 묶기 전에 지운다
same_list() { [ "$(arclist "$1")" = "$(cat "$2")" ]; }
arclist() { tar -tzf "$1" | grep -v '/$' | sed 's|^\./||' | sort; }
subdirs() { find "$1" -mindepth 1 -maxdepth 1 -type d ! -name '.*' | wc -l; }
pk() { bash "$PACK" "$1" > "$T/$1.log" 2>&1; }

D=$(fresh REF); listing "$D" > "$T/orig.list"; NORIG=$(wc -l < "$T/orig.list")
echo "원본 하위 파일 $NORIG 개"

echo "=== S1 정상"
D=$(fresh S1); pk S1; rc=$?
chk "rc=0" "[ $rc -eq 0 ]"
chk ".packed · archive.tgz 있음" "[ -f $D/.packed ] && [ -f $D/archive.tgz ]"
chk "하위 폴더 0" "[ \$(subdirs $D) -eq 0 ]"
chk "압축 목록 = 원본 목록 ($NORIG)" "same_list $D/archive.tgz $T/orig.list"
chk "verify.json pass (label 대조 포함)" "python3 -c \"import json,sys; d=json.load(open('$D/verify.json')); sys.exit(0 if d['pass'] and d['label_match_ok'] and d['label_match']['max_abs_diff_kcal']<=1e-6 else 1)\""
chk "gbw 0 · .archive_ok 남지 않음 · 잠금 없음" "[ \$(find $D -name '*.gbw' | wc -l) -eq 0 ] && [ ! -e $D/.archive_ok ] && [ ! -e $D/.packlock ]"
chk ".packed 의 파일 수 = $NORIG" "python3 -c \"import json,sys; sys.exit(0 if json.load(open('$D/.packed'))['n_files_packed']==$NORIG else 1)\""
cp "$D/archive.tgz" "$T/full.tgz"; cp "$D/verify.json" "$T/verify.json"

echo "=== S2 원본 삭제 도중 끊김 (.archive_ok 있음)"
D=$(fresh S2); cp "$T/full.tgz" "$D/archive.tgz"; cp "$T/verify.json" "$D/verify.json"
echo "{\"date\": \"x\", \"n_files\": $NORIG, \"listing_md5\": \"m\"}" > "$D/.archive_ok"
rm -rf "$D/sp" "$D/inputs"; m0=$(md5sum < "$D/archive.tgz")
pk S2; rc=$?
chk "rc=0 · 압축 그대로 · 하위 폴더 0" "[ $rc -eq 0 ] && [ \"\$(md5sum < $D/archive.tgz)\" = \"$m0\" ] && [ \$(subdirs $D) -eq 0 ] && [ -f $D/.packed ]"

echo "=== S3 예전 판에서 원본 삭제 도중 끊김 (.archive_ok 없음)"
D=$(fresh S3); cp "$T/full.tgz" "$D/archive.tgz"; cp "$T/verify.json" "$D/verify.json"
rm -rf "$D/sp" "$D/label"; m0=$(md5sum < "$D/archive.tgz")
pk S3; rc=$?
chk "rc=0 · 압축을 지우지 않음(그대로) · 목록 완전" "[ $rc -eq 0 ] && [ \"\$(md5sum < $D/archive.tgz)\" = \"$m0\" ] && same_list $D/archive.tgz $T/orig.list"
chk "하위 폴더 0 · .packed" "[ \$(subdirs $D) -eq 0 ] && [ -f $D/.packed ]"

echo "=== S4 압축에 원본이 빠짐"
D=$(fresh S4); ( cd "$D" && tar -czf archive.tgz $(find . -mindepth 1 -maxdepth 1 -type d ! -name '.*' ! -name sp -printf '%f\n') )
pk S4; rc=$?
chk "rc=0 · archive.stale.* 로 치움 · 새 압축 목록 완전" "[ $rc -eq 0 ] && ls $D/archive.stale.*.tgz >/dev/null 2>&1 && same_list $D/archive.tgz $T/orig.list"

echo "=== S5 압축이 깨짐"
D=$(fresh S5); head -c 5000 "$T/full.tgz" > "$D/archive.tgz"
pk S5; rc=$?
chk "rc=0 · archive.bad.* 로 치움 · 새 압축 목록 완전" "[ $rc -eq 0 ] && ls $D/archive.bad.*.tgz >/dev/null 2>&1 && same_list $D/archive.tgz $T/orig.list"

echo "=== S6 두 정리가 동시에"
D=$(fresh S6)
( bash "$PACK" S6 > "$T/S6a.log" 2>&1; echo $? > "$T/S6a.rc" ) &
( bash "$PACK" S6 > "$T/S6b.log" 2>&1; echo $? > "$T/S6b.rc" ) &
wait
ra=$(cat "$T/S6a.rc"); rb=$(cat "$T/S6b.rc")
chk "하나는 rc=0, 다른 하나는 rc=3 또는 '이미 정리됨' (rc a=$ra b=$rb)" "{ [ $ra -eq 0 ] && [ $rb -eq 3 ]; } || { [ $ra -eq 3 ] && [ $rb -eq 0 ]; } || { [ $ra -eq 0 ] && [ $rb -eq 0 ] && grep -q '이미 정리됨' $T/S6a.log $T/S6b.log; }"
chk "결과 압축 목록 완전 · 하위 폴더 0" "same_list $D/archive.tgz $T/orig.list && [ \$(subdirs $D) -eq 0 ] && [ -f $D/.packed ]"

echo "=== S7 오래된 잠금"
D=$(fresh S7); mkdir "$D/.packlock"; echo "999 old 1 0" > "$D/.packlock/owner"; touch -d '3 hours ago' "$D/.packlock"
pk S7; rc=$?
chk "rc=0 · 넘겨받음 기록" "[ $rc -eq 0 ] && grep -q '오래된 잠금' $T/S7.log && [ -f $D/.packed ]"
D=$(fresh S7b); mkdir "$D/.packlock"; echo "999 live 1 0" > "$D/.packlock/owner"
pk S7b; rc=$?
chk "새 잠금이면 rc=3 · 손대지 않음" "[ $rc -eq 3 ] && [ ! -f $D/.packed ] && [ ! -f $D/archive.tgz ] && [ -d $D/sp ]"

echo "=== S8 안 끝난 반응"
D=$(fresh S8); rm -f "$D/.done_label"
pk S8; rc=$?
chk "rc=2 · 손대지 않음" "[ $rc -eq 2 ] && [ ! -f $D/archive.tgz ] && [ -d $D/sp ] && [ ! -e $D/.packlock ]"

echo "=== S9 label.json 숫자가 출력과 다름"
D=$(fresh S9)
python3 - "$D/label.json" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["elst_dft"] += 1e-3; json.dump(d, open(p, "w"))
PY
pk S9; rc=$?
chk "rc=0 · verify pass=false · label_match_ok=false (elst_dft)" "[ $rc -eq 0 ] && python3 -c \"import json,sys; d=json.load(open('$D/verify.json')); sys.exit(0 if (not d['pass']) and (not d['label_match_ok']) and d['label_match']['worst_key']=='elst_dft' else 1)\""

echo "=== S10 TS 실패 반응"
D=$(fresh S10); rm -f "$D"/.done_*; echo "autodE found no transition state" > "$D/.fail_ts"
pk S10; rc=$?
chk "rc=0 · engine_scan.json · verify.json 없음 · 정리됨" "[ $rc -eq 0 ] && [ -s $D/engine_scan.json ] && [ ! -f $D/verify.json ] && [ -f $D/.packed ] && [ \$(subdirs $D) -eq 0 ]"

echo "=== S11 노드 로컬 방식의 반응 (ts.tar · 끊긴 ts 링크)"
D=$(fresh S11); ( cd "$D" && tar -cf ts.tar ts && rm -rf ts && ln -s /nonexistent/node/d1loc/S11/ts ts )
nts=$(tar -tf "$D/ts.tar" | grep -vc '/$')
pk S11; rc=$?
chk "rc=0 · 끊긴 링크 지움 · 맨 위 ts.tar 없음" "[ $rc -eq 0 ] && [ ! -L $D/ts ] && [ ! -e $D/ts.tar ] && [ -f $D/.packed ]"
tar -tzf "$D/archive.tgz" > "$T/S11.list"
chk "archive.tgz 안에 ts.tar · sp/ (ts 트리 $nts 파일은 ts.tar 안)" "grep -qx 'ts.tar' $T/S11.list && grep -q '^sp/eda.out$' $T/S11.list && ! grep -q '^ts/' $T/S11.list"

chk "원본 반응 폴더는 그대로" "[ ! -f $SRC/.packed ] && [ -d $SRC/sp ] && [ ! -e $SRC/archive.tgz ]"
echo
echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
[ "$FAIL" -eq 0 ] && rm -rf "$T" || echo "시험 폴더를 남겨 둔다: $T"
exit $(( FAIL > 0 ))
