#!/bin/bash
# ubai/s0.slurm — P4: S0 사전 점검을 UBAI 에서 다시 한다 (누리온 nurion/s0.pbs 의 SLURM 판; 하는 일은 같다: s0_host.sh).
#   결과: $R/S0_REPORT.md (마지막 줄 "## S0 PASS" / "## S0 FAIL"). 누리온 판은 S0_REPORT.nurion.md 로 남긴다.
#   s0_host.sh 가 누리온 jobs/S0 를 jobs_stale/S0_<시각> 으로 옮기고 빈 폴더에서 smoke 사슬 하나를 돈다 (반응당 8코어).
#   그 반응이 찾은 TS 는 autodE 템플릿 라이브러리에 새 파일로 들어간다 — 끝나면 지워서 누리온의 10,560개 그대로 둔다
#   (ubai/premigration/ts_template_lib.sha256 과 대조).
#   sbatch -p cpu1 -o $Q/relaylog/s0_%j.out ubai/s0.slurm      (cpu1 의 속도를 여기서 잰다; D0 대조는 cpu2)
#SBATCH --job-name=d1s0
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1; R=$B/d1_run; U=$R/ubai
LIB=$B/home01/d1_env/autodE/autode/transition_states/lib
cd "$R" || exit 1
source "$R/nurion/env.sh" || { echo "env.sh 를 읽지 못했다"; exit 2; }
for i in $(seq 1 60); do [ -s "$U/quota_base.txt" ] && break; sleep 10; done   # lfs shim 기준(check.slurm 맨 앞)이 먼저 — B 에 쓰기 전에
export OMPI_MCA_hwloc_base_binding_policy=none
export RUN_DIR=$R D1P_CONFIG="$R/config_run.yaml"
export SLURM_CPUS_PER_TASK=$("$D1_PY" -c "import yaml;print(yaml.safe_load(open('$D1P_CONFIG'))['cpus_per_task'])")
export PBS_JOBID=$SLURM_JOB_ID
export TMPDIR=/tmp/d1s0.$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR" || exit 2
trap 'rm -rf "$TMPDIR"' EXIT; trap 'exit 143' TERM INT HUP
[ -e "$R/S0_REPORT.nurion.md" ] || cp -p "$R/S0_REPORT.md" "$R/S0_REPORT.nurion.md"
# outbox 에서 빠진 저장소 시험 파일 (excluded.tsv 의 tests 항목). 누리온 저장소는 HEAD 3d5284f6 + Si 3파일이므로 HEAD 에서 되살린다
for p in D1_build/d1_autode_pilot/tests D1_build/validation/tests analysis/b3lyp_full/build_strategy/graph/test_fragmenter.py scripts/asr_v1/smoke_test.py; do
    [ -e "$D1_REPO/$p" ] || { git -C "$D1_REPO" checkout HEAD -- "$p" && echo "저장소 시험 파일 되살림: $p"; }
done
( cd "$LIB" && sha256sum -c --quiet "$U/premigration/ts_template_lib.sha256" ) || { echo "템플릿 라이브러리가 누리온 목록과 다르다 — 시작하지 않는다"; exit 2; }
ls "$LIB" | sort > "$TMPDIR/lib_before"
echo "===== S0 $(date -Is) node $(uname -n) SLURM_JOB_ID=$SLURM_JOB_ID SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK ====="
bash "$R/s0_host.sh"; rc=$?
echo "===== S0 끝 $(date -Is) rc=$rc ($( [ $rc -eq 0 ] && echo PASS || echo FAIL)) — $R/S0_REPORT.md ====="
new=$(ls "$LIB" | sort | comm -13 "$TMPDIR/lib_before" -)
if [ -n "$new" ]; then
    mkdir -p "$U/premigration/s0_templates"
    for f in $new; do mv "$LIB/$f" "$U/premigration/s0_templates/"; done
    echo "S0 가 더한 템플릿 $(echo "$new" | wc -w)개를 라이브러리에서 뺐다 → ubai/premigration/s0_templates/"
fi
( cd "$LIB" && sha256sum -c --quiet "$U/premigration/ts_template_lib.sha256" ) && [ "$(ls "$LIB" | wc -l)" -eq 10560 ] \
    && echo "템플릿 라이브러리: 누리온 10,560개 그대로" || { echo "템플릿 라이브러리가 누리온 목록과 다르다"; rc=3; }
cut -f1-4 "$B/d1_scratch/jobs/S0/timing.tsv" 2>/dev/null | awk -F'\t' '{printf "  %-7s %6d s\n", $1, $3 - $2}'
exit $rc
