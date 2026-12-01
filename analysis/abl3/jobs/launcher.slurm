#!/bin/bash
#SBATCH --job-name=abl3_launch
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/abl3/logs/%x_%j.out
# analysis/abl3/jobs/launcher.slurm — ABL3 12 + DECISIONS DEC-3 / DEC-22: the training submission chain run from a compute node
# (CLAUDE.md "submit the launcher itself as an sbatch job"), because the IMP3 jobs in the same queue leave fewer than 20 - 1
# submit slots for a static afterany chain. It submits R0 (selftest ::: CTRL fold 4), then the 12 arm arrays in the order of
# spec 12 (B0 B0S REF / G A0G A / NOFLIP PLAIN PLAINFLIP / DIFF Y4 Y3), each --dependency=afterok:R0 while R0 is queued, never
# letting the queue exceed MaxSubmit 20 tasks (`squeue -r` counts array elements), then X -> collect -> compare -> figures :::
# report (afterany on the arm arrays still queued at that moment; those scripts handle missing / stopped arms). Idempotent:
# finished units (gates.json present) and queued jobs are skipped; resubmit the same script after the 48 h wall. Repair:
# ABL3_RETRY="ARM1,ARM2" resubmits those arms with --replace-stale even though their gates.json files exist.
# Submit once from the repository root via jobs/submit_train.sh.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
AB=${ABL3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/abl3}; L=$AB/logs; U=$AB/units; RES=analysis/abl3/results
T=--time=48:00:00; K=--kill-on-invalid-dep=yes
# arms: any GPU partition, whichever starts first (user 2026-12-01: "gpu 1-6 아무거나, 빠른 것으로"; DEC-23 / DEC-24);
# R0 stays on the RTX 3090 (bit-identity with GNN3R2)
G="-p ${ABL3_GPU_PARTITION:-gpu1,gpu2,gpu3,gpu4,gpu5,gpu6} --gres=${ABL3_GRES:-gpu:1} --cpus-per-task=4 --mem=32G"
G0="-p gpu1 --gres=gpu:rtx3090:1 --cpus-per-task=4 --mem=32G"
CPU="-p ${ABL3_CPU_PARTITION:-cpu1,cpu2}"
X="--export=ALL,GNN3_SCRATCH=$AB,ABL3_SCRATCH=$AB"
RUN=analysis/abl3/jobs/run.slurm
ARMS=(B0 B0S REF G A0G A NOFLIP PLAIN PLAINFLIP DIFF Y4 Y3)
CAP=${ABL3_CAP:-20}; POLL=${ABL3_POLL:-300}
RETRY=",${ABL3_RETRY:-},"
log() { echo "[launcher $(date '+%F %T')] $*"; }
queued() { squeue -r -u "$USER" -h | wc -l; }                                   # -r: one line per array element
ids_of() { squeue -r -u "$USER" -h -n "$1" -o %A | sort -u | paste -sd: - ; }   # array job id(s) of a job name, ':'-joined
wait_slots() { while [ $(( $(queued) + $1 )) -gt "$CAP" ]; do sleep "$POLL"; done; }
unit_done() { [ -f "$U/$1.gates.json" ]; }
arm_done() { local k; for k in 0 1 2 3 4; do unit_done "${1}__f$k" || return 1; done; return 0; }
r0_passed() { grep -q '"verdict": "pass' "$RES/R0_check.json" 2>/dev/null && grep -q '"all_pass": true' "$RES/C_selftest.json" 2>/dev/null; }
submit() { local id; id=$(sbatch --parsable "$@") || { log "STOP: sbatch failed: $*" >&2; return 2; }    # stdout = the job id only
           [[ "$id" =~ ^[0-9]+$ ]] || { log "STOP: sbatch returned no job id ('$id'): $*" >&2; return 2; }; echo "$id"; }
r0_dep() {                                                                       # evaluated right before every submission
  local r0
  if r0_passed; then echo ""; return 0; fi
  r0=$(ids_of abl3_r0)
  if [ -n "$r0" ]; then echo "--dependency=afterok:$r0 $K"; return 0; fi
  log "STOP: R0 is neither passed nor queued (see $RES/R0_check.json, $RES/C_selftest.json, $U/CTRL__f4.gates.json)" >&2; return 3; }
log "host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) queue=$(queued) cap=$CAP retry=${ABL3_RETRY:-none}"
# --- R0 = selftest ::: CTRL fold 4 (spec 12 row 1)
if r0_passed; then
  log "R0 passed earlier ($RES/R0_check.json)"
elif [ -n "$(ids_of abl3_r0)" ]; then
  log "R0 queued ($(ids_of abl3_r0))"
elif unit_done CTRL__f4 || [ -f "$RES/R0_check.json" ]; then
  log "STOP: CTRL__f4 ran but R0 did not pass (see $RES/R0_check.json / $U/CTRL__f4.gates.json); nothing submitted"; exit 3
elif [ -f "$RES/C_selftest.json" ] && ! grep -q '"all_pass": true' "$RES/C_selftest.json"; then
  log "STOP: the self-test C-1..C-8 did not pass ($RES/C_selftest.json); nothing submitted"; exit 3
else
  wait_slots 1
  r0=$(submit $G0 $T -J abl3_r0 --output=$L/%x_%j.out $X $RUN analysis/abl3/train_unit.py --selftest ::: analysis/abl3/train_unit.py --arm CTRL --fold 4) || exit 2
  log "R0 submitted $r0"
fi
# --- the 12 arms, one array of 5 folds each, in the order of spec 12
for arm in "${ARMS[@]}"; do
  extra=""
  if [[ "$RETRY" == *",$arm,"* ]]; then
    extra="--replace-stale"; log "$arm: ABL3_RETRY -> resubmitted with --replace-stale"
  elif arm_done "$arm"; then
    log "$arm: 5 units done"; continue
  fi
  id=$(ids_of "abl3_$arm")
  if [ -n "$id" ]; then log "$arm: already queued ($id)"; continue; fi
  wait_slots 5
  dep=$(r0_dep) || exit $?
  id=$(submit --array=0-4 $dep $G $T -J "abl3_$arm" --output=$L/%x_%A_%a.out $X $RUN analysis/abl3/train_unit.py --arm "$arm" --fold-from-array $extra) || exit 2
  log "$arm: submitted $id (queue now $(queued))"
done
# --- X -> collect -> compare -> figures ::: report
if [ -f "$RES/E_report.json" ] && [ -f "$RES/RUN_REPORT_ABL3.md" ]; then log "C/E/F/R outputs exist; chain not resubmitted"; exit 0; fi
if [ -n "$(ids_of abl3_x)" ]; then log "X chain already queued ($(ids_of abl3_x))"; exit 0; fi
deps=""
for arm in "${ARMS[@]}"; do id=$(ids_of "abl3_$arm"); [ -n "$id" ] && deps="${deps:+$deps:}$id"; done   # arrays queued NOW
r0q=$(ids_of abl3_r0); [ -n "$r0q" ] && deps="${deps:+$deps:}$r0q"
xdep=""; [ -n "$deps" ] && xdep="--dependency=afterany:$deps"
wait_slots 4
x=$(submit $xdep $CPU --cpus-per-task=4 --mem=32G $T -J abl3_x --output=$L/%x_%j.out $X $RUN analysis/abl3/consistency.py) || exit 2
col=$(submit --dependency=afterok:$x $K $CPU --cpus-per-task=4 --mem=48G $T -J abl3_collect --output=$L/%x_%j.out $X $RUN analysis/abl3/collect.py) || exit 2
cmp=$(submit --dependency=afterok:$col $K $CPU --cpus-per-task=4 --mem=48G $T -J abl3_compare --output=$L/%x_%j.out $X $RUN analysis/abl3/compare.py) || exit 2
rep=$(cd analysis/abl3 && submit --dependency=afterok:$cmp $K $CPU --cpus-per-task=2 --mem=16G $T -J abl3_report --output=$L/%x_%j.out \
      --export=ALL,PYENV=reactot,ABL3_SCRATCH=$AB jobs/py.slurm figures.py ::: report.py) || exit 2
log "x=$x collect=$col compare=$cmp report=$rep (afterany on: ${deps:-none})"
