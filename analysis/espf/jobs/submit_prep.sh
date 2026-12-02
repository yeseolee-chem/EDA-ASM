#!/bin/bash
# jobs/submit_prep.sh — ESPF (docs/specs/ESPF.md 1, 2, 3, 4 + DECISIONS): one-shot login-node submission of the pre-training chain:
# 1 mkdir of the pre-$EF log folder -> 2 jobs/prep_chain.slurm (afterok), one job that runs S0, mkdir $EF, Phase P, the smoke runs,
# the pre-registration and the fake-unit dry run in turn. 2 tasks. Run from anywhere:
#   bash analysis/espf/jobs/submit_prep.sh [first step]      (first step: s0 | mkdir | prep | smokea | smoker | prereg | fake | fakerep)
set -euo pipefail
cd "$(dirname "$0")/../../.."                             # repository root ($WT)
PRE=/gpfs/tmp_cpu2/yeseo1ee/espf_prep
P="-p ${ESPF_CPU_PARTITION:-cpu1,cpu2}"
T="--time=48:00:00"
n=$(squeue -r -u "$USER" -h | wc -l)                     # -r: pending arrays count one line per element (MaxSubmit does too)
[ $((n + 2)) -le 20 ] || { echo "queue holds $n tasks; 2 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
mk=$(sbatch --parsable $P $T -J espf_mk --output=/dev/null --wrap "mkdir -p $PRE")
pc=$(sbatch --parsable --dependency=afterok:$mk --kill-on-invalid-dep=yes $P $T analysis/espf/jobs/prep_chain.slurm "${1:-s0}")
echo "mkdir=$mk prep_chain=$pc (log $PRE/espf_prep_$pc.out)"
