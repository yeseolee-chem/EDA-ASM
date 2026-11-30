#!/bin/bash
# jobs/submit_prep.sh — ABL3 (docs/specs/ABL3.md 1, 2, 5, 6, 7-2 + DECISIONS DEC-2): one-shot login-node submission of the
# pre-training chain: 1 mkdir of the pre-$AB log folder -> 2 jobs/prep_chain.slurm (afterok), one job that runs S0, mkdir $AB,
# Phase P, the self-test, the smoke runs, the pre-registration and the fake-unit dry run in turn. 2 tasks. Run from anywhere:
#   bash analysis/abl3/jobs/submit_prep.sh [first step]      (first step: s0 | mkdir | prep | selftest | smoke | prereg | fake | fakerep)
set -euo pipefail
cd "$(dirname "$0")/../../.."                             # repository root ($WT)
PRE=/gpfs/tmp_cpu2/yeseo1ee/abl3_prep
P="-p ${ABL3_CPU_PARTITION:-cpu1,cpu2}"
T="--time=48:00:00"
n=$(squeue -r -u "$USER" -h | wc -l)                     # -r: pending arrays count one line per element (MaxSubmit does too)
[ $((n + 2)) -le 20 ] || { echo "queue holds $n tasks; 2 more would exceed MaxSubmit 20 — wait for the queue to drain"; exit 1; }
mk=$(sbatch --parsable $P $T -J abl3_mk --output=/dev/null --wrap "mkdir -p $PRE")
pc=$(sbatch --parsable --dependency=afterok:$mk --kill-on-invalid-dep=yes $P $T analysis/abl3/jobs/prep_chain.slurm "${1:-s0}")
echo "mkdir=$mk prep_chain=$pc (log $PRE/abl3_prep_$pc.out)"
