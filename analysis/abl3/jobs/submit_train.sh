#!/bin/bash
# jobs/submit_train.sh — ABL3 (docs/specs/ABL3.md 12 + DECISIONS DEC-3): one-shot login-node submission of the launcher job
# (jobs/launcher.slurm, 1 CPU task) that submits R0, the 12 arm arrays and the X -> collect -> compare -> figures ::: report chain
# from a compute node while keeping the queue under MaxSubmit 20. Run once after commit 1 (pre-registration), from anywhere:
#   bash analysis/abl3/jobs/submit_train.sh
# After a 48 h wall or a repair, run it again: the launcher skips finished units and queued jobs.
set -euo pipefail
cd "$(dirname "$0")/../../.."                             # repository root ($WT): run.slurm paths are repo-relative
AB=${ABL3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/abl3}
n=$(squeue -r -u "$USER" -h | wc -l)                     # -r: pending arrays count one line per element (MaxSubmit does too)
[ $((n + 1)) -le 20 ] || { echo "queue holds $n tasks; MaxSubmit 20 — wait for the queue to drain"; exit 1; }
[ -z "$(squeue -u "$USER" -h -n abl3_launch)" ] || { echo "a launcher is already queued: $(squeue -u "$USER" -h -n abl3_launch -o %A)"; exit 1; }
j=$(sbatch --parsable -p "${ABL3_CPU_PARTITION:-cpu1,cpu2}" --time=48:00:00 --export=ALL,ABL3_SCRATCH=$AB analysis/abl3/jobs/launcher.slurm)
echo "launcher=$j (log $AB/logs/abl3_launch_$j.out)"
