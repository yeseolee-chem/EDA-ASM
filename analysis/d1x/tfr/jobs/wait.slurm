#!/bin/bash
#SBATCH --job-name=d1rest_wait
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/tfr/logs/%x_%j.out
# analysis/d1x/tfr/jobs/wait.slurm - docs/specs/D1XREST.md 5: looks every 6 hours whether D1XALL has given out its last chunk (one core,
# under a minute), then submits the first worker and is gone. $A/ctl/GO = start now, $A/ctl/HOLD = stop looking.
source "${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}/analysis/d1x/tfr/jobs/env_rest.sh"
step rx rest_run.py check
[ -e "$A/ctl/HOLD" ] && { echo "WAIT END HOLD"; exit 0; }
say=$(rx rest_run.py turn) || { echo "$say"; echo "STOP: turn"; exit 3; }
echo "$say"
if [ "$(tail -1 <<< "$say")" = go ]; then job=(--exclude=n116 "$P/jobs/work.slurm"); else job=(--begin=now+6hours "$P/jobs/wait.slurm"); fi
for k in 1 2 3 4 5; do
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH="${SBATCH_PATH:-/usr/bin:/bin}" LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 "${job[@]}" 2>&1) \
        && { echo "WAIT END submitted ${job[-1]##*/} $out"; exit 0; }
    echo "not submitted: $out"; sleep "${NAP:-60}"
done
echo "STOP: nothing submitted"; exit 3
