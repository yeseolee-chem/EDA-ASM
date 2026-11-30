#!/bin/bash
# jobs/submit_prep.sh — IMP3 (docs/specs/IMP3.md 1, 2, 4, 5 + DECISIONS DEC-6 / DEC-13): the pre-training chain as SLURM
# dependencies, submitted once from the login node (from analysis/imp3/):   bash jobs/submit_prep.sh
#   1 mkdir of the pre-$IM log folder -> 2 S0 (start conditions; $IM must not exist) -> 3 mkdir $IM/{logs,P,units,smoke}
#   -> 4 Phase P (env_espley) -> 5 smoke training of the four arms on CPU (2 epochs; $IM/smoke) -> 6 prereg write
#   -> 7 fake-unit dry run of collect / compare (env_d1fu2) -> 8 figures / report of the dry run (reactot)
# 8 tasks. Logs: /gpfs/tmp_cpu2/yeseo1ee/imp3_prep (1-3), $IM/logs (4-8). Nothing here is a registered result.
# An optional argument names the first step to submit (mk1 | s0 | mk2 | prep | smoke | prereg | fake | fakerep), e.g.
# `bash jobs/submit_prep.sh smoke` after a code fix when S0 and P are already done.
set -euo pipefail
cd "$(dirname "$0")/.."                                    # analysis/imp3
WT=$(cd ../.. && pwd)
IM=${IMP3_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/imp3}
PRE=/gpfs/tmp_cpu2/yeseo1ee/imp3_prep
T="--time=48:00:00"
P="-p ${IMP3_CPU_PARTITION:-cpu1,cpu2}"
K="--kill-on-invalid-dep=yes"
RUN=analysis/imp3/jobs/run.slurm
SM="$IM/smoke"
START=${1:-mk1}
STEPS=(mk1 s0 mk2 prep smoke prereg fake fakerep)
on=0; prev=""
dep() { [ -n "$prev" ] && echo "--dependency=afterok:$prev $K" || echo ""; }
for step in "${STEPS[@]}"; do
  [ "$step" = "$START" ] && on=1
  [ $on -eq 1 ] || continue
  case $step in
    mk1)  j=$(sbatch --parsable $(dep) $P $T -J imp3_mk1 --output=/dev/null --wrap "mkdir -p $PRE") ;;
    s0)   j=$(cd "$WT" && sbatch --parsable $(dep) $P $T -J imp3_s0 --output=$PRE/%x_%j.out analysis/imp3/jobs/s0.slurm) ;;
    mk2)  j=$(sbatch --parsable $(dep) $P $T -J imp3_mk2 --output=/dev/null --wrap "mkdir -p $IM/logs $IM/P $IM/units $SM") ;;
    prep) j=$(sbatch --parsable $(dep) $P $T -J imp3_prep --cpus-per-task=4 --mem=32G --output=$IM/logs/%x_%j.out \
             --export=ALL,PYENV=espley,IMP3_SCRATCH=$IM jobs/py.slurm prep.py) ;;
    smoke) j=$(cd "$WT" && sbatch --parsable $(dep) $P $T -J imp3_smoke --cpus-per-task=8 --mem=48G --output=$IM/logs/%x_%j.out \
             --export=ALL,GNN3_SCRATCH=$IM,IMP3_SCRATCH=$IM $RUN \
             analysis/imp3/train_unit.py --arm CTRL --fold 4 --smoke ::: analysis/imp3/train_unit.py --arm AP --fold 4 --smoke \
             ::: analysis/imp3/train_unit.py --arm EQ --fold 4 --smoke ::: analysis/imp3/train_unit.py --arm LC --fold 4 --smoke) ;;
    prereg) j=$(sbatch --parsable $(dep) $P $T -J imp3_prereg --cpus-per-task=2 --mem=8G --output=$IM/logs/%x_%j.out \
             --export=ALL,PYENV=reactot,IMP3_SCRATCH=$IM jobs/py.slurm prereg.py write) ;;
    fake) j=$(cd "$WT" && sbatch --parsable $(dep) $P $T -J imp3_fake --cpus-per-task=4 --mem=32G --output=$IM/logs/%x_%j.out \
             --export=ALL,GNN3_SCRATCH=$IM,IMP3_SCRATCH=$IM,IMP3_UNITS=$SM/fake_units,IMP3_RESULTS=$SM/results $RUN \
             analysis/imp3/fake_units.py ::: analysis/imp3/collect.py ::: analysis/imp3/compare.py) ;;
    fakerep) j=$(sbatch --parsable $(dep) $P $T -J imp3_fakerep --cpus-per-task=2 --mem=16G --output=$IM/logs/%x_%j.out \
             --export=ALL,PYENV=reactot,IMP3_SCRATCH=$IM,IMP3_UNITS=$SM/fake_units,IMP3_RESULTS=$SM/results jobs/py.slurm figures.py ::: report.py) ;;
  esac
  echo "$step=$j"; prev=$j
done
