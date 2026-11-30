#!/bin/bash
#SBATCH --job-name=abl3_s0
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# analysis/abl3/jobs/s0.slurm — ABL3 1 (docs/specs/ABL3.md): git fetch of origin/imp3 (1-1), the free disk (1-8), then
# analysis/abl3/s0_start.py in reactot. $AB must be absent or empty (1-8), so give --output outside $AB.
# (Copy of analysis/imp3/jobs/s0.slurm with the fetch target and script changed; DECISIONS DEC-1.) Also run as a plain
# bash step inside jobs/prep_chain.slurm. Submit from the repository root:
#   sbatch -p cpu1,cpu2 --time=48:00:00 --output=/gpfs/tmp_cpu2/yeseo1ee/abl3_prep/%x_%j.out analysis/abl3/jobs/s0.slurm
# Free disk: mmlsquota when the node has it, else 300 GB user quota (/home1 + /gpfs/tmp_cpu2, memory gpfs_quota_shared)
# minus du of the two user trees.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
conda activate reactot
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[abl3_s0] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) $(date '+%F %T')"
git fetch -q origin imp3:refs/remotes/origin/imp3 && echo "origin/imp3 $(git rev-parse origin/imp3)"
free=""; method=""
if [ -x /usr/lpp/mmfs/bin/mmlsquota ]; then
  q=$(/usr/lpp/mmfs/bin/mmlsquota --block-size G 2>&1); echo "$q"
  free=$(echo "$q" | awk '$2=="USR" && $4+0>0 {f=$4-$3; if (m=="" || f<m) m=f} END {print m}')
  [ -n "$free" ] && method="mmlsquota (quota - used, GB)"
fi
if [ -z "$free" ]; then
  used=$(timeout 7200 du -s -BG "$(realpath /home1/yeseo1ee)" /gpfs/tmp_cpu2/yeseo1ee 2>/dev/null | awk '{s+=$1} END {print s}')
  echo "du used GB: $used"
  free=$((300 - ${used:-300})); method="300 GB quota - du -s -BG of /home1/yeseo1ee + /gpfs/tmp_cpu2/yeseo1ee"
fi
echo "free GB: $free ($method)"
python analysis/abl3/s0_start.py "$free" "$method"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
