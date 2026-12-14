#!/bin/bash
# ubai/probe2.slurm — P0b: (1) how a compute node can read the GPFS user quota (mmlsquota fails there: "GPFS is down
#   on this node"), (2) whether the UBAI ORCA install ($HOME/orca_6_1_1_avx2) is byte-identical to Nurion's build
#   (N/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2.tar.xz). Read-only for the run tree; ORCA is unpacked in node /tmp.
#   sbatch -p <idle> -o <B>/d1_scratch/queue/relaylog/probe2_%j.out probe2.slurm
#SBATCH --job-name=d1p0b
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
set -u
B=/gpfs/tmp_cpu2/yeseo1ee/d1
N=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction/D1_build/nurion
U=/home1/yeseo1ee/orca_6_1_1_avx2
sec() { echo; echo "=== $*"; }
sec "host"; hostname; date -Is; echo "partition=${SLURM_JOB_PARTITION:-?} job=${SLURM_JOB_ID:-?}"

sec "GPFS mounts as seen here"
findmnt -T /gpfs/tmp_cpu2/yeseo1ee -o TARGET,SOURCE,FSTYPE,OPTIONS 2>&1 | cut -c1-220
findmnt -T /gpfs/home1/yeseo1ee -o TARGET,SOURCE,FSTYPE,OPTIONS 2>&1 | cut -c1-220
grep -E 'gpfs|nfs' /proc/mounts | cut -c1-220 | head -10
df -Pk /gpfs/tmp_cpu2/yeseo1ee /gpfs/home1/yeseo1ee 2>&1
stat -f -c 'type=%T bsize=%S blocks=%b free=%f files=%c ffree=%d' /gpfs/tmp_cpu2/yeseo1ee 2>&1

sec "quota tools"
for t in quota repquota mmlsquota mmrepquota lfs; do printf '%-10s %s\n' "$t" "$(command -v $t 2>/dev/null || echo -)"; done
command -v quota >/dev/null && { timeout 60 quota -u "$USER" -w -p 2>&1 | head -10; echo "quota rc=$?"; timeout 60 quota -u "$USER" -w -p -f /gpfs/tmp_cpu2 2>&1 | head -5; }
ls /usr/lpp/mmfs/bin 2>/dev/null | grep -iE 'quota|df' | head
timeout 60 /usr/lpp/mmfs/bin/mmlsquota -u "$USER" -Y gpfs 2>&1 | head -3; echo "mmlsquota rc=$?"
ls -la /var/mmfs 2>&1 | head -3
for f in /gpfs/.quota* /gpfs/tmp_cpu2/.quota* /etc/motd; do [ -e "$f" ] && ls -la "$f"; done 2>/dev/null
grep -il quota /etc/profile.d/*.sh 2>/dev/null | head

sec "ORCA identity: UBAI install vs Nurion tar (all files, sha256)"
O=/tmp/d1p0b.$USER.$SLURM_JOB_ID; mkdir -p "$O"
t0=$(date +%s)
tar -xJf "$N/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2.tar.xz" -C "$O"
D=$(ls -d "$O"/orca_* | head -1); echo "unpacked $(du -sh "$D" | cut -f1) in $(( $(date +%s) - t0 )) s: $D"
( cd "$D" && find . -type f -print0 | sort -z | xargs -0 -P 8 -n 50 sha256sum | sort -k2 ) > "$O/nurion.sha"
( cd "$U" && find . -type f -print0 | sort -z | xargs -0 -P 8 -n 50 sha256sum | sort -k2 ) > "$O/ubai.sha"
( cd "$D" && find . -type l -printf '%p -> %l\n' | sort ) > "$O/nurion.lnk"
( cd "$U" && find . -type l -printf '%p -> %l\n' | sort ) > "$O/ubai.lnk"
echo "files: nurion $(wc -l < "$O/nurion.sha")  ubai $(wc -l < "$O/ubai.sha")   links: nurion $(wc -l < "$O/nurion.lnk")  ubai $(wc -l < "$O/ubai.lnk")"
echo "sha256 diff lines (first 20):"; diff "$O/nurion.sha" "$O/ubai.sha" | head -20; echo "diff total: $(diff "$O/nurion.sha" "$O/ubai.sha" | grep -c '^[<>]')"
echo "link diff:"; diff "$O/nurion.lnk" "$O/ubai.lnk" | head -10
sha256sum "$O/nurion.sha" "$O/ubai.sha" | cut -c1-16
mkdir -p "$B/d1_run/ubai/premigration"; cp "$O/nurion.sha" "$B/d1_run/ubai/premigration/orca_nurion_tar.sha256"; cp "$O/ubai.sha" "$B/d1_run/ubai/premigration/orca_ubai_install.sha256"
rm -rf "$O"

sec "compilers and modules (for the autodE extension build)"
gcc --version 2>&1 | head -1; g++ --version 2>&1 | head -1; gfortran --version 2>&1 | head -1
type module >/dev/null 2>&1 && module -t avail 2>&1 | grep -iE '^(gcc|python|compiler)' | head -20
ls /home1/yeseo1ee/miniconda3/bin/conda && /home1/yeseo1ee/miniconda3/bin/conda --version
timeout 20 curl -sI https://conda.anaconda.org/conda-forge/linux-64/repodata.json 2>&1 | head -1
date -Is
