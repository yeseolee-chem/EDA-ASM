#!/bin/bash
# ubai/probe.slurm — P0: what the UBAI compute environment gives a D1 worker (read-only for the run tree).
#   node /tmp (type, size, a 5 GB write), memory cgroup, CPU model, quota tool, scheduler tools, MPI, xtb,
#   Nurion's ORCA build (shared_openmpi418) against UBAI OpenMPI 4.1.7a1 (ldd only), PyPI reachability.
#   sbatch -p cpu1 (and again -p cpu2) -o <B>/d1_scratch/queue/relaylog/probe_%j.out probe.slurm
#SBATCH --job-name=d1p0
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G
set -u
B=/gpfs/tmp_cpu2/yeseo1ee/d1
N=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction/D1_build/nurion
sec() { echo; echo "=== $*"; }
sec "host"; hostname; date -Is; echo "partition=${SLURM_JOB_PARTITION:-?} job=${SLURM_JOB_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?}"
lscpu | grep -E 'Model name|^Socket|Core\(s\) per socket|Thread\(s\) per core|^CPU\(s\)|Flags' | sed 's/Flags:.*\(avx512[a-z]*\).*/Flags: ... \1 .../' | cut -c1-160
free -g | head -2
sec "/tmp and /dev/shm"; findmnt -no TARGET,FSTYPE,SIZE,AVAIL,USED /tmp 2>&1; findmnt -no TARGET,FSTYPE,SIZE,AVAIL /dev/shm 2>&1; df -Pk /tmp /dev/shm
T=/tmp/d1p0.$USER.$SLURM_JOB_ID; mkdir -p "$T" && { /usr/bin/time -f "5GB write %e s" dd if=/dev/zero of="$T/x" bs=1M count=5120 conv=fsync status=none; ls -la "$T/x"; rm -rf "$T"; echo "write+delete ok"; } || echo "cannot write /tmp"
ls -d /tmp/d1* 2>/dev/null | head; echo "TMPDIR=${TMPDIR:-unset}"
sec "memory cgroup"; cat /proc/self/cgroup
for f in /sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID}/memory.limit_in_bytes /sys/fs/cgroup/system.slice/slurmstepd.scope/job_${SLURM_JOB_ID}/memory.max; do [ -f "$f" ] && echo "$f = $(cat "$f")"; done
grep -rl "job_${SLURM_JOB_ID}" /sys/fs/cgroup 2>/dev/null | head -3
sec "quota tool"; ls -la /usr/lpp/mmfs/bin/mmlsquota 2>&1
timeout 60 /usr/lpp/mmfs/bin/mmlsquota -u "$USER" -Y gpfs; echo "rc=$?"
timeout 60 /usr/lpp/mmfs/bin/mmlsquota --block-size M; echo "rc=$?"
sec "scheduler tools"; which squeue sinfo sbatch scontrol; squeue -h -u "$USER" -o '%A %j %t' | head -3; echo "squeue rc=${PIPESTATUS[0]}"; sbatch --test-only --time=00:01:00 -p "${SLURM_JOB_PARTITION:-cpu2}" --wrap true 2>&1 | head -2
sec "limits"; ulimit -s; ulimit -n
sec "MPI"; /usr/mpi/gcc/openmpi-4.1.7a1/bin/mpirun --version 2>&1 | head -2; ls /usr/mpi/gcc/openmpi-4.1.7a1/lib64/libmpi.so* 2>&1
sec "xtb"; "$B/home01/d1_env/xtb-6.7.1/bin/xtb" --version 2>&1 | grep -m1 -i version; sha256sum "$B/home01/d1_env/xtb-6.7.1/bin/xtb" /home1/yeseo1ee/xtb-dist/bin/xtb | cut -c1-16
sec "Nurion ORCA build (ldd only, unpacked in node /tmp)"
O=/tmp/d1p0orca.$USER.$SLURM_JOB_ID; mkdir -p "$O"
if tar -xJf "$N/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2.tar.xz" -C "$O" 2>&1 | tail -2; then
  D=$(ls -d "$O"/orca_* | head -1); du -sh "$D"
  export LD_LIBRARY_PATH=/usr/mpi/gcc/openmpi-4.1.7a1/lib64:$D:${LD_LIBRARY_PATH:-}
  for b in orca orca_scf_mpi orca_leanscf_mpi orca_scfresp_mpi orca_prop_mpi orca_startup_mpi; do echo "-- $b"; ldd "$D/$b" 2>&1 | grep -E 'not found|libmpi|libopen' ; done
  "$D/orca" 2>&1 | grep -m2 -iE 'version|program' || true
fi
rm -rf "$O"
sec "UBAI ORCA build"; ldd /home1/yeseo1ee/orca_6_1_1_avx2/orca_scf_mpi 2>&1 | grep -E 'not found|libmpi' | head -3; echo "(static build if nothing listed)"
sec "PyPI reachability"; timeout 20 curl -sI https://pypi.org/simple/ 2>&1 | head -1 || echo "no internet"
sec "python"; /home1/yeseo1ee/miniconda3/envs/reactot/bin/python --version
date -Is
