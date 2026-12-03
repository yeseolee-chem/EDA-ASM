#!/bin/bash
#SBATCH --job-name=d1x_probe
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/logs/%x_%j.out
# analysis/d1x/jobs/probe.slurm — D1X fact probe before S0 (read-only; writes only $X/probe). Submit from the repo root.
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1
X=/gpfs/tmp_cpu2/yeseo1ee/d1x
O=$X/probe
REPO=$(pwd)
mkdir -p "$O"
PY=$B/home01/d1_env/venv/bin/python
EDA=$B/home01/d1_env/EDA-ASM
exec > "$O/probe.txt" 2>&1
echo "## date host"; date; hostname; echo "repo $REPO $(git -C "$REPO" rev-parse HEAD)"
echo "## allocation commands"
for c in sacctmgr sshare sreport sbalance my_quota mmlsquota lfs; do printf '%s: ' "$c"; command -v "$c" || echo none; done
echo "## sacctmgr assoc"; sacctmgr -n -P show assoc user="$USER" format=Cluster,Account,User,Partition,QOS,GrpTRESMins,MaxTRESMins,GrpTRESRunMins,GrpJobs,MaxJobs,MaxSubmit 2>&1 | head -20
echo "## sacctmgr user"; sacctmgr -n -P show user "$USER" withassoc format=User,DefaultAccount,Account,Partition 2>&1 | head -20
echo "## qos"; sacctmgr -n -P show qos format=Name,GrpTRESMins,MaxTRESMinsPerJob,MaxJobsPU,MaxSubmitPU,MaxWall 2>&1 | head -20
echo "## sshare"; sshare -U -l 2>&1 | head -20
echo "## sreport (core-hours, since 2026-09-01)"; sreport -n -P cluster AccountUtilizationByUser user="$USER" start=2026-09-01 end=now -t hours 2>&1 | head -20
echo "## sacct CPU hours since 2026-11-01 (sum of CPUTimeRAW of finished jobs)"
sacct -X -n -P -u "$USER" -S 2026-11-01 -o CPUTimeRAW 2>/dev/null | awk '{s+=$1} END {printf "%.0f core-h\n", s/3600}'
echo "## du (GB) user trees"
du -s -BG "$(realpath /home1/yeseo1ee)" /gpfs/tmp_cpu2/yeseo1ee 2>/dev/null
echo "## du per tmp_cpu2 top dir (GB, top 30)"; du -s -BG /gpfs/tmp_cpu2/yeseo1ee/* 2>/dev/null | sort -n | tail -30
echo "## D1 base"; ls -la "$B" "$B/home01" "$B/home01/d1_env" 2>&1 | head -60
echo "## D1 venv versions"
"$PY" - <<'EOF' 2>&1
import sys, importlib
print("python", sys.version.split()[0], sys.executable)
for m in ("rdkit", "numpy", "scipy", "networkx", "pandas", "yaml", "autode"):
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"), getattr(mod, "__file__", ""))
    except Exception as e:
        print(m, "IMPORT FAIL", e)
for m in ("cconf_gen", "ade_dihedrals", "ade_rb_opt"):
    try:
        mod = importlib.import_module(m); print(m, "ok", mod.__file__)
    except Exception as e:
        print(m, "IMPORT FAIL", e)
EOF
echo "## autodE git"; git -C "$B/home01/d1_env/autodE" rev-parse HEAD 2>&1; git -C "$B/home01/d1_env/autodE" describe --tags 2>&1
echo "## xtb"; "$B/home01/d1_env/xtb-6.7.1/bin/xtb" --version 2>&1 | grep -i "version" | head -3
echo "## orca"; ls -la /home1/yeseo1ee/orca_6_1_1_avx2/orca 2>&1; strings /home1/yeseo1ee/orca_6_1_1_avx2/orca 2>/dev/null | grep -m3 "6\.1\.1"
echo "## openmpi"; ls "$B/home01/d1_env/openmpi-4.1.8f/bin/" 2>&1 | head; "$B/home01/d1_env/openmpi-4.1.8f/bin/ompi_info" --version 2>&1 | head -2
echo "## EDA-ASM checkout"; git -C "$EDA" rev-parse HEAD 2>&1; git -C "$EDA" status --short 2>&1 | head
echo "## Si tables (D1 import root vs this worktree)"
for f in analysis/espley_xtb_repro/fragmenter.py analysis/b3lyp_full/build_strategy/graph/fragmenter.py label_true/scripts/_common.py label_true/scripts/stage3_parse.py; do
  echo "-- $f"; grep -n '"Si"' "$EDA/$f" 2>&1 | head; sha256sum "$EDA/$f" "$REPO/$f" 2>&1
done
echo "## pilot code sha256 (D1 import root)"; sha256sum "$EDA"/D1_build/d1_autode_pilot/*.py 2>&1
echo "## run tree files"; ls -la "$B/d1_run" | head -80; git -C "$B/d1_run" rev-parse HEAD; git -C "$B/d1_run" status --short | head -40
echo "## notes"; ls -la "$B/notes" "$B/notes/claude_memory" 2>&1 | head -40
echo "## ledger"; ls -la "$B/home01/d1_ledger" 2>&1 | head; ls "$B/home01/d1_ledger/summary" 2>&1 | head -5; ls "$B/home01/d1_ledger/summary" 2>&1 | wc -l
echo "## harvested.tsv head"; head -3 "$B/home01/d1_ledger/harvested.tsv" 2>&1; wc -l "$B/home01/d1_ledger/harvested.tsv" 2>&1
echo "## one summary tar listing"; t=$(ls "$B/home01/d1_ledger/summary"/*.small.tar 2>/dev/null | head -1); echo "$t"; tar -tf "$t" 2>&1 | head -40
echo "## D1LADDER"; ls -la /gpfs/tmp_cpu2/yeseo1ee/d1_ladder/Q_keys.parquet /gpfs/tmp_cpu2/yeseo1ee/d1_ladder/refs_cr2.parquet /gpfs/tmp_cpu2/yeseo1ee/d1_ladder/labels_d1_cr2.json 2>&1
echo "## d1_pair jobs"; ls /gpfs/tmp_cpu2/yeseo1ee/d1_pair/d1_jobs 2>&1 | wc -l
echo "## reactot rdkit"
source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh; conda activate reactot
python -c "import rdkit, numpy, pandas, pyarrow, networkx; print('reactot rdkit', rdkit.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'pyarrow', pyarrow.__version__, 'networkx', networkx.__version__)" 2>&1
echo "## d1-dataset extraction + sha256 -c"
rm -rf "$O/ds"; mkdir -p "$O/ds"
git -C "$REPO" archive origin/d1-dataset D1_build/dataset | tar -x -C "$O/ds" && (cd "$O/ds/D1_build/dataset" && sha256sum -c SHA256SUMS 2>&1 | tail -40; ls -la)
echo "## done $(date)"
