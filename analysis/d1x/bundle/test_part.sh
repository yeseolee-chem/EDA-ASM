#!/bin/bash
# analysis/d1x/bundle/test_part.sh - D1X bundle, test on the build account only: after install.sh, a list of 12 rows (6 cells of
# D1XALL block 18, a block of part 0) replaces rows_all.csv.gz in this test folder, and the registered worker runs it once from
# start to end (chunk, rebuild, status, token stage, pack, final) under strace. Every file that it opens, runs or looks at under the
# folders of the build account (outside this test folder) is listed in $ROOT/AUDIT.txt: there must be none.
set -uo pipefail
ROOT=${1:?root}; H=$ROOT/home; T=$ROOT/tmp; D=$T/d1x; WT=$H/projects/eda-asm-prediction-d1x
die() { echo "STOP: $*"; exit 3; }
[ -e "$ROOT/.marks/tested" ] || die "install.sh has not finished"
cd "$WT" || die "no $WT"
(source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate reactot || exit 1
 python - << 'EOF'
import gzip, hashlib, json
import pandas as pd
p = "analysis/d1x/tfa/results/rows_all.csv.gz"
R = pd.read_csv(p, dtype=str, keep_default_na=False)
R = R[R.block == "18"]
R = R[R.cell_id.isin(R.cell_id.drop_duplicates().head(6))].assign(block="0", chunk="0")
assert len(R) == 12 and R.cell_id.nunique() == 6
b = R.to_csv(index=False, lineterminator="\n").encode()
with open(p, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
    z.write(b)
q = json.load(open("analysis/d1x/tfa/rules_all.json"))
q.update(n_rows=12, n_cells=6, n_blocks=1, n_chunks=1, rows_sha256=hashlib.sha256(b).hexdigest())
json.dump(q, open("analysis/d1x/tfa/rules_all.json", "w"), indent=1)
print("test list: 12 rows of", sorted(R.core.unique()))
EOF
) || die "test list"
awk '{print $2}' analysis/d1x/tfa/SHA256SUMS | while read -r f; do sha256sum "$f"; done > s.new && mv s.new analysis/d1x/tfa/SHA256SUMS
git add -A -f . && git -c user.name=d1xb -c user.email=d1xb@localhost commit -qm "D1X bundle test: 12 rows" || die "git"
mkdir -p "$D/tfa/logs" "$D/tfa/ctl"
(export WT && source analysis/d1x/tfa/jobs/env_all.sh && step rx all_run.py prep) || die "prep"
echo 1 > "$D/tfa/ctl/W_RUN"
echo "== worker under strace $(date '+%F %T')"
CAP=0 LAST=10 strace -f -qq -o "$ROOT/strace.log" -e trace=open,openat,execve,stat,lstat,newfstatat,access,readlink,statx \
    bash "$WT/analysis/d1x/tfa/jobs/work.slurm" > "$ROOT/test_worker.out" 2>&1
echo "== worker rc $? $(date '+%F %T')"
grep -E '== next|chunk 0 |STOP|WORK END|block 0|tokens-0' "$ROOT/test_worker.out" | tail -20
ls "$D/tfa/queue/done"; cat "$D/tfa/ctl/STOP" 2> /dev/null
grep -oE '"(/gpfs/home1/yeseo1ee|/home1/yeseo1ee|/gpfs/tmp_cpu2/yeseo1ee)[^"]*"' "$ROOT/strace.log" | tr -d '"' | grep -vF "$ROOT" \
    | sort | uniq -c | sort -rn > "$ROOT/AUDIT.txt"
echo "== audit: $(wc -l < "$ROOT/AUDIT.txt") paths of the build account outside $ROOT (list in AUDIT.txt)"
head -40 "$ROOT/AUDIT.txt"
