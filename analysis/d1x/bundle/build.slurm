#!/bin/bash
#SBATCH --job-name=d1xb_build
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1xb/logs/%x_%j.out
# analysis/d1x/bundle/build.slurm - D1X bundle (README.txt): one zip with everything the D1XALL and D1XREST workers read on this
# account (programs, environments, data, the code at HEAD), so that another account of the same kind runs one part of parts.csv.
# Paths are kept as they are here (home/ = /gpfs/home1/yeseo1ee, tmp/ = /gpfs/tmp_cpu2/yeseo1ee); install.sh moves them.
set -uo pipefail
# REUSE=1 (sbatch --export=ALL,REUSE=1): the three big parts (ORCA, environments, data) come unchanged from the last d1xb.zip and only
# the code and the scripts are new, so that a change of the code does not change the tested programs.
WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x; H=/home1/yeseo1ee; T=/gpfs/tmp_cpu2/yeseo1ee
OUT=$T/d1xb; S=$OUT/stage/d1xb; NC=${SLURM_CPUS_PER_TASK:-4}; B=$WT/analysis/d1x/bundle
die() { echo "STOP: $*"; exit 3; }
say() { echo "== $* $(date '+%F %T')"; }
cd "$WT" || die "no $WT"
[ -z "$(git status --short -- analysis/d1x/bundle analysis/d1x/tfa_watch analysis/d1x/tfa/SHA256SUMS analysis/d1x/tfr/SHA256SUMS)" ] || die "bundle or watch files are not committed"
L=analysis/d1x/tfr/results/rows_rest.csv.gz
[ -s "$L" ] || die "$L is missing: the D1XREST prep job has not run"
want=$(grep -o '"rows_sha256": "[0-9a-f]*"' analysis/d1x/tfr/rules_rest.json | cut -d'"' -f4)
[ "$(zcat "$L" | sha256sum | cut -d' ' -f1)" = "$want" ] || die "$L is not the registered list"
if [ "${REUSE:-0}" = 1 ]; then
    say "big parts of the last zip"; rm -rf "$OUT/keep"; mkdir -p "$OUT/keep"
    unzip -q -j "$OUT/d1xb.zip" "d1xb/payload/*" -d "$OUT/keep" && (cd "$OUT/keep" && sha256sum -c SHA256SUMS) || die "last zip"
fi
chmod -R u+w "$OUT/stage" "$OUT/test" 2> /dev/null; rm -rf "$OUT/stage" "$OUT/test" "$OUT/d1xb.zip"; mkdir -p "$S/payload"     # an earlier zip and test folder go first (quota)
pack() {    # gzip (compute nodes have no pigz); the three big parts run side by side
    local n=$1; shift; say "pack $n"; tar -cf - "$@" | gzip -6 > "$S/payload/$n.tar.gz"
    local r=("${PIPESTATUS[@]}"); [ "${r[0]}" = 0 ] && [ "${r[1]}" = 0 ] && say "packed $n" || { echo "FAILED pack $n: tar ${r[0]}, gzip ${r[1]}"; return 1; }
}
jobs_=()
if [ "${REUSE:-0}" = 1 ]; then mv "$OUT/keep/"{home_orca,home_envs,tmp_data}.tar.gz "$S/payload/" && rm -rf "$OUT/keep" || die "big parts"; else
pack home_orca -C "$H" --transform 's|^|home/|S' orca_6_1_1_avx2 & jobs_+=($!)
pack home_envs -C "$H" --transform 's|^|home/|S' miniconda3/envs/reactot .local/lib/python3.10/site-packages xtb-dist & jobs_+=($!)
E=d1/home01/d1_env; R=d1/d1_run
pack tmp_data -C "$T" --transform 's|^|tmp/|S' $E/python-3.9.5 $E/venv $E/autodE $E/xtb-6.7.1 $E/openmpi-4.1.8f \
    $E/EDA-ASM/D1_build/d1_autode_pilot $E/EDA-ASM/analysis/espley_xtb_repro $E/EDA-ASM/label_true/scripts d1/d1_autode_pilot \
    $(cd "$T" && find $R -maxdepth 1 -type f) $R/nurion $R/ubai/bin \
    g2r/ts_templates g2r/lf/X182_lf.parquet g2r/jobs d1x/ez/donors.csv \
    espley_rev5/venv espley_xtb/xtb_features_g1.parquet d1_pair/d1_snapshot_d573111e d1_pair/fu2/splits & jobs_+=($!)
fi
say "pack home_code"
git archive --format=tar --prefix=home/projects/eda-asm-prediction-d1x/ HEAD > "$OUT/stage/code.tar" || die "git archive"
x=(analysis/d1x/tfa/results/pool.csv.gz analysis/d1x/tfa/results/pool_rest.csv.gz)
for f in analysis/d1x/tfr/results/rows_rest.csv.gz analysis/d1x/tfr/results/count_rest.csv; do git cat-file -e HEAD:"$f" 2> /dev/null || x+=("$f"); done
tar -rf "$OUT/stage/code.tar" -C /gpfs/home1/yeseo1ee --transform 's|^|home/|S' "${x[@]/#/projects/eda-asm-prediction-d1x/}" || die "untracked files"
gzip -6 -c "$OUT/stage/code.tar" > "$S/payload/home_code.tar.gz" && rm "$OUT/stage/code.tar" || die "pack code"
for j in "${jobs_[@]}"; do wait "$j" || die "pack (see FAILED above)"; done
cp "$B"/{start.slurm,install.sh,setup_part.sh,test_part.sh,README.txt,parts.csv} "$S/" || die "bundle files"
git rev-parse HEAD > "$S/SOURCE_HEAD"
(cd "$S/payload" && sha256sum *.tar.gz > SHA256SUMS && cat SHA256SUMS)
say "zip"
rm -f "$OUT/d1xb.zip"; (cd "$OUT/stage" && zip -0 -r -q "$OUT/d1xb.zip" d1xb) || die "zip"
unzip -tq "$OUT/d1xb.zip" || die "zip test"
rm -rf "$OUT/stage"
ls -la "$OUT/d1xb.zip"; sha256sum "$OUT/d1xb.zip" | tee "$OUT/d1xb.zip.sha256"
say "BUILD OK"
