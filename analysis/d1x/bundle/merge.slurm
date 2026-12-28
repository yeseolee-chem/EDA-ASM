#!/bin/bash
#SBATCH --job-name=d1xb_merge
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1xb/logs/%x_%j.out
# analysis/d1x/bundle/merge.slurm - D1X bundle (README.txt), on the build account: the results of one part into the queues here.
#   sbatch -p cpu1,cpu2 analysis/d1x/bundle/merge.slurm <d1xb_part<k>_results.tar.gz>      (the .sha256 next to it is checked)
# Every block of part k goes into tfa/bNN or tfr/bNN (the links of this account in run/g2ref stay); the done marks of its chunks and
# token stage replace "PART<k> d1xb" (their text is kept, "(part k, merged ...)" added). When no block of another part is left and
# every token stage is done, the final step of that calculation runs here: forms_all and tokens_all then hold all six parts.
set -uo pipefail
F=$(readlink -f "${1:?results tar.gz}"); WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x; D=/gpfs/tmp_cpu2/yeseo1ee/d1x
P=$WT/analysis/d1x/bundle/parts.csv; now=$(date '+%F %T')
die() { echo "STOP: $*"; exit 3; }
[ -s "$F" ] || die "no $F"
[ -s "$F.sha256" ] && { (cd "$(dirname "$F")" && sha256sum -c "$(basename "$F").sha256") || die "sha256 of $F"; }
X=/gpfs/tmp_cpu2/yeseo1ee/d1xb/in/$(basename "$F" .tar.gz); rm -rf "$X"; mkdir -p "$X" && tar -xzf "$F" -C "$X" || die "unpack $F"
k=$(tr -dc 0-9 < "$X/PART"); [[ $k =~ ^[1-5]$ ]] || die "no part number in the tar"
cat "$X/MANIFEST.txt"
while read -r c b; do
    s=$(printf '%s/b%02d' "$c" "$b"); Q=$D/$c/queue/done; I=$X/$c/queue/done
    [ $c = tfa ] && L=$WT/analysis/d1x/tfa/results/rows_all.csv.gz || L=$WT/analysis/d1x/tfr/results/rows_rest.csv.gz
    [ -d "$X/$s" ] || die "block $s of part $k is not in the tar"
    [ -e "$I/tokens-$b" ] && ! grep -q '^PART' "$I/tokens-$b" || die "the token stage of $s is not done in part $k"
    [ -e "$D/$s/MERGED" ] && { echo "$s merged before ($(cat "$D/$s/MERGED"))"; continue; }
    grep -q "^PART$k d1xb" "$Q/tokens-$b" 2> /dev/null || die "$Q/tokens-$b is not left to part $k here"
    cp -a "$X/$s/." "$D/$s/" || die "copy $s"
    n=0
    for ch in $(zcat "$L" | awk -F, -v b="$b" 'NR == 1 {for (i = 1; i <= NF; i++) h[$i] = i; next} $h["block"] == b {print $h["chunk"]}' | sort -un) tokens; do
        [ "$ch" = tokens ] && q=tokens-$b || q=chunk-$ch
        [ -e "$I/$q" ] && ! grep -q '^PART' "$I/$q" || die "$q of $s is not done in part $k"
        echo "$(cat "$I/$q") (part $k, merged $now)" > "$Q/$q"; n=$((n + 1))
    done
    echo "part $k $now from $(basename "$F")" > "$D/$s/MERGED"
    echo "$s: merged, $n marks"
done < <(awk -F, -v k="$k" 'NR > 1 && $3 == k {print $1, $2}' "$P")
for c in tfa tfr; do
    Q=$D/$c/queue/done
    [ $c = tfa ] && nb=25 || nb=27
    left=$(grep -l '^PART' "$Q"/tokens-* 2> /dev/null | wc -l); tok=$(ls "$Q" | grep -c '^tokens-')
    echo "$c: token stages done $tok of $nb, of other parts not merged yet $left"
    if [ "$left" -eq 0 ] && [ "$tok" -eq $nb ]; then
        rm -f "$Q/final"
        if [ $c = tfa ]; then (cd "$WT" && export WT && source analysis/d1x/tfa/jobs/env_all.sh && step rx all_run.py final) || die "final $c"
        else (cd "$WT" && export WT && source analysis/d1x/tfr/jobs/env_rest.sh && step rx rest_run.py final) || die "final $c"; fi
    fi
done
rm -rf "$X"
echo "MERGE OK part $k"
