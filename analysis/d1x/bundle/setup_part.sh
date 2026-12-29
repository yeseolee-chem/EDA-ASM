#!/bin/bash
# analysis/d1x/bundle/setup_part.sh - D1X bundle (README.txt): queues of D1XALL (tfa) and D1XREST (tfr) for part K of parts.csv.
# The prep of both calculations as registered; every block of another part is marked done in this queue (chunks and token stage,
# text "PART<n> d1xb"), as D1XALL leaves the rows of D1XTF to it; W_RUN 9 for both; then the watch worker, which keeps 9 workers
# in the queue and itself works as the tenth (analysis/d1x/tfa_watch/watch.slurm).
set -uo pipefail
ROOT=${1:?root}; K=${2:?part}; H=$ROOT/home; T=$ROOT/tmp; D=$T/d1x; WT=$H/projects/eda-asm-prediction-d1x; P=$ROOT/parts.csv
die() { echo "STOP: $*"; exit 3; }
[[ $K =~ ^[1-5]$ ]] || die "part must be 1-5, not $K"
[ -e "$ROOT/.marks/tested" ] || die "install.sh has not finished"
if [ -e "$D/PART" ]; then
    [ "$(cat "$D/PART")" = "$K" ] || die "this folder runs part $(cat "$D/PART"), not $K"
else
    mkdir -p "$D/tfa/logs" "$D/tfr/logs" "$D/tfa/ctl" "$D/tfr/ctl"
    (cd "$WT" && export WT && source analysis/d1x/tfa/jobs/env_all.sh && step rx all_run.py check && step rx all_run.py prep) || die "D1XALL prep"
    (cd "$WT" && export WT && source analysis/d1x/tfr/jobs/env_rest.sh && step rx rest_run.py check && step rx rest_run.py prep) || die "D1XREST prep"
    for c in tfa tfr; do
        [ $c = tfa ] && L=$WT/analysis/d1x/tfa/results/rows_all.csv.gz || L=$WT/analysis/d1x/tfr/results/rows_rest.csv.gz
        Q=$D/$c/queue/done; n=0; m=0
        while read -r b k; do
            [ "$k" = "$K" ] && { m=$((m + 1)); continue; }
            for ch in $(zcat "$L" | awk -F, -v b="$b" 'NR == 1 {for (i = 1; i <= NF; i++) h[$i] = i; next} $h["block"] == b {print $h["chunk"]}' | sort -un); do
                echo "PART$k d1xb" > "$Q/chunk-$ch"; touch -d '2026-12-01 00:00' "$Q/chunk-$ch"; n=$((n + 1))
            done
            echo "PART$k d1xb" > "$Q/tokens-$b"; touch -d '2026-12-01 00:00' "$Q/tokens-$b"
        done < <(awk -F, -v c=$c 'NR > 1 && $1 == c {print $2, $3}' "$P")
        echo "$c: $m blocks of part $K, $n chunks of other parts marked done"
        echo 9 > "$D/$c/ctl/W_RUN"
    done
    echo "$K" > "$D/PART"
fi
for f in "$D"/tfa/ctl/STOP "$D"/tfr/ctl/STOP "$D"/tfa/ctl/HOLD "$D"/tfr/ctl/HOLD; do      # a start again: the file that stopped it goes first
    [ ! -e "$f" ] || die "$f is still there: $(cat "$f") | find the reason, remove the file, then submit again"
done
if [ -z "$(squeue -h -u "$USER" -n d1all_watch -t PD,R -o %A)" ]; then
    rm -f "$D"/tfa/ctl/bad_nodes/* "$D"/tfr/ctl/bad_nodes/*                                # and the marks of bad nodes start from zero
    out=$(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C WT="$WT" sbatch --parsable -p cpu1,cpu2 --exclude=n116 \
          "$WT/analysis/d1x/tfa_watch/watch.slurm" 2>&1) || die "watch worker not submitted: $out"
    echo "watch worker $out submitted: it submits the 9 workers and works as the tenth"
else
    echo "a watch worker is already in the queue"
fi
echo "SETUP OK part $K"
