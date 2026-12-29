#!/bin/bash
# analysis/d1x/bundle/install.sh - D1X bundle (README.txt): unpack payload/ into $ROOT and move every path of the build account
# into $ROOT: /gpfs/home1/yeseo1ee and /home1/yeseo1ee -> $ROOT/home, /gpfs/tmp_cpu2/yeseo1ee -> $ROOT/tmp (text files and
# symlinks). Then a git repository for the code (the workers check that their files are committed), SHA256SUMS of tfa, tfr and ez
# again, and short runs of every program. Every stage leaves a mark in $ROOT/.marks, so a second run goes on where it stopped.
set -uo pipefail
ROOT=${1:?root}; NC=${SLURM_CPUS_PER_TASK:-4}
[[ $ROOT =~ ^/[A-Za-z0-9/._-]+$ ]] || { echo "STOP: the folder name $ROOT has characters this script does not handle"; exit 3; }
M=$ROOT/.marks; H=$ROOT/home; T=$ROOT/tmp; WT=$H/projects/eda-asm-prediction-d1x
mkdir -p "$M"
say() { echo "== $* $(date '+%F %T')"; }
die() { echo "STOP: $*"; exit 3; }
done_() { [ -e "$M/$1" ]; }
mark() { date '+%F %T' > "$M/$1"; }
rew() {     # stdin: NUL separated files; old prefixes -> placeholders -> new (the new root may itself hold an old prefix)
    xargs -0 -r -n 200 -P "$NC" sed -i -e 's|/gpfs/home1/yeseo1ee|@@D1XB_H@@|g' -e 's|/gpfs/tmp_cpu2/yeseo1ee|@@D1XB_T@@|g' \
        -e 's|/home1/yeseo1ee|@@D1XB_H@@|g' -e "s|@@D1XB_H@@|$H|g" -e "s|@@D1XB_T@@|$T|g"
}
newpath() { sed -e 's|^/gpfs/home1/yeseo1ee|@@D1XB_H@@|' -e 's|^/gpfs/tmp_cpu2/yeseo1ee|@@D1XB_T@@|' -e 's|^/home1/yeseo1ee|@@D1XB_H@@|' \
                -e "s|^@@D1XB_H@@|$H|" -e "s|^@@D1XB_T@@|$T|" <<< "$1"; }

if ! done_ unpacked; then
    say "check payload"
    (cd "$ROOT/payload" && sha256sum -c --quiet SHA256SUMS) || die "payload files differ from payload/SHA256SUMS (copy the zip again)"
    for f in "$ROOT"/payload/*.tar.gz; do
        say "unpack $(basename "$f")"
        if command -v pigz > /dev/null; then pigz -dc -p "$NC" "$f"; else gzip -dc "$f"; fi | tar -xf - -C "$ROOT" || die "unpack $f"
    done
    find "$H" "$T" -type d ! -perm -u+w -exec chmod u+w {} + && echo "folders made writable for the owner (some came read-only)"
    mark unpacked
fi

if ! done_ moved; then
    say "move paths: text files"
    grep -rIlZF -e /gpfs/home1/yeseo1ee -e /gpfs/tmp_cpu2/yeseo1ee -e /home1/yeseo1ee "$H" "$T" 2> /dev/null | rew
    say "move paths: links"
    find "$H" "$T" -type l -print0 | while IFS= read -r -d '' l; do
        t=$(readlink "$l"); n=$(newpath "$t"); [ "$n" = "$t" ] || ln -sfn "$n" "$l"
    done
    if [[ $ROOT != *yeseo1ee* ]]; then                            # (a test install of the build account holds the name itself)
        left=$(grep -rIlF -e /gpfs/home1/yeseo1ee -e /gpfs/tmp_cpu2/yeseo1ee -e /home1/yeseo1ee "$H" "$T" 2> /dev/null | head -3)
        [ -z "$left" ] || die "old paths left in $left"
    fi
    mark moved
fi

if ! done_ site; then
    say "conda activate, user site, OpenMPI prefix, node names"
    mkdir -p "$H/miniconda3/etc/profile.d"
    cat > "$H/miniconda3/etc/profile.d/conda.sh" << EOF
# D1X bundle: only 'conda activate <env>' of the build account's miniconda3, for the envs in $H/miniconda3/envs
conda() {
    [ "\${1:-}" = activate ] || { echo "conda (D1X bundle): only activate" >&2; return 1; }
    local p=$H/miniconda3/envs/\${2:-base}
    [ -x "\$p/bin/python" ] || { echo "conda (D1X bundle): no env \$p" >&2; return 1; }
    export CONDA_PREFIX=\$p CONDA_DEFAULT_ENV=\${2:-base} PATH=\$p/bin:\$PATH
    local f; for f in "\$p"/etc/conda/activate.d/*.sh; do [ -r "\$f" ] && . "\$f"; done; return 0
}
EOF
    # the packages that the build account has in ~/.local (xgboost) stay in front of site-packages, as a user site is
    echo "import sys; sys.path.insert(0, '$H/.local/lib/python3.10/site-packages')" > "$H/miniconda3/envs/reactot/lib/python3.10/site-packages/zz_d1xb_user_site.pth"
    E=$T/d1/d1_run/nurion/env.sh
    grep -q OPAL_PREFIX "$E" || printf '%s\n' 'export OPAL_PREFIX=$MPI_ROOT   # D1X bundle: OpenMPI built for another folder' >> "$E"
    if ! scontrol show node n116 > /dev/null 2>&1; then              # the workers leave out n116 of UBAI; take a node that exists
        x=$(sinfo -h -N -p cpu1,cpu2 -o %N | sort -u | tail -1)
        [ -n "$x" ] || die "no node in cpu1, cpu2"
        sed -i "s/\bn116\b/$x/g" "$WT/analysis/d1x/tfa/jobs/work.slurm" "$WT/analysis/d1x/tfr/jobs/work.slurm" "$WT/analysis/d1x/tfa_watch/watch.slurm" "$WT/analysis/d1x/tfa_watch/lib.sh" "$ROOT/setup_part.sh"
        echo "n116 does not exist here: $x is left out instead"
    fi
    mark site
fi

if ! done_ git; then
    say "git repository of the code"
    cd "$WT" || die "no $WT"
    rm -rf .git; git init -q && git add -A -f . && git -c user.name=d1xb -c user.email=d1xb@localhost commit -qm "D1X bundle: code of $(cat "$ROOT/SOURCE_HEAD") moved to $ROOT" || die "git"
    for s in analysis/d1x/tfa/SHA256SUMS analysis/d1x/tfr/SHA256SUMS analysis/d1x/ez/SHA256SUMS; do
        awk '{print $2}' "$s" | while read -r f; do sha256sum "$f"; done > "$s.new" && mv "$s.new" "$s" || die "$s"
    done
    git add -A -f . && git -c user.name=d1xb -c user.email=d1xb@localhost commit -qm "D1X bundle: SHA256SUMS for the moved paths" || die "git"
    git log --oneline | cat
    mark git
fi

if ! done_ tested; then
    say "programs"
    W=$T/d1xb_check; rm -rf "$W"; mkdir -p "$W"
    (source "$T/d1/d1_run/nurion/env.sh"
     "$D1_PY" -c 'import autode, rdkit, networkx, numpy; print("d1 venv: autode", autode.__version__)' || exit 1
     xtb --version 2>&1 | grep -m1 -i 'version' || exit 1
     mpirun --version 2>&1 | head -1 || exit 1
     cd "$W" && printf '! XTB2 ALPB(water)\n%%pal nprocs 2 end\n* xyz 0 1\nO 0.000 0.000 0.000\nH 0.000 0.000 0.960\nH 0.930 0.000 -0.240\n*\n' > w.inp
     timeout 600 "$ORCA_BIN" w.inp > w.out 2>&1; grep -q 'ORCA TERMINATED NORMALLY' w.out && echo "ORCA + xtb + OpenMPI: ok" || { tail -20 w.out; exit 1; }
    ) || die "D1 environment (autodE, xtb, OpenMPI, ORCA)"
    (source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate reactot || exit 1
     python -c 'import pandas, numpy, rdkit, yaml, networkx, scipy; print("reactot: pandas", pandas.__version__)') || die "reactot"
    "$T/espley_rev5/venv/bin/python" -c 'import tblite, xgboost, sklearn, pyarrow; print("venv5: xgboost", xgboost.__version__)' || die "venv5"
    (cd "$WT" && export WT && source analysis/d1x/tfa/jobs/env_all.sh > /dev/null && rx all_run.py check) || die "all_run.py check"
    (cd "$WT" && export WT && source analysis/d1x/tfr/jobs/env_rest.sh > /dev/null && rx rest_run.py check) || die "rest_run.py check"
    rm -rf "$W"
    mark tested
fi

if done_ tested && [ -d "$ROOT/payload" ] && [ "${D1XB_KEEP_PAYLOAD:-0}" != 1 ]; then
    rm -rf "$ROOT/payload" && echo "payload/ removed (unzip again for a new install)"
fi
say "INSTALL OK"
