#!/bin/bash
# ubai/install.slurm — P1: rebuild Nurion's D1 Python environment on UBAI (env_recipe/README_env.txt, nurion/install2.pbs).
#   Nurion: module python/3.9.5 -> isolated venv $D1_ENV_ROOT/venv (include-system-site-packages = false),
#           wheels only, one package per pip call, then autodE 1.4.5 editable from $D1_ENV_ROOT/autodE (gcc).
#   UBAI:   conda-forge python 3.9.5 at $D1_ENV_ROOT/python-3.9.5 (stands in for the module) -> same venv path,
#           every package pinned to the exact version listed in env_recipe/venv_packages.txt, --no-deps, then pip check.
#   Also (design §6 P1): Nurion autodE .so backup, TS template lib manifest, tests/ restored from d1_run git HEAD,
#   $B/d1_autode_pilot link (as install2.pbs step 5), outbox dir.
#   Idempotent: each step skips when its result is already there; verification always runs.
#   sbatch -p <idle> -o <B>/d1_scratch/queue/relaylog/install_%j.out install.slurm
#SBATCH --job-name=d1inst
#SBATCH --time=48:00:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G
set -uo pipefail
B=/gpfs/tmp_cpu2/yeseo1ee/d1
R=$B/d1_run
E=$B/home01/d1_env
PY0=$E/python-3.9.5
VENV=$E/venv
ADE=$E/autodE
PM=$R/ubai/premigration
LIST=$B/env_recipe/venv_packages.txt
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
say() { echo; echo "===== $* ($(date +%T)) ====="; }
FAIL=0
need() { if eval "$2"; then echo "  [OK]   $1"; else echo "  [FAIL] $1"; FAIL=$((FAIL+1)); fi; }
mkdir -p "$PM"
hostname; date -Is

say "0. template lib manifest and Nurion autodE build files (before anything touches the autodE tree)"
if [ ! -s "$PM/ts_template_lib.sha256" ]; then
    ( cd "$ADE/autode/transition_states/lib" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$PM/ts_template_lib.sha256.tmp" \
        && mv "$PM/ts_template_lib.sha256.tmp" "$PM/ts_template_lib.sha256"
fi
echo "  lib manifest: $(wc -l < "$PM/ts_template_lib.sha256") files"
if [ ! -s "$PM/autodE_tree_nurion.sha256" ]; then
    ( cd "$ADE" && find . -path ./autode/transition_states/lib -prune -o -path ./.git -prune -o -type f -print0 | sort -z | xargs -0 sha256sum ) \
        > "$PM/autodE_tree_nurion.sha256.tmp" && mv "$PM/autodE_tree_nurion.sha256.tmp" "$PM/autodE_tree_nurion.sha256"
fi
if [ ! -d "$PM/autodE_nurion_build" ]; then
    mkdir -p "$PM/autodE_nurion_build.tmp" && cp -p "$ADE"/*.so "$PM/autodE_nurion_build.tmp/" && mv "$PM/autodE_nurion_build.tmp" "$PM/autodE_nurion_build"
fi
ls -la "$PM/autodE_nurion_build"

say "1. base python 3.9.5 (conda-forge; Nurion used module python/3.9.5)"
if [ -x "$PY0/bin/python3.9" ]; then
    echo "  already there"
else
    source /home1/yeseo1ee/miniconda3/etc/profile.d/conda.sh
    conda create -y -q -p "$PY0" --override-channels -c conda-forge python=3.9.5 2>&1 | tail -5 || FAIL=$((FAIL+1))
    conda deactivate 2>/dev/null || true
fi
"$PY0/bin/python3.9" -c 'import sys,ssl,sqlite3,ctypes; print("  ", sys.version.replace("\n"," "), ssl.OPENSSL_VERSION)' || FAIL=$((FAIL+1))

say "2. isolated venv $VENV"
if [ -x "$VENV/bin/python" ]; then
    echo "  already there"
else
    "$PY0/bin/python3.9" -m venv "$VENV" || FAIL=$((FAIL+1))
fi
cat "$VENV/pyvenv.cfg"
source "$VENV/bin/activate"
python -c 'import sys; assert sys.prefix != sys.base_prefix; import site; print("   user site enabled:", site.ENABLE_USER_SITE, "· sys.path:", [p for p in sys.path if p])'

say "3. packages: exact versions of $LIST, wheels only, one per call, --no-deps (pip/setuptools/wheel first)"
pin() { awk -v n="$1" 'tolower($1) ~ "^"tolower(n)"==" {print $1; exit}' "$LIST"; }
for pkg in pip setuptools wheel; do
    s=$(pin "$pkg"); printf '  %-28s ' "$s"
    python -m pip install -q --only-binary=:all: --no-deps "$s" && echo OK || { echo FAIL; FAIL=$((FAIL+1)); }
done
for pkg in numpy scipy networkx PyYAML Cython rdkit \
           six python-dateutil pytz tzdata pandas \
           packaging pyparsing cycler kiwisolver fonttools pillow contourpy zipp importlib_resources matplotlib \
           cloudpickle loky; do
    s=$(pin "$pkg"); [ -n "$s" ] || { echo "  $pkg: not in $LIST"; FAIL=$((FAIL+1)); continue; }
    printf '  %-28s ' "$s"
    if python -m pip show -q "$pkg" >/dev/null 2>&1 && [ "$(python -m pip show "$pkg" 2>/dev/null | awk '/^Version:/{print $2}')" = "${s#*==}" ]; then
        echo "already"
    elif python -m pip install -q --only-binary=:all: --no-deps "$s" 2>/tmp/pip_$$.err; then
        echo OK
    else
        echo FAIL; tail -5 /tmp/pip_$$.err | sed 's/^/      /'; FAIL=$((FAIL+1))
    fi
    rm -f /tmp/pip_$$.err
done

say "4. autodE 1.4.5 editable from $ADE (Nurion: CC=gcc CXX=g++ pip install --no-build-isolation -e .)"
if type module >/dev/null 2>&1; then module load gcc/10.2.0 2>/dev/null && echo "  module gcc/10.2.0 loaded" || echo "  no gcc/10.2.0 module: system gcc"; fi
echo "  $(gcc --version | head -1)"
if python -c 'import autode, sys; sys.exit(0 if autode.__file__.startswith("'"$ADE"'/") else 1)' 2>/dev/null; then
    echo "  already installed from $ADE"
else
    ( cd "$ADE" && CC=gcc CXX=g++ python -m pip install -q --no-build-isolation --no-deps -e . 2>&1 | tail -15 ) || FAIL=$((FAIL+1))
fi
( cd "$ADE" && find . -path ./autode/transition_states/lib -prune -o -path ./.git -prune -o -type f -print0 | sort -z | xargs -0 sha256sum ) > "$PM/autodE_tree_after_install.sha256"
echo "  autodE tree changes by the install (expect only the 3 cpython-39 .so; added files marked >):"
diff "$PM/autodE_tree_nurion.sha256" "$PM/autodE_tree_after_install.sha256" | grep '^[<>]' | sed 's/^/    /' | head -30
( cd "$ADE/autode/transition_states/lib" && sha256sum -c --quiet "$PM/ts_template_lib.sha256" ) && echo "  template lib unchanged ($(ls "$ADE/autode/transition_states/lib" | wc -l) files)" || FAIL=$((FAIL+1))

say "5. tests/ from d1_run git HEAD (excluded from the outbox), link, dirs"
if [ ! -d "$R/tests" ]; then git -C "$R" checkout HEAD -- tests && echo "  restored tests/ ($(find "$R/tests" -type f | wc -l) files)" || FAIL=$((FAIL+1)); else echo "  tests/ already there"; fi
( cd "$R" && grep ' tests/' sha256sums.txt | sha256sum -c ) || FAIL=$((FAIL+1))
[ -L "$B/d1_autode_pilot" ] || ln -sfn "$E/EDA-ASM/D1_build/d1_autode_pilot" "$B/d1_autode_pilot"
echo "  link: $B/d1_autode_pilot -> $(readlink "$B/d1_autode_pilot")"
mkdir -p "$B/d1_scratch/outbox" "$B/d1_scratch/queue/relaylog" "$B/d1_scratch/queue/pbslog"

say "6. verification"
python -m pip check && echo "  pip check OK" || FAIL=$((FAIL+1))
python -m pip list --format=freeze 2>/dev/null | grep -vi '^autode==' | sort -f > "$PM/venv_ubai.txt"
grep -E '^[A-Za-z].*==' "$LIST" | awk '{print $1}' | grep -vi '^autode==' | sort -f > "$PM/venv_nurion.txt"
if diff "$PM/venv_nurion.txt" "$PM/venv_ubai.txt" >/dev/null; then echo "  [OK]   package set == Nurion ($(wc -l < "$PM/venv_ubai.txt") + autode)"; else echo "  [FAIL] package set differs:"; diff "$PM/venv_nurion.txt" "$PM/venv_ubai.txt" | sed 's/^/    /'; FAIL=$((FAIL+1)); fi
python -m pip freeze > "$PM/venv_pip_freeze.ubai.txt"; grep -i autode "$PM/venv_pip_freeze.ubai.txt" | sed 's/^/  freeze: /'
python - "$ADE" <<'PY' || FAIL=$((FAIL+1))
import importlib, os, sys
ade_root = sys.argv[1]
for m in ("numpy", "scipy", "networkx", "yaml", "Cython", "rdkit", "pandas", "matplotlib", "PIL", "loky", "cloudpickle"):
    mod = importlib.import_module(m); print(f"  {m:10s} {getattr(mod, '__version__', 'ok')}")
import autode as ade
print("  autodE", ade.__version__, ade.__file__)
assert ade.__version__ == "1.4.5" and ade.__file__.startswith(ade_root + "/")
for ext in ("cconf_gen", "ade_dihedrals", "ade_rb_opt"):
    e = importlib.import_module(ext); print(f"  ext {ext} {e.__file__}")
lib = os.path.join(os.path.dirname(ade.__file__), "transition_states", "lib")
n = len(os.listdir(lib)); print("  template lib", n); assert n == 10560
import site; assert not site.ENABLE_USER_SITE, "user site is on"
print("  python", sys.version.split()[0])
PY
need "python 3.9.5" "[ \"\$(python -c 'import sys;print(sys.version.split()[0])')\" = 3.9.5 ]"
need "isolated venv" "grep -q '^include-system-site-packages = false' '$VENV/pyvenv.cfg'"

say "result"
echo "FAIL=$FAIL"
exit $FAIL
