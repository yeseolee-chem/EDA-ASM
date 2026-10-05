#!/bin/bash
# install_env_host.sh — 이 서버에 D1 실행 환경을 만든다 (SPEC_D1_RUN §4.2).
# 저장소의 D1_build/d1_autode_pilot/install_env.sh 를 본뜨되 경로를 이 서버 값으로 바꾼 사본이다.
# 원본은 고치지 않는다.
#
#   bash install_env_host.sh            # 설치
#   bash install_env_host.sh --verify   # 검증만
#
# 계산 노드에서 실행한다 (로그인 노드에 상주 작업을 두지 않는다 — 스펙 §2).
# ORCA 는 사용자가 받아서 올려야 한다. 이 스크립트는 설치하지 않고 존재만 확인한다.
set -euo pipefail

RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
cfg() { python3 -c "import yaml;print(yaml.safe_load(open('$CONFIG'))$1)"; }

CONDA_SH="$(cfg "['conda_sh']")"
ENV_NAME="$(cfg "['conda_env']")"
VENV="$(cfg "['venv']")"
ORCA="$(cfg "['orca_bin']")"
XTB="$(cfg "['xtb_bin']")"

AUTODE_TAG="v1.4.5"
AUTODE_COMMIT="e7e71b33d8659fe921c16f877f9c1adddc4f9cff"   # tag v1.4.5 (같은 이름의 branch 와 다르다)
AUTODE_SRC="${AUTODE_SRC:-$RUN_DIR/_src/autodE}"

say() { echo "== $*"; }

verify() {
    say "검증"
    # shellcheck disable=SC1090
    [ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "$ENV_NAME"
    [ "$VENV" != "None" ] && [ -n "$VENV" ] && source "$VENV/bin/activate" || true
    python3 - <<'PY'
import importlib, sys
need = {"rdkit": "2022.09", "networkx": "3", "numpy": None, "pandas": None, "yaml": None, "scipy": None}
for m in need:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:10s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:10s} 없음 ({e})"); sys.exit(1)
import autode as ade
print(f"  autodE     {ade.__version__}")
assert ade.__version__ == "1.4.5", f"autodE 버전이 1.4.5 가 아니다: {ade.__version__}"
for ext in ("cconf_gen", "ade_dihedrals", "ade_rb_opt"):   # autodE 1.4.5 는 맨 위 이름으로 부른다 (conf_gen.py: from cconf_gen import v)
    importlib.import_module(ext)
    print(f"  확장 {ext} import OK")
print(f"  ORCA available: {ade.methods.ORCA().is_available}")
print(f"  XTB  available: {ade.methods.XTB().is_available}")
assert ade.methods.ORCA().is_available and ade.methods.XTB().is_available
PY
    say "ORCA 버전 줄"; "$ORCA" --version 2>/dev/null | head -2 || "$ORCA" 2>&1 | grep -m1 -i version || true
    say "xtb 버전 줄"; "$XTB" --version 2>&1 | head -3 || true    # head 가 먼저 닫으면 xtb 가 SIGPIPE — set -o pipefail 에서 실패로 세지 않는다
    say "검증 끝"
}

[ "${1:-}" = "--verify" ] && { verify; exit 0; }

say "전제 확인"
[ -x "$ORCA" ] || { echo "ORCA 실행 파일이 없다: $ORCA  (사용자가 올려야 한다)"; exit 1; }
[ -x "$XTB" ] || { echo "xtb 실행 파일이 없다: $XTB"; exit 1; }
command -v gcc >/dev/null || { echo "gcc 없음 — autodE 확장 빌드 불가"; exit 1; }

say "conda 환경 $ENV_NAME"
# shellcheck disable=SC1090
source "$CONDA_SH"
conda env list | grep -q "^$ENV_NAME " || \
    conda create -y -n "$ENV_NAME" python=3.10 "rdkit>=2022.09" "networkx>=3" numpy pandas pyyaml scipy cython -c conda-forge
conda activate "$ENV_NAME"

say "autodE $AUTODE_TAG (tag, commit $AUTODE_COMMIT)"
mkdir -p "$(dirname "$AUTODE_SRC")"
if [ ! -d "$AUTODE_SRC/.git" ]; then
    git clone https://github.com/duartegroup/autodE.git "$AUTODE_SRC"
fi
cd "$AUTODE_SRC"
git fetch --tags
git checkout "refs/tags/$AUTODE_TAG"         # branch v1.4.5 와 이름이 겹치므로 refs/tags 로 집는다
got="$(git rev-parse HEAD)"
[ "$got" = "$AUTODE_COMMIT" ] || { echo "commit 불일치: $got (요구 $AUTODE_COMMIT)"; exit 1; }
pip install -e .
cd "$RUN_DIR"

verify
say "완료. config_run.yaml 의 host 블록이 위 경로와 맞는지 확인할 것."
