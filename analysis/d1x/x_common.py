"""D1X (docs/specs/D1X.md): paths, seed, constants and atomic writes shared by analysis/d1x.

Standard library only at import time: imported in the D1 venv (N, K, S, C), reactot (R, G, W) and env_d1fu2 (C 3-channel).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # analysis/d1x
REPO = HERE.parents[1]                                    # $WT
RES = Path(os.environ.get("D1X_RESULTS", HERE / "results"))

# ---------------------------------------------------------------- D1 (read only)
B = Path("/gpfs/tmp_cpu2/yeseo1ee/d1")
D1RUN = B / "d1_run"
D1_ENV = B / "home01" / "d1_env"
D1_EDA = D1_ENV / "EDA-ASM"                               # the repo checkout D1 imported (3d5284f6 + Si tables)
D1_PY = D1_ENV / "venv" / "bin" / "python"
D1_PILOT = D1_EDA / "D1_build" / "d1_autode_pilot"
D1_MANIFEST = D1RUN / "d1_manifest.csv"
D1_MANIFEST_SHA = "d6abae6446d3fd294db706cebcbc290771f712803033e12695cb5a75bcee06f5"
D1_LEDGER = B / "home01" / "d1_ledger"
LAD = Path("/gpfs/tmp_cpu2/yeseo1ee/d1_ladder")

# ---------------------------------------------------------------- D1X roots
X = Path(os.environ.get("D1X_BASE", "/gpfs/tmp_cpu2/yeseo1ee/d1x"))
XRUN = X / "run"
XS = X / "scratch"
LOGS = X / "logs"
XWORK = X / "work"                                        # N / K / C working files (not $XS: 1-8 wants it empty at S0)
D1DATA = XS / "d1"                                        # spec 2-1: D1 dataset files extracted here

# ---------------------------------------------------------------- design (spec 0-2, 3-1, 5)
SEED = 20261203
DIPOLES = {3: "nitrile oxide", 5: "azide", 6: "azomethine ylide", 8: "nitrone", 11: "carbonyl ylide"}
DIPOLE_ABBR = {3: "NO3", 5: "AZ5", 6: "AY6", 8: "NI8", 11: "CY11"}
DIPOLE_INDEX = {"nitrile oxide": 0, "azide": 1, "azomethine ylide": 2, "nitrone": 3, "carbonyl ylide": 4}
SKELETONS = ["A", "B", "C", "D"]
CORES = [f"{d}{s}" for d in DIPOLES for s in SKELETONS]
N_CELLS = 128000
D1_20 = dict(rows=5705, cells=3220, r1_rows=2505, r2_rows=3200)
FIRST_SUBMIT, TARGET_OK, CAP_FACTOR = 350, 300, 2.5
D1_OK_20 = {"azide": 0.97, "azomethine ylide": 0.79, "carbonyl ylide": 0.51, "nitrile oxide": 0.99, "nitrone": 0.99}
ELEMENTS = {"H", "C", "N", "O", "F", "Si", "S", "Cl", "Br"}
JOB_PREFIX = "TX"                                         # DECISIONS: the D1 pool and aggregate glob 'T*'
META0 = 3000000                                           # meta_rxn_id = META0 + row number (D1: 1,000,001-1,011,596)
ATTACH_STAGE = {"direct": 1, "p": 2, "m": 3, "o": 4}


def sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path, data) -> None:
    """str / bytes, or a callable(tmp_path) that writes the file; tmp then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    if callable(data):
        os.close(fd)
        data(tmp)
    else:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def split_label(label: str):
    """'p-OMe' -> ('p', 'OMe'); 'Me' -> ('direct', 'Me')."""
    if len(label) > 2 and label[1] == "-" and label[0] in "pmo":
        return label[0], label[2:]
    return "direct", label


def label_key(label: str):
    """D1 order of substituent labels: attachment stage, then byte order of the label."""
    att, _ = split_label(label)
    return ATTACH_STAGE[att], label
