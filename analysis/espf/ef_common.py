"""ESPF (docs/specs/ESPF.md): paths, constants (incl. the 0-3 sample rules) and small I/O helpers shared by analysis/espf.

Copy of analysis/espb/eb_common.py with the ESPF paths; the D1PAIR / Espley constants are written again with the same
values and s0_start.py checks them against eb_common by import (spec 2-2). Standard library only at import time:
imported in env_espley (P, R, A, C), env_d1fu2 (E) and reactot (S0, G, F, W).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # analysis/espf
REPO = HERE.parents[1]                                   # $WT
RES_FIXED = HERE / "results"                             # committed inputs made before training (S0, P, G)
RES = Path(os.environ.get("ESPF_RESULTS", RES_FIXED))    # C / E / F / W outputs (ESPF_RESULTS: the fake-unit dry run only)

# ---------------------------------------------------------------- roots (spec header)
EF = Path(os.environ.get("ESPF_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/espf"))
AB = Path("/gpfs/tmp_cpu2/yeseo1ee/abl3")                # abl3 scratch (read only)
EB = Path("/gpfs/tmp_cpu2/yeseo1ee/espb")                # espb scratch (read only)
ESPB_DIR = REPO / "analysis" / "espb"                    # eb_common / eb_train (read only, imported by ref_tfam.py)
ESPB_RES = ESPB_DIR / "results"
ABL3_RES = REPO / "analysis" / "abl3" / "results"
ESP_DIR = REPO / "analysis" / "espley_xtb_repro"         # r6_nn (read only)
GNN3_PACKAGE = REPO / "gnn3"                             # gnn3.metrics (read only)

# ---------------------------------------------------------------- GNN3R2 inputs (read only)
GR2_RES = REPO / "analysis" / "gnn3r2" / "results"
PAIRS = GR2_RES / "F_pairs_r.csv"
S_FOLDS = GR2_RES / "S_folds_r.csv"
SPLIT_DIR = GR2_RES / "splits"

# ---------------------------------------------------------------- abl3 inputs (read only)
AB_P = AB / "P"
FAMILIES = AB_P / "families.parquet"
AB_C_FAM = AB / "C" / "C_fam.parquet"                    # B0 / REF test-pool predictions (sha in ABL3_C_FAM_INDEX)
ABL3_C_REF = ABL3_RES / "C_ref.parquet"
ABL3_P_POOLS = ABL3_RES / "P_pools.json"
ABL3_E_PRIMARY = ABL3_RES / "E_primary.csv"
ABL3_E_SECONDARY = ABL3_RES / "E_secondary.csv"
ABL3_C_FAM_INDEX = ABL3_RES / "C_fam_index.json"
ABL3_REPORT = ABL3_RES / "RUN_REPORT_ABL3.md"

# ---------------------------------------------------------------- espb inputs (read only)
X46 = EB / "P" / "X46.parquet"
UNITS_EA = EB / "units" / "EA"
UNITS_EB = EB / "units" / "EB"
P_REACTIONS = ESPB_RES / "P_reactions.csv"
P_INNER = ESPB_RES / "P_inner_folds.csv"
ESPB_C_REACTIONS = ESPB_RES / "C_reactions.parquet"
ESPB_C_PREDICTIONS = ESPB_RES / "C_predictions.parquet"
ESPB_C_SELECTION = ESPB_RES / "C_selection.csv"
ESPB_C_ESPB = ESPB_RES / "C_espb.parquet"
ESPB_P_REPORT = ESPB_RES / "P_report.json"

# ---------------------------------------------------------------- outputs
LOGS = EF / "logs"
R_DIR = EF / "R"
UNITS = Path(os.environ.get("ESPF_UNITS", EF / "units"))         # ESPF_UNITS: the fake-unit dry run only
NN_WORK = EF / "nn"
C_DIR = Path(os.environ.get("ESPF_C", EF / "C"))                 # C_fam_espf.parquet (too large for git)
MM_DIR = Path(os.environ.get("ESPF_MMDIR", EF / "tmp"))          # joblib memmaps of the training distance matrices
R_PARQUET = Path(os.environ.get("ESPF_R", R_DIR)) / "espb_tfam.parquet"
P_FITS = RES_FIXED / "P_fits.csv"
P_REPORT = RES_FIXED / "P_report.json"
PREREG_MD = RES_FIXED / "PREREG_ESPF.md"
PREREG_JSON = RES_FIXED / "prereg_espf.json"
S0_JSON = RES_FIXED / "S0_start.json"
COPY_JSON = RES_FIXED / "COPY.json"
COPY_PATCH = RES_FIXED / "COPY_DIFF.patch"
DECISIONS = RES_FIXED / "DECISIONS.md"

# ---------------------------------------------------------------- data expectations (spec 1, 3)
N_FOLDS = 5
N_INNER = 4                                              # = eb_common.N_INNER
N_TEST_POOL, P_MAIN_N, P_MAIN_CORES, N_TEST_RXN, N_REACTIONS = 275455, 6978, 44, 8408, 8594
EXPECT_TRAIN_RXN = {0: 6856, 1: 6847, 2: 7142, 3: 7216, 4: 6501}
EXPECT_TEST_RXN = {0: 1738, 1: 1747, 2: 1452, 3: 1378, 4: 2093}
EXPECT_TRAIN_POOL = {0: 225283, 1: 215965, 2: 228770, 3: 229154, 4: 212243}
EXPECT_TEST_POOL = {0: 52091, 1: 61409, 2: 48604, 3: 48220, 4: 65131}
TOL = 1e-9
CHANNELS = ["strain", "inter", "solv", "barrier"]       # pair targets (= eb_common.CHANNELS = gnn3.constants.TARGETS)
TARGETS_EA = ["d1", "d2", "inter", "solv", "barrier"]   # E-A per-reaction targets (espb)
EA_PARTS = {"strain": ("d1", "d2"), "inter": ("inter",), "solv": ("solv",), "barrier": ("barrier",)}
MODELS = ["Ridge", "KRR", "SVR", "NN2", "NN4"]           # = eb_common.MODELS
POOL_COLUMNS = ["a_rxn", "b_rxn", "core", "strain", "inter", "solv", "barrier", "ref_pair_id", "ref_sign", "in_P_main"]

# ---------------------------------------------------------------- D1PAIR / Espley constants (same values as eb_common, S0-checked)
SEED = 20261019
CV_SEED = 22
TUNE_SEED = 23
NN_FINAL_SEEDS = (22, 23, 14, 1, 2)
SCALE_EPS = 1e-12
ANTISYM_TOL = 1e-6
ANTISYM_N = 200
GAMMAS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SVR_C = [1, 10, 100, 1000]
SVR_EPS = [0.05, 0.1, 0.5]
NN_SIZE = {"NN2": 2, "NN4": 4}
EB_RIDGE_ALPHA = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
EB_KRR_ALPHA = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
NN_EPOCHS, NN_BATCH = 500, 32                           # = r6_nn.FIT epochs / batch_size (T-5)

# ---------------------------------------------------------------- ESPF rules (spec 0-3, T-6, T-7)
SAMPLE_SEED = 20261202                                   # rng([SAMPLE_SEED, k, j]); j = inner fold 0-3, FINAL_J = final fit, S2_J = S-2
FINAL_J, S2_J = 4, 5
TUNE_VAL_N, TUNE_VAL_TAG = 10000, 99                     # NN tune validation = 10,000 random V_fam_0 pairs, rng([SAMPLE_SEED, k, 0, 99])
CHUNK = 20000                                            # pairs per prediction / scoring chunk (T-7)
S1_PREFIX, S2_PREFIX = "S1", "S2"
S2_MODELS = ["KRR", "SVR"]

# ---------------------------------------------------------------- evaluation (spec 8)
BOOT_N, BOOT_SEED = 2000, 20261019
X_TRIPLETS, X_SEED = 20000, 20261130
MODEL_GNN, MODEL_ESP = "#eb6834", "#2a78d6"
BASE = "B0"
ESPF, ESPB_REF, REF = "ESPF", "ESPB-REF", "REF"
R_EB_MODELS = ["Ridge", "KRR", "SVR"]                                            # ESPB E-B candidates reproduced in Phase R
R_MODELS = [f"EA-{m}" for m in MODELS] + [f"EB-{m}" for m in R_EB_MODELS]        # Phase R names (= ESPB candidate names)
ESPF_CAND = [f"ESPF-{a}-{m}" for a in ("EA", "EB") for m in MODELS]              # spec 7-1: the 10 ESPF candidates
ESPB_CAND = [f"ESPB-{n}" for n in R_MODELS]                                      # the 8 ESPB candidates with T_fam predictions
SENS_MODELS = ["S1-Ridge", "S2-KRR", "S2-SVR"]
TWO_BY_TWO = [BASE, REF, ESPF, ESPB_REF]                                         # spec 8-3 (1)
FAM_MODELS = ESPF_CAND + [ESPF] + ESPB_CAND + [ESPB_REF] + SENS_MODELS           # models of $EF/C/C_fam_espf.parquet
READ_B0_LOWER, READ_ESPF_LOWER, READ_SAME = "B0 lower", "ESPF lower", "차이 없음"  # spec 8-2 one-line reading


def path_setup():
    """r6_nn (analysis/espley_xtb_repro), gnn3 (gnn3/gnn3) and analysis/espb (eb_common / eb_train) on sys.path."""
    for p in (str(ESP_DIR), str(GNN3_PACKAGE), str(ESPB_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def espf_module(name: str):
    """Import analysis/espf/<name>.py by its path. analysis/espb has modules of the same names (prereg, collect, ...) and both
    path_setup() and eb_train's own sys.path insert put analysis/espb ahead of this folder, so a bare `import prereg` would load
    ESPB's gate (review finding, DECISIONS DEC-23)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"espf_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve().parent != HERE:
        raise SystemExit(f"STOP: {name} resolved outside analysis/espf: {module.__file__}")
    return module


def sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path: Path | str, data) -> None:
    """str / bytes, or a callable(tmp_path) that writes the file; tmp file then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    if callable(data):
        os.close(handle)
        data(temporary)
    else:
        with os.fdopen(handle, "wb") as out:
            out.write(data.encode() if isinstance(data, str) else data)
    os.replace(temporary, path)


def write_json(path: Path | str, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


write_json_safe = write_json                             # name used by the copied training code


def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def list_sha(rows) -> str:
    """sha256 of a list of tuples, one comma-joined line each (= eb_common.list_sha)."""
    return hashlib.sha256(("\n".join(",".join(map(str, r)) for r in rows) + "\n").encode()).hexdigest()


def split_unit(k: int) -> dict:
    """GNN3R2 T1__f<k>.json: train / test / inner_train / inner_val pair ids"""
    return read_json(SPLIT_DIR / f"T1__f{k}.json")


def pool_path(kind: str, k: int) -> Path:
    """$AB/P/fam_train_f<k>.parquet / fam_test_f<k>.parquet (abl3 Phase P, read only)"""
    return AB_P / f"fam_{kind}_f{k}.parquet"


def model_name(arm: str, model: str) -> str:
    return f"{arm}-{model}"


# ---------------------------------------------------------------- the sample rules of spec 0-3 (shared by prep.py and ef_train.py)
def sample_rng(k: int, j: int, *extra: int):
    import numpy as np
    return np.random.default_rng([SAMPLE_SEED, int(k), int(j), *[int(e) for e in extra]])


def kernel_sample(k: int, j: int, m_pool: int, size: int):
    """Row positions (into the fit's pool, sorted) of the kernel training sample: rng([SAMPLE_SEED, k, j]).choice(m_pool,
    size, replace=False). j = 0-3 inner fits, FINAL_J the final fit (size = N_fit), S2_J the S-2 fit (size = 2 N_fit)."""
    import numpy as np
    rng = sample_rng(k, j)
    return np.sort(rng.choice(int(m_pool), size=int(min(size, m_pool)), replace=False))


def sample_sha(positions) -> str:
    return list_sha([(int(p),) for p in positions])


def fit_rows(core_inner: "list[int]", j: int):
    """Row positions of the fit's pool and of its V_fam inside the fold's fam_train table, from each row's inner fold
    (core -> inner fold of results/P_inner_folds.csv; both reactions of a pool row share the core). j = FINAL_J / S2_J:
    every row, no V_fam."""
    import numpy as np
    core_inner = np.asarray(core_inner, dtype=int)
    if j >= FINAL_J:
        return np.arange(len(core_inner)), None
    return np.where(core_inner != j)[0], np.where(core_inner == j)[0]


def n_reactions(a_rxn, b_rxn) -> int:
    import numpy as np
    return int(len(np.unique(np.concatenate([np.asarray(a_rxn), np.asarray(b_rxn)]))))
