"""IMP3 (docs/specs/IMP3.md): paths, constants, seeds and small I/O helpers shared by the analysis/imp3 scripts.

Every step reads its paths here. Imported in reactot (S0, G, F, R), env_espley (P) and env_d1fu2 (R0, AP, EQ, LC, C, E):
standard library only at import time. The sha256 / write_atomic / write_json / read_json / import_gnn3 helpers and
``dataset()`` are copied from analysis/gnn3r2/gr_common.py (write_atomic also takes a callable(tmp_path), as
analysis/espb/eb_common.py); ``dataset()`` builds gnn3.data.PairDataset with the same arguments as gr_common.dataset().
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # analysis/imp3
REPO = HERE.parents[1]                                   # $WT
RES_FIXED = HERE / "results"                             # committed inputs made before training (S0, P, G, R0, EQ self-test)
RES = Path(os.environ.get("IMP3_RESULTS", RES_FIXED))    # C / E / F / R outputs (IMP3_RESULTS: the fake-unit dry run only)

# ---------------------------------------------------------------- roots (spec header, 2)
IM = Path(os.environ.get("IMP3_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/imp3"))
G2R = Path("/gpfs/tmp_cpu2/yeseo1ee/g2r")
GNN3_PACKAGE = REPO / "gnn3"                             # import root of the gnn3 package (gnn3/gnn3), read only

# ---------------------------------------------------------------- GNN3R2 inputs (read only, spec header)
GR2_RES = REPO / "analysis" / "gnn3r2" / "results"
PAIRS = GR2_RES / "F_pairs_r.csv"
S_FOLDS = GR2_RES / "S_folds_r.csv"
S_SPLITS = GR2_RES / "S_splits_r.json"
SPLIT_DIR = GR2_RES / "splits"
LABEL_REPORT = GR2_RES / "B_label_report.json"
GNN3_CV = GR2_RES / "cv"                                 # gnn3_fold<k>.parquet / .json (GNN3R2 CV units, committed)
GNN3_METRICS = GR2_RES / "eval" / "metrics.csv"
TOKENS = G2R / "lf" / "fu2_lf" / "tokens"
TOKEN_REPORTS = REPO / "analysis" / "g2r" / "results" / "lf" / "fu2_lf"
X182 = G2R / "lf" / "X182_lf.parquet"
P_REACTIONS = REPO / "analysis" / "espb" / "results" / "P_reactions.csv"      # per-reaction labels (AP-1 only)
E_PRIMARY_ESPB = REPO / "analysis" / "espb" / "results" / "E_primary.csv"     # 1-8

# ---------------------------------------------------------------- outputs
P_DIR = IM / "P"
UNITS = Path(os.environ.get("IMP3_UNITS", IM / "units"))  # IMP3_UNITS: the fake-unit dry run only
LOGS = IM / "logs"
LC_SPLIT_DIR = RES_FIXED / "lc_splits"
P_LC_SPLITS = RES_FIXED / "P_lc_splits.json"
P_REPORT = RES_FIXED / "P_report.json"
PREREG_MD = RES_FIXED / "PREREG_IMP3.md"
PREREG_JSON = RES_FIXED / "prereg_imp3.json"
R0_CHECK = RES_FIXED / "R0_check.json"
EQ_SELFTEST = RES_FIXED / "EQ_selftest.json"
S0_JSON = RES_FIXED / "S0_start.json"
COPY_JSON = RES_FIXED / "COPY.json"
COPY_PATCH = RES_FIXED / "COPY_DIFF.patch"
DECISIONS = RES_FIXED / "DECISIONS.md"

# ---------------------------------------------------------------- data expectations (P gates, spec 4-3)
N_PAIRS, N_REACTIONS, N_TEST = 8344, 8594, 8175
TEST_SIZES = {-1: 169, 0: 1682, 1: 1705, 2: 1414, 3: 1344, 4: 2030}
N_FOLDS = 5
N_INNER = 4                                              # GroupKFold(4), group = core (= analysis/gnn3r2/splits_r.py)
CHANNELS = ["strain", "inter", "solv", "barrier"]       # pair targets (= gnn3.constants.TARGETS)
ARMS = ["AP", "EQ", "LC"]
EXPECT_GROUPS = 332                                      # P-2: (fam, b_rxn) groups over all pairs
EXPECT_AP = {0: 144271, 1: 139262, 2: 146548, 3: 147643, 4: 133955}    # P-2: extra pairs per fold (train)
AP_SAMPLE_SEED, AP_SAMPLE_N, AP_TOL = 20261130, 1000, 1e-9             # P-3
LC_FRACS = (25, 50, 75)                                  # percent of the training cores
LC_REPS = (0, 1, 2)
LC_SEED_BASE = 20261130                                  # rng seed = LC_SEED_BASE + 100 * fold + rep (4-2)
EXPECT_LC_CORES = {0: 42, 1: 42, 2: 40, 3: 43, 4: 39}    # P-5: |C_k|
EXPECT_LC_NF = {0: (11, 21, 32), 1: (11, 21, 32), 2: (10, 20, 30), 3: (11, 22, 32), 4: (10, 20, 29)}
GNN3R2_MAE = dict(strain=0.813491, inter=0.637997, solv=0.508762, barrier=0.746699)   # 1-8 (P_main, 6 decimals)
R0_EXPECTED = dict(cell=dict(n_layers=6, width=64), best_epoch=18)      # 8-2 R0-1 (cv/gnn3_fold4.json chosen)
R0_YHAT_TOL, R0_MAE_TOL = 1e-6, 0.005                    # R0-2, R0-3 (kcal/mol)
EQ1_TOL, EQ2_MIN = 1e-6, 1e-6                            # 7-3 (kcal/mol; reaction-vector change)
AP_SY_TOL = 1e-12                                        # AP-4

# ---------------------------------------------------------------- evaluation (9)
BOOT_N, BOOT_SEED = 2000, 20261019
P_MAIN_N, P_MAIN_CORES = 6978, 44
COLORS = {"GNN3": "#eb6834", "AP": "#2a78d6", "EQ": "#009E73", "LC": "#6b6b6b"}


def lc_model(pp: int, rep: int) -> str:
    """'LC25_r0' ... 'LC75_r2' (the model names of the learning-curve units)"""
    return f"LC{pp}_r{rep}"


def lc_models() -> list[str]:
    return [lc_model(pp, r) for pp in LC_FRACS for r in LC_REPS]


def unit_name(arm: str, fold: int, model: str | None = None) -> str:
    """CTRL__f4, AP__f<k>, EQ__f<k>, LC<pp>_r<r>__f<k> (spec 3-2)"""
    return f"{model if arm == 'LC' else arm}__f{fold}"


def unit_names(arm: str) -> list[str]:
    if arm == "CTRL":
        return [unit_name("CTRL", 4)]
    if arm == "LC":
        return [unit_name("LC", k, m) for m in lc_models() for k in range(N_FOLDS)]
    return [unit_name(arm, k) for k in range(N_FOLDS)]


def models_of(arm: str) -> list[str]:
    return lc_models() if arm == "LC" else [arm]


def ap_pairs_path(fold: int) -> Path:
    return P_DIR / f"ap_pairs_f{fold}.parquet"


def lc_split_path(pp: int, rep: int, fold: int) -> Path:
    return LC_SPLIT_DIR / f"{lc_model(pp, rep)}__f{fold}.json"


def lc_split_paths() -> list[Path]:
    return [lc_split_path(pp, r, k) for pp in LC_FRACS for r in LC_REPS for k in range(N_FOLDS)]


def p_outputs() -> list[Path]:
    """The Phase P outputs registered in Phase G (5): the content files (P_report.json carries a timestamp and job id, so
    its sha256 is recorded in prereg_imp3.json but not gated; review LC-2)."""
    return [ap_pairs_path(k) for k in range(N_FOLDS)] + lc_split_paths() + [P_LC_SPLITS]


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


def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def import_gnn3():
    """Put the gnn3 package (gnn3/gnn3) on sys.path, as gnn3/scripts/*.py do."""
    if str(GNN3_PACKAGE) not in sys.path:
        sys.path.insert(0, str(GNN3_PACKAGE))


def split_unit(k: int) -> dict:
    """GNN3R2 T1__f<k>.json: train / test / inner_train / inner_val pair ids"""
    return read_json(SPLIT_DIR / f"T1__f{k}.json")


def check_label_report() -> dict:
    """F_pairs_r.csv must be the file B_label_report.json validated (DEC-15: the report keys its outputs by the absolute
    path of the gnn3r2 worktree, so PairDataset's own path lookup cannot match in this worktree; the check is done here
    by file name and the sha256, then PairDataset is built with label_report=None)."""
    report = read_json(LABEL_REPORT)
    recorded = {Path(p).name: s for p, s in (report.get("outputs") or {}).items()}
    actual = sha256(PAIRS)
    if not report.get("all_pass") or recorded.get(PAIRS.name) != actual:
        raise RuntimeError(f"{PAIRS}: sha256 {actual} differs from the validated label file in {LABEL_REPORT}")
    return dict(path=str(PAIRS), sha256=actual, label_report=str(LABEL_REPORT))


def dataset():
    """The GNN3R2 training data: gnn3.data.PairDataset on the g2r inputs and the GNN3R2 pairs / splits
    (= analysis/gnn3r2/gr_common.dataset() with the label-report check moved to check_label_report, spec 2-1)."""
    import_gnn3()
    from gnn3.data import PairDataset
    check_label_report()
    return PairDataset(token_dir=TOKENS, report_dir=TOKEN_REPORTS, global_table=X182,
                       pair_labels=GR2_RES / "F_pairs_r.csv", split_dir=GR2_RES / "splits", split_report=GR2_RES / "S_splits_r.json",
                       pair_attributes=GR2_RES / "S_folds_r.csv", label_report=None)
