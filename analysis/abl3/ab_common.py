"""ABL3 (docs/specs/ABL3.md): paths, constants, the arm table (7-3) and small I/O helpers shared by analysis/abl3.

Copy of analysis/imp3/im_common.py with the paths and constants of ABL3 (spec 2-1). Standard library only at import time:
imported in reactot (S0, G, F, R), env_espley (P) and env_d1fu2 (R0, training, X, C, E).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # analysis/abl3
REPO = HERE.parents[1]                                   # $WT
RES_FIXED = HERE / "results"                             # committed inputs made before training (S0, P, G, R0, self-test)
RES = Path(os.environ.get("ABL3_RESULTS", RES_FIXED))    # C / E / F / R outputs (ABL3_RESULTS: the fake-unit dry run only)

# ---------------------------------------------------------------- roots (spec header, 2)
AB = Path(os.environ.get("ABL3_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/abl3"))
G2R = Path("/gpfs/tmp_cpu2/yeseo1ee/g2r")
GNN3_PACKAGE = REPO / "gnn3"                             # import root of the gnn3 package (gnn3/gnn3), read only
IMP3 = REPO / "analysis" / "imp3"                        # the code the copies derive from (read only)

# ---------------------------------------------------------------- GNN3R2 / IMP3 / ESPB inputs (read only)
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
P_REACTIONS = REPO / "analysis" / "espb" / "results" / "P_reactions.csv"      # per-reaction channel values (5-2)
IMP3_R0 = IMP3 / "results" / "R0_check.json"             # 1-1

# ---------------------------------------------------------------- outputs
P_DIR = AB / "P"
UNITS = Path(os.environ.get("ABL3_UNITS", AB / "units"))  # ABL3_UNITS: the fake-unit dry run only
X_DIR = Path(os.environ.get("ABL3_X", AB / "X"))         # per-unit Phase X values (ABL3_X: the dry run only)
C_DIR = Path(os.environ.get("ABL3_C", AB / "C"))         # C_fam.parquet, too large for git (DECISIONS DEC-5; ABL3_C: the dry run only)
LOGS = AB / "logs"
FAMILIES = P_DIR / "families.parquet"                    # family key -> rxn_id membership (5-1)
P_POOLS = RES_FIXED / "P_pools.json"                     # sha256 and counts of the pool tables (registered)
P_REPORT = RES_FIXED / "P_report.json"
PREREG_MD = RES_FIXED / "PREREG_ABL3.md"
PREREG_JSON = RES_FIXED / "prereg_abl3.json"
R0_CHECK = RES_FIXED / "R0_check.json"
SELFTEST = RES_FIXED / "C_selftest.json"
S0_JSON = RES_FIXED / "S0_start.json"
COPY_JSON = RES_FIXED / "COPY.json"
COPY_PATCH = RES_FIXED / "COPY_DIFF.patch"
DECISIONS = RES_FIXED / "DECISIONS.md"
X_REPORT = RES / "X_report.json"

# ---------------------------------------------------------------- data expectations (P gates, spec 5-4; 0-4)
N_PAIRS, N_REACTIONS, N_TEST = 8344, 8594, 8175
N_FOLDS = 5
N_INNER = 4
CHANNELS = ["strain", "inter", "solv", "barrier"]       # target columns (4th = barrier = the sum)
FAMILY_KEY = ["dipole", "skeleton", "series", "cfg", "orient", "face", "c3"]      # 5-1 (= gr_common.F)
EXPECT_FAMILIES, EXPECT_ALL_PAIRS = 182, 277374
EXPECT_TRAIN_RXN = {0: 6856, 1: 6847, 2: 7142, 3: 7216, 4: 6501}
EXPECT_TEST_RXN = {0: 1738, 1: 1747, 2: 1452, 3: 1378, 4: 2093}
EXPECT_TRAIN_POOL = {0: 225283, 1: 215965, 2: 228770, 3: 229154, 4: 212243}
EXPECT_TEST_POOL = {0: 52091, 1: 61409, 2: 48604, 3: 48220, 4: 65131}
EXPECT_TEST_PAIRS = {0: 1682, 1: 1705, 2: 1414, 3: 1344, 4: 2030}
EXPECT_TEST_PMAIN = {0: 1415, 1: 1399, 2: 1243, 3: 1308, 4: 1613}
POOL_TOL = 1e-9
LABEL_IDENTITY_TOL = 0.12                                # 1-6
R0_EXPECTED = dict(cell=dict(n_layers=6, width=64), best_epoch=18)
R0_YHAT_TOL, R0_MAE_TOL = 1e-6, 0.005
SELFTEST_TOL, SELFTEST_MIN = 1e-9, 1e-6                  # 7-2
SUM_TOL_KCAL = 1e-4                                      # A-3
X_ZERO_TOL = 1e-4                                        # 8
X_TRIPLETS, X_SEED = 20000, 20261130
BOOT_N, BOOT_SEED = 2000, 20261019
P_MAIN_N, P_MAIN_CORES = 6978, 44
EQUIVALENT_MARGIN = 0.05                                 # 9-2: r upper 95 % bound <= +5 % on every target
SEED_OFFSET_B0S = 1000
REFERENCE_MODEL = "GNN3R2"

# ---------------------------------------------------------------- arm table (7-3)
ARMS = ["B0", "B0S", "G", "A0G", "A", "NOFLIP", "PLAIN", "PLAINFLIP", "DIFF", "REF", "Y4", "Y3"]
GRID_FULL = [dict(n_layers=layers, width=width) for layers in (4, 6) for width in (64, 128)]
GRID_WIDTH = [dict(n_layers=0, width=width) for width in (64, 128)]
ARM_CONFIG = {
    # arm: inner model, SumBarrier, grid, swap, antisymmetry check, loss, training pairs, seed offset, group, what changed
    "B0":        dict(inner="gnn",    sum=True,  grid="full",  swap=True,  antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="기준", changed="— (계열 안 모든 짝 + 3출력 + B안 loss + GNN3 구조)"),
    "B0S":       dict(inner="gnn",    sum=True,  grid="full",  swap=True,  antisym="required", loss="l1_4", pairs="pool", seed=SEED_OFFSET_B0S,
                      group="기준", changed="seed만 +1000"),
    "G":         dict(inner="global", sum=True,  grid="width", swap=True,  antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="S", changed="원자 정보를 뺌: 전역 특성 182개만"),
    "A0G":       dict(inner="a0g",    sum=True,  grid="width", swap=True,  antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="S", changed="message passing 층 0개"),
    "A":         dict(inner="atoms",  sum=True,  grid="full",  swap=True,  antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="S", changed="전역 특성 182개를 뺌"),
    "NOFLIP":    dict(inner="gnn",    sum=True,  grid="full",  swap=False, antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="H", changed="학습 때 짝 순서를 뒤집지 않음"),
    "PLAIN":     dict(inner="plain",  sum=True,  grid="full",  swap=False, antisym="record",   loss="l1_4", pairs="pool", seed=0,
                      group="H", changed="반대칭 식을 뺌(뒤집기 없음)"),
    "PLAINFLIP": dict(inner="plain",  sum=True,  grid="full",  swap=True,  antisym="record",   loss="l1_4", pairs="pool", seed=0,
                      group="H", changed="반대칭 식을 뺌 + 순서 뒤집기"),
    "DIFF":      dict(inner="diff",   sum=True,  grid="full",  swap=False, antisym="required", loss="l1_4", pairs="pool", seed=0,
                      group="H", changed="반응별 점수의 차로 짝을 냄(뒤집기 없음)"),
    "REF":       dict(inner="gnn",    sum=True,  grid="full",  swap=True,  antisym="required", loss="l1_4", pairs="ref",  seed=0,
                      group="P", changed="학습 짝 = 기준 짝(H·Ph·anchor)만"),
    "Y4":        dict(inner="gnn4",   sum=False, grid="full",  swap=True,  antisym="required", loss="id4",  pairs="pool", seed=0,
                      group="Y", changed="출력 4개 + L_id (예전 방식)"),
    "Y3":        dict(inner="gnn",    sum=True,  grid="full",  swap=True,  antisym="required", loss="l1_3", pairs="pool", seed=0,
                      group="Y", changed="loss에서 합(barrier) 항을 뺌(A안)"),
}
GROUP_COLORS = {"기준": "#eb6834", "S": "#2a78d6", "H": "#009E73", "P": "#8e44ad", "Y": "#c9a227", "GNN3R2": "#6b6b6b"}
INTERPRETATION = [                                       # 9-3 (condition -> sentence)
    ("G", "동등", "원자 수준 입력과 GNN 없이 전역 특성 182개로 충분하다"),
    ("G|A0G", "B0가 필요|동등", "원자 정보는 필요하지만 message passing은 필요 없다"),
    ("A0G", "B0가 필요", "message passing이 필요하다"),
    ("A", "동등", "전역 특성 182개 없이 원자 입력만으로 충분하다"),
    ("NOFLIP", "동등", "순서 뒤집기는 뺄 수 있다"),
    ("PLAIN", "B0가 필요", "반대칭을 지키는 구조가 필요하다"),
    ("PLAIN|PLAINFLIP", "B0가 필요|동등", "반대칭은 구조 대신 뒤집기로도 얻을 수 있다"),
    ("DIFF", "동등", "점수 차 머리로 바꿀 수 있다"),
    ("REF", "동등", "기준 짝만으로 학습한 것과 모든 짝으로 학습한 것이 같다. 모든 짝은 단순화의 이유로만 택한다"),
    ("REF", "arm이 낫다", "모든 짝 학습이 H 대비 정확도를 떨어뜨린다. 그 크기를 적는다"),
    ("Y4", "동등", "3출력으로 바꿔도 손해가 없다"),
    ("Y3", "동등", "loss의 합(barrier) 항도 뺄 수 있다(A안)"),
    ("Y3", "B0가 필요", "loss에 합(barrier) 항이 필요하다(B안 유지)"),
]
BATCHES = [["B0", "B0S", "REF"], ["G", "A0G", "A"], ["NOFLIP", "PLAIN", "PLAINFLIP"], ["DIFF", "Y4", "Y3"]]   # 12


def unit_name(arm: str, fold: int) -> str:
    """<ARM>__f<k> (CTRL__f4 for R0)."""
    return f"{arm}__f{fold}"


def unit_names(arm: str) -> list[str]:
    return [unit_name("CTRL", 4)] if arm == "CTRL" else [unit_name(arm, k) for k in range(N_FOLDS)]


def grid_of(arm: str) -> list[dict]:
    return GRID_WIDTH if ARM_CONFIG[arm]["grid"] == "width" else GRID_FULL


def pool_path(kind: str, fold: int) -> Path:
    """$AB/P/fam_train_f<k>.parquet / fam_test_f<k>.parquet"""
    return P_DIR / f"fam_{kind}_f{fold}.parquet"


def p_outputs() -> list[Path]:
    """The Phase P outputs registered in Phase G (6): the pool tables, the family table and their index."""
    return [pool_path(kind, k) for k in range(N_FOLDS) for kind in ("train", "test")] + [FAMILIES, P_POOLS]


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
    """F_pairs_r.csv must be the file B_label_report.json validated (IMP3 DEC-15: keyed by file name and sha256)."""
    report = read_json(LABEL_REPORT)
    recorded = {Path(p).name: s for p, s in (report.get("outputs") or {}).items()}
    actual = sha256(PAIRS)
    if not report.get("all_pass") or recorded.get(PAIRS.name) != actual:
        raise RuntimeError(f"{PAIRS}: sha256 {actual} differs from the validated label file in {LABEL_REPORT}")
    return dict(path=str(PAIRS), sha256=actual, label_report=str(LABEL_REPORT))


def dataset():
    """The GNN3R2 training data: gnn3.data.PairDataset on the g2r inputs and the GNN3R2 pairs / splits
    (= analysis/gnn3r2/gr_common.dataset(), spec 3-1)."""
    import_gnn3()
    from gnn3.data import PairDataset
    check_label_report()
    return PairDataset(token_dir=TOKENS, report_dir=TOKEN_REPORTS, global_table=X182,
                       pair_labels=GR2_RES / "F_pairs_r.csv", split_dir=GR2_RES / "splits", split_report=GR2_RES / "S_splits_r.json",
                       pair_attributes=GR2_RES / "S_folds_r.csv", label_report=None)
