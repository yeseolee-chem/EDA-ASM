#!/usr/bin/env python3
"""IMP3 training runner (docs/specs/IMP3.md 3, 6, 7, 8): one arm x one outer fold on the GNN3R2 data.

    python analysis/imp3/train_unit.py --arm CTRL --fold 4             R0: the copied code reproduces GNN3R2 fold 4
    python analysis/imp3/train_unit.py --arm AP   --fold <k>           AP:  GNN3 + the extra pairs of spec 6
    python analysis/imp3/train_unit.py --arm EQ   --fold <k>           EQ:  direction-aware layers of spec 7
    python analysis/imp3/train_unit.py --arm EQ   --selftest           EQ-1 / EQ-2 before training (CPU float64) + GPU smoke fit
    python analysis/imp3/train_unit.py --arm LC   --fold <k>           LC:  the 9 units LC{25,50,75}_r{0,1,2}__f<k> in turn
    python analysis/imp3/train_unit.py --arm {CTRL,AP,EQ,LC} --fold 4 --smoke   tiny run (2 epochs, 1 cell) into $IM/smoke
    (--fold-from-array: fold = $SLURM_ARRAY_TASK_ID)
env_d1fu2 via analysis/imp3/jobs/run.slurm (submitted from the repository root), RTX 3090 (gpu1) for training.

Every unit is idempotent at the fit level (im_training.run_unit, T-4); after a code fix the cached fits refuse
themselves (code sha256 in the fingerprint) and the unit folder $IM/units/<name>/ plus <name>.json/.parquet/__seed*.pt
must be deleted before the rerun. The pre-registration gate (prereg.gate) runs first except in --smoke; an arm listed
as stopped in P_report.json (spec 4-3) refuses to run. Unit gates are written to $IM/units/<name>.gates.json (R0-1..3
also to results/R0_check.json, EQ-1 / EQ-2 of the self-test to results/EQ_selftest.json); a TrainingError (antisymmetry,
leak, EQ-1, cache mismatch) is written there too with ok false. Exit 0 pass, 2 usage, 3 = a gate failed (that arm
stops, spec 11). EQ processes run torch.use_deterministic_algorithms(True) with CUBLAS_WORKSPACE_CONFIG=:4096:8
(index_add_ on CUDA is not deterministic otherwise); the other arms unset that variable and keep the original settings
so that R0 can be bit-identical (DECISIONS.md DEC-2).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import sys
import time
import warnings
from pathlib import Path


def _arm_from_argv() -> str | None:
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--arm" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--arm="):
            return a.split("=", 1)[1]
    return None


if _arm_from_argv() == "EQ":                             # before torch is imported (cuBLAS reads it at handle creation)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
else:
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)      # an inherited value must not change the GNN3 arms (R0)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402
import prereg  # noqa: E402

C.import_gnn3()
import torch  # noqa: E402

import eq_model  # noqa: E402
import im_training as T  # noqa: E402
from gnn3 import constants as K  # noqa: E402
from gnn3.data import Standardizer  # noqa: E402
from gnn3.model import build_model as build_gnn3  # noqa: E402
from gnn3.model import make_reaction_batch, predict_standardized  # noqa: E402

ARMS = ("CTRL", "AP", "EQ", "LC")
CPU = torch.device("cpu")


# =========================================================================== AP: extra pairs of one fit
def load_ap_table(fold: int) -> tuple[pd.DataFrame, str]:
    path = C.ap_pairs_path(fold)
    return pd.read_parquet(path), C.sha256(path)


def ap_extra_builder(dataset, table: pd.DataFrame):
    """callable(pair_rows) -> (rows_a, rows_b, targets_kcal): the rows of the fold table whose p and q are both among
    the fit's training pairs (spec 4-1 last bullet), as reaction rows and 4-target kcal/mol differences."""
    row_of = dataset.reactions.row_of
    p_ids, q_ids = table.p_pair_id.to_numpy().astype(str), table.q_pair_id.to_numpy().astype(str)
    rows_a = np.array([row_of[int(r)] for r in table.a_rxn], dtype=int)
    rows_b = np.array([row_of[int(r)] for r in table.b_rxn], dtype=int)
    targets = table[list(K.TARGETS)].to_numpy(float)

    def build(pair_rows):
        ids = set(dataset.pair_ids(pair_rows))
        keep = np.array([p in ids and q in ids for p, q in zip(p_ids, q_ids)], dtype=bool)
        return rows_a[keep], rows_b[keep], targets[keep]
    return build


# =========================================================================== EQ: invariance checks
def random_orthogonal(rng: np.random.Generator, improper: bool) -> np.ndarray:
    """QR of a Gaussian 3 x 3 matrix, sign-fixed; det -1 when ``improper`` (a reflection), else +1."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if (np.linalg.det(q) < 0) != improper:
        q[:, 0] = -q[:, 0]
    return q


def check_invariance(model, standardizer: Standardizer, dataset, pair_rows, seed: int,
                     n_pairs: int = K.ANTISYMMETRY_CHECK_PAIRS, tol: float = C.EQ1_TOL, device=None) -> dict:
    """EQ-1: predictions in float64 of ``n_pairs`` random pairs before / after a random orthogonal map (half of the
    reactions reflected) and a random translation (+-10 angstrom) of every reaction's coordinates."""
    device = T.DEVICE if device is None else device
    rng = np.random.default_rng(seed)
    pair_rows = np.asarray(pair_rows)
    chosen = rng.choice(pair_rows, size=min(n_pairs, len(pair_rows)), replace=False)
    model64 = copy.deepcopy(model).to(device).double().eval()
    tensors64 = standardizer.tensors(dataset.reactions, dtype=torch.float64, device=device)
    rows_a, rows_b = dataset.rows_a[chosen], dataset.rows_b[chosen]
    scale = standardizer.target_scale
    base = predict_standardized(model64, tensors64, rows_a, rows_b, batch_size=K.ANTISYMMETRY_BATCH_PAIRS) * scale
    positions = tensors64["positions_angstrom"].clone()
    unique = np.unique(np.r_[rows_a, rows_b])
    n_improper = 0
    for index, row in enumerate(unique):
        q = random_orthogonal(rng, improper=index % 2 == 1)
        n_improper += int(np.linalg.det(q) < 0)
        shift = rng.uniform(-10.0, 10.0, size=3)
        positions[row] = positions[row] @ torch.tensor(q.T, dtype=torch.float64, device=positions.device) \
            + torch.tensor(shift, dtype=torch.float64, device=positions.device)
    moved = predict_standardized(model64, dict(tensors64, positions_angstrom=positions), rows_a, rows_b,
                                 batch_size=K.ANTISYMMETRY_BATCH_PAIRS) * scale
    change = float(np.abs(moved - base).max())
    return dict(n=int(len(chosen)), n_reactions=int(len(unique)), n_reflected=n_improper, max_change_kcal=change,
                tol=tol, device=str(device), ok=bool(change <= tol))


def rotate_terminal_atom(positions: np.ndarray, edge_types: np.ndarray, n_atoms: int, is_hydrogen: np.ndarray,
                         angle_deg: float = 30.0) -> tuple[np.ndarray, dict]:
    """Move one terminal atom (one bond) around an axis through its neighbour, perpendicular to the bond, by
    ``angle_deg``: every bond length is kept, one bond angle changes. Heavy terminal atoms are preferred."""
    degree = (edge_types[:n_atoms, :n_atoms] > 0).sum(1)
    terminal = [i for i in range(n_atoms) if degree[i] == 1]
    if not terminal:
        raise RuntimeError("no terminal atom")
    heavy = [i for i in terminal if not is_hydrogen[i]]
    atom = (heavy or terminal)[0]
    neighbour = int(np.argmax(edge_types[atom, :n_atoms] > 0))
    bond = positions[atom] - positions[neighbour]
    direction = bond / np.linalg.norm(bond)
    helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    axis = np.cross(direction, helper)
    axis /= np.linalg.norm(axis)
    theta = np.deg2rad(angle_deg)
    rotated = bond * np.cos(theta) + np.cross(axis, bond) * np.sin(theta) + axis * (axis @ bond) * (1 - np.cos(theta))
    moved = positions.copy()
    moved[atom] = positions[neighbour] + rotated
    return moved, dict(atom=int(atom), neighbour=neighbour, hydrogen=bool(is_hydrogen[atom]), angle_deg=angle_deg,
                       bond_length_before=float(np.linalg.norm(bond)), bond_length_after=float(np.linalg.norm(rotated)))


def reaction_vector(model, tensors: dict, row: int) -> np.ndarray:
    model = model.eval()
    with torch.no_grad():
        batch, _, _ = make_reaction_batch(tensors, np.array([row]), np.array([row]))
        return model.encode_reactions(batch).double().cpu().numpy()[0]


def check_direction_sensitivity(dataset, split, seed: int = K.BASE_SEED, cell: dict | None = None, device=None) -> dict:
    """EQ-2: untrained EQ and GNN3 networks (same seed and cell); the reaction vector r of one test reaction must change
    for EQ (>= EQ2_MIN) and stay for GNN3 (<= EQ2_MIN) when one terminal atom is turned by 30 degrees."""
    device = T.DEVICE if device is None else device
    cell = cell or dict(n_layers=4, width=64)
    standardizer = Standardizer.from_training_pairs(dataset, split.train)
    tensors64 = standardizer.tensors(dataset.reactions, dtype=torch.float64, device=device)
    row = int(dataset.rows_a[split.test[0]])
    reactions = dataset.reactions
    n_atoms = int(reactions.n_atoms[row])
    is_hydrogen = reactions.element_onehot[row, :, K.ELEMENTS.index(1)] > 0.5
    moved, info = rotate_terminal_atom(reactions.positions_angstrom[row], reactions.edge_types[row], n_atoms, is_hydrogen)
    positions = tensors64["positions_angstrom"].clone()
    positions[row] = torch.tensor(moved, dtype=torch.float64, device=positions.device)
    tensors_moved = dict(tensors64, positions_angstrom=positions)
    out = dict(reaction_row=row, rxn_id=int(reactions.reaction_ids[row]), n_atoms=n_atoms, moved_atom=info, cell=cell,
               seed=seed, device=str(device))
    for label, builder in (("EQ", eq_model.build_model), ("GNN3", build_gnn3)):
        T.seed_everything(seed)
        model = builder(cell, reactions.token_width, reactions.n_global, len(K.TARGETS), K.DROPOUT).to(device).double()
        before, after = reaction_vector(model, tensors64, row), reaction_vector(model, tensors_moved, row)
        out[f"max_change_{label}"] = float(np.abs(after - before).max())
        out[f"n_parameters_{label}"] = T.count_parameters(model)
    out["ok"] = bool(out["max_change_EQ"] >= C.EQ2_MIN and out["max_change_GNN3"] <= C.EQ2_MIN)
    out["rule"] = f"EQ change >= {C.EQ2_MIN}, GNN3 change <= {C.EQ2_MIN} (reaction-vector units, float64)"
    return out


# =========================================================================== gates against the GNN3R2 unit records
def gnn3r2_unit(fold: int) -> dict:
    return C.read_json(C.GNN3_CV / f"gnn3_fold{fold}.json")


def gate_std_sha(record: dict, reference: dict, label: str) -> dict:
    mine = [f["std_sha256"] for f in record["final"]]
    theirs = [f["std_sha256"] for f in reference["final"]]
    return dict(gate=label, mine=mine, gnn3r2=theirs, ok=bool(mine == theirs))


def gate_tuning_sy(record: dict, reference: dict) -> dict:
    """AP-4: the tuning target scale of every grid cell equals GNN3R2's (same fold, same cell)."""
    diffs = {}
    for t in record["tune"]:
        if t.get("diverged"):
            continue
        ref = [r for r in reference["tune"] if r["cell"] == t["cell"]]
        diffs[json.dumps(t["cell"], sort_keys=True)] = float(np.abs(np.asarray(t["sy"]) - np.asarray(ref[0]["sy"])).max()) \
            if ref else float("inf")
    return dict(gate="AP-4", max_abs=diffs, tol=C.AP_SY_TOL, ok=bool(max(diffs.values()) <= C.AP_SY_TOL))


def finished_fits(record: dict) -> list:
    """Tune + final fits without the diverged cells (DEC-18), which carry no gate values."""
    return [f for f in record["tune"] + record["final"] if not f.get("diverged")]


def gate_divergence(record: dict) -> dict:
    """Informational: the grid cells whose tuning fit diverged (DEC-18); the unit went on with the finite cells."""
    cells = record.get("diverged_cells") or []
    return dict(gate="diverged", n=len(cells), cells=[f"{c['cell']['n_layers']}x{c['cell']['width']}@ep{c['epoch']}" for c in cells],
                chosen=f"{record['chosen']['cell']['n_layers']}x{record['chosen']['cell']['width']}", ok=True)


def gate_m1_leak_nan(record: dict, parquet: Path, label: str) -> dict:
    fits = finished_fits(record)
    frame = pd.read_parquet(parquet)
    finite = bool(np.isfinite(frame[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all())
    m1 = all(f["gate_M1"]["ok"] for f in fits)
    leak = all(f["leak"]["ok"] for f in fits)
    return dict(gate=label, m1_ok=m1, m1_max=float(max(max(f["gate_M1"]["anti_max"], f["gate_M1"]["self_max"]) for f in fits)),
                leak_ok=leak, finite=finite, n_rows=int(len(frame)), ok=bool(m1 and leak and finite))


def gate_eq1(record: dict) -> dict:
    fits = finished_fits(record)
    changes = [f["fit_checks"]["max_change_kcal"] for f in fits]
    return dict(gate="EQ-1", max_change_kcal=float(max(changes)), per_fit=changes, tol=C.EQ1_TOL,
                ok=bool(all(f["fit_checks"]["ok"] for f in fits)))


def r0_checks(record: dict, parquet: Path, fold: int) -> dict:
    reference = gnn3r2_unit(fold)
    mine = pd.read_parquet(parquet)
    theirs = pd.read_parquet(C.GNN3_CV / f"gnn3_fold{fold}.parquet")
    merged = mine.merge(theirs, on=["pair_id", "target"], suffixes=("", "_ref"), validate="1:1")
    same_pairs = len(merged) == len(mine) == len(theirs)
    yhat_diff = float(np.abs(merged.yhat - merged.yhat_ref).max()) if same_pairs else float("inf")
    sd_diff = float(np.abs(merged.yhat_seed_sd - merged.yhat_seed_sd_ref).max()) if same_pairs else float("inf")
    mae = {t: dict(mine=float(np.abs(g.yhat - g.y).mean()), gnn3r2=float(np.abs(g.yhat_ref - g.y_ref).mean()))
           for t, g in merged.groupby("target")}
    for v in mae.values():
        v["diff"] = abs(v["mine"] - v["gnn3r2"])
    r01 = dict(gate="R0-1", chosen=record["chosen"], gnn3r2=reference["chosen"],
               ok=bool(record["chosen"]["cell"] == reference["chosen"]["cell"]
                       and record["chosen"]["best_epoch"] == reference["chosen"]["best_epoch"]))
    r02 = dict(gate="R0-2", same_pairs=same_pairs, max_abs_yhat=yhat_diff, max_abs_seed_sd=sd_diff, tol=C.R0_YHAT_TOL,
               ok=bool(same_pairs and yhat_diff <= C.R0_YHAT_TOL))
    r03 = dict(gate="R0-3", mae=mae, tol=C.R0_MAE_TOL, ok=bool(same_pairs and all(v["diff"] <= C.R0_MAE_TOL for v in mae.values())))
    std = gate_std_sha(record, reference, "R0-std")
    verdict = "pass" if r02["ok"] else ("pass with deviation (R0-3)" if r03["ok"] else "STOP")
    return {"R0-1": r01, "R0-2": r02, "R0-3": r03, "R0-std": std, "verdict": verdict, "ok": verdict != "STOP",
            "environment": record["environment"], "gnn3r2_environment": reference["environment"]}


def unit_summary(record: dict, gates: dict) -> dict:
    chosen_key = json.dumps(record["chosen"]["cell"], sort_keys=True)
    return dict(name=record["name"], arm=record["arm"], model=record["model"], fold=record["settings"]["fold"],
                n_diverged_cells=len(record.get("diverged_cells") or []),
                code_sha256=json.dumps(record["settings"].get("code_sha256")),
                cell=f"{record['chosen']['cell']['n_layers']}x{record['chosen']['cell']['width']}",
                best_epoch=record["chosen"]["best_epoch"], n_parameters=record["n_parameters"][chosen_key],
                seconds_per_epoch_tune=record["seconds_per_epoch"][chosen_key],
                seconds_per_epoch_final=record["seconds_per_epoch_final"], fit_seconds=record["fit_seconds"],
                wall_seconds=record["wall_seconds"], cached_fits=record["cached_fits"],
                n_train=record["n_train"], n_train_reactions=record["n_train_reactions"], n_test=record["n_test"],
                n_extra_tune=record["n_extra_pairs"]["tune"], n_extra_final=record["n_extra_pairs"]["final"],
                gpu=record["environment"]["gpu"], host=record["host"], slurm_job=record["slurm_job"],
                gates_ok=bool(all(v.get("ok", True) for v in gates.values() if isinstance(v, dict))),
                gates=", ".join(f"{k}={'ok' if v.get('ok') else 'FAIL'}" for k, v in gates.items() if isinstance(v, dict)))


def write_gates(out_dir: Path, record: dict, gates: dict, overall_ok: bool | None = None) -> bool:
    ok = all(v.get("ok", True) for v in gates.values() if isinstance(v, dict)) if overall_ok is None else bool(overall_ok)
    C.write_json(out_dir / f"{record['name']}.gates.json",
                 dict(unit=record["name"], arm=record["arm"], model=record["model"], ok=ok, gates=gates,
                      summary=unit_summary(record, gates), written=time.strftime("%Y-%m-%d %H:%M:%S"),
                      slurm_job=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname()))
    print(f"  {record['name']} gates: " + ", ".join(f"{k} {'ok' if v.get('ok') else 'FAIL'}" for k, v in gates.items()
                                                       if isinstance(v, dict)), flush=True)
    return ok


def write_error_gates(out_dir: Path, name: str, arm: str, model: str, error: Exception) -> None:
    """A TrainingError inside run_unit: record it as a failed gate so collect.py sees a stopped arm, not a missing unit."""
    C.write_json(out_dir / f"{name}.gates.json",
                 dict(unit=name, arm=arm, model=model, ok=False,
                      gates={"training": dict(gate="training", ok=False, error=f"{type(error).__name__}: {error}")},
                      summary=None, written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
                      host=socket.gethostname()))
    print(f"  {name}: TrainingError recorded in {name}.gates.json: {error}", file=sys.stderr, flush=True)


def stopped_arms() -> list[str]:
    report = C.read_json(C.P_REPORT) if C.P_REPORT.is_file() else {}
    return list(report.get("arms_stopped") or [])


def replace_stale(dataset, split, name: str, out_dir: Path, settings: T.UnitSettings) -> dict:
    """--replace-stale (DEC-17/18): unit files made with another fingerprint (code sha256 after a re-registration) are
    moved to <out_dir>/stale/<name>__<time>/ so that the unit is retrained; files with the current fingerprint stay."""
    import shutil
    fingerprint = json.loads(json.dumps(settings.as_dict(dataset, split), default=T._json_default))
    unit_dir, candidates = out_dir / name, []
    for path in [out_dir / f"{name}.json"] + sorted(unit_dir.glob("*.json")) if unit_dir.is_dir() else [out_dir / f"{name}.json"]:
        if path.is_file():
            candidates.append(path)
    stale = [p for p in candidates if json.loads(p.read_text()).get("settings") != fingerprint]
    moved = []
    if stale:
        target = out_dir / "stale" / f"{name}__{time.strftime('%Y%m%d_%H%M%S')}"
        target.mkdir(parents=True, exist_ok=True)
        for path in [out_dir / f"{name}.json", out_dir / f"{name}.parquet", out_dir / f"{name}.gates.json", unit_dir] \
                + sorted(out_dir.glob(f"{name}__seed*.pt")):
            if path.exists():
                shutil.move(str(path), str(target / path.name))
                moved.append(path.name)
        print(f"  {name}: {len(stale)} stale fit records (other fingerprint) -> moved {moved} to {target}", flush=True)
    return dict(stale=[str(p) for p in stale], moved=moved)


# =========================================================================== the arms
REPLACE_STALE = {"on": False}


def run_ctrl(dataset, out_dir: Path, fold: int, log_every: int) -> int:
    split = dataset.fold_split(fold)
    name = C.unit_name("CTRL", fold)
    settings = T.UnitSettings(fold=fold, arm="CTRL", name=name, model_kind="GNN")
    if REPLACE_STALE["on"]:
        replace_stale(dataset, split, name, out_dir, settings)
    try:
        record = T.run_unit(dataset, split, name, out_dir, "CTRL", "GNN", settings, log_every=log_every)
    except T.TrainingError as error:
        write_error_gates(out_dir, name, "CTRL", "GNN", error)
        return 3
    gates = r0_checks(record, out_dir / f"{name}.parquet", fold)
    C.write_json(C.R0_CHECK, dict(spec="docs/specs/IMP3.md 8-2", unit=name, **gates,
                                  written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID")))
    write_gates(out_dir, record, {k: v for k, v in gates.items() if k.startswith("R0")}, overall_ok=gates["ok"])
    print(json.dumps(dict(verdict=gates["verdict"], r01=gates["R0-1"]["ok"], r02=gates["R0-2"]["max_abs_yhat"],
                          r03={t: v["diff"] for t, v in gates["R0-3"]["mae"].items()}), indent=1))
    return 0 if gates["ok"] else 3                        # R0-2 pass, or R0-3 pass with the deviation recorded (8-2)


def run_ap(dataset, out_dir: Path, fold: int, log_every: int) -> int:
    split = dataset.fold_split(fold)
    table, table_sha = load_ap_table(fold)
    name = C.unit_name("AP", fold)
    settings = T.UnitSettings(fold=fold, arm="AP", name=name, model_kind="GNN", extra_sha256=table_sha)
    if REPLACE_STALE["on"]:
        replace_stale(dataset, split, name, out_dir, settings)
    try:
        record = T.run_unit(dataset, split, name, out_dir, "AP", "AP", settings, extra_builder=ap_extra_builder(dataset, table),
                            log_every=log_every)
    except T.TrainingError as error:
        write_error_gates(out_dir, name, "AP", "AP", error)
        return 3
    reference = gnn3r2_unit(fold)
    gates = {"AP-3": gate_std_sha(record, reference, "AP-3"), "AP-4": gate_tuning_sy(record, reference),
             "AP-5": gate_m1_leak_nan(record, out_dir / f"{name}.parquet", "AP-5"), "AP-div": gate_divergence(record)}
    return 0 if write_gates(out_dir, record, gates) else 3


def run_eq(dataset, out_dir: Path, fold: int, log_every: int) -> int:
    split = dataset.fold_split(fold)
    name = C.unit_name("EQ", fold)
    settings = T.UnitSettings(fold=fold, arm="EQ", name=name, model_kind="EQ")
    if REPLACE_STALE["on"]:
        replace_stale(dataset, split, name, out_dir, settings)

    def fit_checks(fit, stage, seed):
        return check_invariance(fit.model, fit.standardizer, dataset, split.test, seed=seed)
    try:
        record = T.run_unit(dataset, split, name, out_dir, "EQ", "EQ", settings, model_builder=eq_model.build_model,
                            fit_checks=fit_checks, log_every=log_every)
    except T.TrainingError as error:
        write_error_gates(out_dir, name, "EQ", "EQ", error)
        return 3
    reference = gnn3r2_unit(fold)
    selftest = C.read_json(C.EQ_SELFTEST) if C.EQ_SELFTEST.is_file() else {}
    gates = {"EQ-1": gate_eq1(record), "EQ-2": dict(gate="EQ-2", source=str(C.EQ_SELFTEST),
                                                   ok=bool((selftest.get("EQ-2") or {}).get("ok", False))),
             "EQ-3": gate_std_sha(record, reference, "EQ-3"), "EQ-4": gate_m1_leak_nan(record, out_dir / f"{name}.parquet", "EQ-4"),
             "EQ-div": gate_divergence(record)}
    return 0 if write_gates(out_dir, record, gates) else 3


def run_lc(dataset, out_dir: Path, fold: int, log_every: int, only: list[str] | None) -> int:
    names = [C.unit_name("LC", fold, C.lc_model(pp, rep)) for pp in C.LC_FRACS for rep in C.LC_REPS]
    unknown = sorted(set(only or []) - set(names))
    if unknown:
        raise SystemExit(f"--units: not units of fold {fold}: {unknown} (expected among {names})")
    failed = []
    for pp in C.LC_FRACS:
        for rep in C.LC_REPS:
            name = C.unit_name("LC", fold, C.lc_model(pp, rep))
            if only and name not in only:
                continue
            path = C.lc_split_path(pp, rep, fold)
            record_split = C.read_json(path)
            split = T.split_from_record(dataset, record_split, name)
            settings = T.UnitSettings(fold=fold, arm="LC", name=name, model_kind="GNN", lc_split_sha256=C.sha256(path))
            if REPLACE_STALE["on"]:
                replace_stale(dataset, split, name, out_dir, settings)
            try:
                record = T.run_unit(dataset, split, name, out_dir, "LC", C.lc_model(pp, rep), settings, log_every=log_every)
            except T.TrainingError as error:
                write_error_gates(out_dir, name, "LC", C.lc_model(pp, rep), error)
                failed.append(name)
                continue
            gates = {"LC-M1": gate_m1_leak_nan(record, out_dir / f"{name}.parquet", "LC-M1"),
                     "LC-split": dict(gate="LC-split", n_cores=len(record_split["cores"]), frac=record_split["frac"],
                                      rep=record_split["rep"], n_train=record["n_train"], ok=True),
                     "LC-div": gate_divergence(record)}
            if not write_gates(out_dir, record, gates):
                failed.append(name)
    return 3 if failed else 0


def selftest(dataset, log_every: int) -> int:
    """EQ-1 / EQ-2 on untrained networks in float64 on the CPU (spec 7-3), plus a 2-epoch GPU smoke fit in deterministic
    mode when a GPU is present (DEC-2: finds operations without a deterministic implementation before the EQ array)."""
    split = dataset.fold_split(4)
    cell = dict(n_layers=4, width=64)
    standardizer = Standardizer.from_training_pairs(dataset, split.train)
    T.seed_everything(K.BASE_SEED)
    model = eq_model.build_model(cell, dataset.reactions.token_width, dataset.reactions.n_global)
    out = {"EQ-1": check_invariance(model, standardizer, dataset, split.test, seed=K.BASE_SEED, device=CPU),
           "EQ-2": check_direction_sensitivity(dataset, split, device=CPU)}
    out["EQ-1"]["note"] = "untrained EQ network, seed 20261019, 4x64, fold 4 test pairs, CPU float64"
    gpu = dict(available=torch.cuda.is_available())
    if torch.cuda.is_available():
        rows = split.inner_train[:256]
        vals = split.inner_val[:128]
        try:
            fits = [T.train_one_fit(dataset, cell, rows, vals, seed=K.BASE_SEED, n_epochs=2, model_builder=eq_model.build_model)
                    for _ in range(2)]
            preds = [T.predictions_kcal(f, dataset, split.test[:64]) for f in fits]
            gpu.update(ok=True, epochs=2, n_pairs=int(len(rows)), rerun_max_abs_diff=float(np.abs(preds[0] - preds[1]).max()),
                       bit_identical=bool(np.array_equal(preds[0], preds[1])), seconds=[f.seconds for f in fits],
                       n_parameters=fits[0].n_parameters, deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
                       gpu_eq1=check_invariance(fits[0].model, fits[0].standardizer, dataset, split.test, seed=K.BASE_SEED))
        except Exception as error:                                           # noqa: BLE001  (reported, see DECISIONS)
            gpu.update(ok=False, error=f"{type(error).__name__}: {error}")
    out["gpu_smoke_fit"] = gpu
    out["environment"] = T.environment()
    out["deterministic_fallback"] = bool(gpu.get("ok") is False and "deterministic" in gpu.get("error", ""))
    out["ok"] = bool(out["EQ-1"]["ok"] and out["EQ-2"]["ok"] and (gpu.get("ok", True) or out["deterministic_fallback"]))
    C.write_json(C.EQ_SELFTEST, dict(spec="docs/specs/IMP3.md 7-3", written=time.strftime("%Y-%m-%d %H:%M:%S"),
                                     slurm_job=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(), **out))
    print(json.dumps(dict(ok=out["ok"], eq1=out["EQ-1"]["max_change_kcal"], eq2_EQ=out["EQ-2"]["max_change_EQ"],
                          eq2_GNN3=out["EQ-2"]["max_change_GNN3"], gpu=gpu), indent=1, default=str))
    if out["deterministic_fallback"]:
        print("GPU smoke fit failed in deterministic mode; EQ training will use warn_only=True (DECISIONS.md DEC-2)")
    return 0 if out["ok"] else 3


def smoke(dataset, arm: str, fold: int, log_every: int) -> int:
    """Tiny end-to-end run of run_unit (2 epochs, one cell, 2 seeds) into $IM/smoke; no gate, no registered output."""
    out_dir = C.IM / "smoke" / "units"
    unit = C.split_unit(fold)
    settings_kw = dict(grid=[dict(n_layers=4, width=64)], seeds=list(K.FINAL_SEEDS[:2]), n_epochs=2)
    table = None
    if arm == "AP":
        table, sha = load_ap_table(fold)
        # the first 4 (fam, b_rxn) reference groups of the fold's training pairs with >= 3 pairs (the extra-pair table's
        # own b_rxn column is the extra pair's second reaction, not the group key); the last group is the inner validation
        pairs = pd.read_csv(C.PAIRS, dtype={"pair_id": str}).set_index("pair_id").loc[unit["train"]]
        sizes = pairs.groupby(["fam", "b_rxn"]).size()
        keys = [k for k, s in sizes.items() if s >= 3][:4]
        members = [sorted(pairs[(pairs.fam == f) & (pairs.b_rxn == b)].index) for f, b in keys]
        ids = sorted(set().union(*members))
        val = members[-1]
        record = dict(train=ids, test=unit["test"][:64], inner_train=[q for q in ids if q not in set(val)], inner_val=val)
    elif arm == "LC":
        rec = C.read_json(C.lc_split_path(25, 0, fold))
        record = dict(train=rec["inner_train"][:96] + rec["inner_val"][:32], test=rec["test"][:64],
                      inner_train=rec["inner_train"][:96], inner_val=rec["inner_val"][:32])
    else:
        record = dict(train=unit["inner_train"][:96] + unit["inner_val"][:32], test=unit["test"][:64],
                      inner_train=unit["inner_train"][:96], inner_val=unit["inner_val"][:32])
    split = T.split_from_record(dataset, record, f"smoke {arm}")
    name = f"SMOKE_{arm}__f{fold}"
    kind = "EQ" if arm == "EQ" else "GNN"
    settings = T.UnitSettings(fold=fold, arm=arm, name=name, model_kind=kind, **settings_kw)
    builder = eq_model.build_model if arm == "EQ" else build_gnn3
    extra = ap_extra_builder(dataset, table) if arm == "AP" else None

    def fit_checks(fit, stage, seed):
        return check_invariance(fit.model, fit.standardizer, dataset, split.test, seed=seed)
    t0 = time.time()
    record = T.run_unit(dataset, split, name, out_dir, arm, arm, settings, model_builder=builder, extra_builder=extra,
                        fit_checks=fit_checks if arm == "EQ" else None, log_every=log_every)
    frame = pd.read_parquet(out_dir / f"{name}.parquet")
    print(json.dumps(dict(smoke=name, seconds=round(time.time() - t0, 1), chosen=record["chosen"], n_rows=int(len(frame)),
                          finite=bool(np.isfinite(frame.yhat).all()), n_extra=record["n_extra_pairs"],
                          n_parameters=record["n_parameters"], arm_col=sorted(frame.arm.unique()),
                          model_col=sorted(frame.model.unique()), cached=record["cached_fits"], device=str(T.DEVICE)),
                     indent=1, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--fold", type=int, choices=range(K.N_FOLDS))
    parser.add_argument("--fold-from-array", action="store_true", help="fold = $SLURM_ARRAY_TASK_ID")
    parser.add_argument("--selftest", action="store_true", help="EQ-1 / EQ-2 before training (arm EQ)")
    parser.add_argument("--smoke", action="store_true", help="tiny run into $IM/smoke (before pre-registration)")
    parser.add_argument("--units", default="", help="LC: comma-separated unit names to run (default all 9 of the fold)")
    parser.add_argument("--replace-stale", action="store_true",
                        help="move unit files made with another fingerprint (code changed and re-registered) aside and retrain")
    parser.add_argument("--out", type=Path, default=C.UNITS)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    REPLACE_STALE["on"] = bool(args.replace_stale)
    if args.fold_from_array:
        args.fold = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if args.fold not in range(K.N_FOLDS):
            parser.error(f"SLURM_ARRAY_TASK_ID {args.fold} not in 0..{K.N_FOLDS - 1}")
    if args.arm == "EQ":
        fallback = C.EQ_SELFTEST.is_file() and bool(C.read_json(C.EQ_SELFTEST).get("deterministic_fallback"))
        warn_only = bool(fallback and not args.selftest)
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        if warn_only:
            warnings.filterwarnings("default", message=".*deterministic.*")     # visible despite PYTHONWARNINGS=ignore
    print(f"[imp3 train_unit] arm={args.arm} fold={args.fold} selftest={args.selftest} smoke={args.smoke} device={T.DEVICE} "
          f"deterministic={torch.are_deterministic_algorithms_enabled()} warn_only={torch.is_deterministic_algorithms_warn_only_enabled()} "
          f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')} host={socket.gethostname()} "
          f"{time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    if not args.smoke:
        prereg.gate()
        if args.arm in stopped_arms():
            print(f"STOP: arm {args.arm} was stopped in Phase P ({C.P_REPORT} arms_stopped)", file=sys.stderr)
            return 3
    dataset = C.dataset()
    if args.selftest:
        if args.arm != "EQ":
            parser.error("--selftest is for --arm EQ")
        return selftest(dataset, args.log_every)
    if args.fold is None:
        parser.error("--fold is required")
    if args.smoke:
        return smoke(dataset, args.arm, args.fold, args.log_every)
    if args.arm == "CTRL":
        if args.fold != 4:
            parser.error("R0 runs on fold 4 (spec 8-2)")
        return run_ctrl(dataset, args.out, args.fold, args.log_every)
    if args.arm == "AP":
        return run_ap(dataset, args.out, args.fold, args.log_every)
    if args.arm == "EQ":
        return run_eq(dataset, args.out, args.fold, args.log_every)
    return run_lc(dataset, args.out, args.fold, args.log_every, [u for u in args.units.split(",") if u])


if __name__ == "__main__":
    sys.exit(main())
