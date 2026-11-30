#!/usr/bin/env python3
"""ABL3 training runner (docs/specs/ABL3.md 3, 4, 5, 7): one arm x one outer fold on the GNN3R2 data.

    python analysis/abl3/train_unit.py --arm CTRL --fold 4              R0: the copy reproduces GNN3R2 fold 4 (7-1)
    python analysis/abl3/train_unit.py --arm B0   --fold <k>            B0 and the 11 ablation arms (7-3)
    python analysis/abl3/train_unit.py --selftest                       C-1 .. C-8 before training (CPU float64, 7-2)
    python analysis/abl3/train_unit.py --arm <ARM> --fold 4 --smoke     tiny run (2 epochs, 1 cell, 2 seeds) into $AB/smoke
    (--fold-from-array: fold = $SLURM_ARRAY_TASK_ID;  --replace-stale: move unit files of another fingerprint aside)
env_d1fu2 via analysis/abl3/jobs/run.slurm (submitted from the repository root), RTX 3090 (gpu1) for training.

Copy of analysis/imp3/train_unit.py with the arms of ABL3: the arm table ab_common.ARM_CONFIG decides the inner model
(ab_models.builder_for), the output wrapper, the grid, the order swap, whether antisymmetry is required, the loss, the
training pairs (pool / reference) and the seeds. Pool arms train on the fold's within-family pairs ($AB/P/fam_train_f<k>),
validate on V_fam and predict every pair of fam_test_f<k> (U-5 .. U-7). Unit gates A-1 .. A-4 -> $AB/units/<name>.gates.json
(R0-1 .. R0-3 also to results/R0_check.json, the self-test to results/C_selftest.json). Exit 0 pass, 2 usage, 3 = a gate
failed (that arm stops, spec 11). The pre-registration gate (prereg.gate) runs first except in --smoke / --selftest.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import sys
import time
from pathlib import Path

os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)          # an inherited value must not change the GNN3 arms (R0, IMP3 DEC-2)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_common as C  # noqa: E402
import prereg  # noqa: E402

C.import_gnn3()
import torch  # noqa: E402

import ab_models as AM  # noqa: E402
import ab_training as T  # noqa: E402
from gnn3 import constants as K  # noqa: E402
from gnn3.data import Standardizer  # noqa: E402
from gnn3.model import build_model as build_gnn3  # noqa: E402
from gnn3.model import make_reaction_batch  # noqa: E402
from gnn3.training import iterate_training_batches  # noqa: E402

ARMS = ("CTRL",) + tuple(C.ARMS)
CPU = torch.device("cpu")
SELFTEST_CELL = dict(n_layers=4, width=64)


# =========================================================================== pools of one fold (5-2)
class FoldPools:
    """The within-family pair tables of one fold as reaction rows: fam_train_f<k> (pool / V_fam source) and fam_test_f<k>."""

    def __init__(self, dataset, fold: int):
        self.fold = fold
        self.paths = {kind: C.pool_path(kind, fold) for kind in ("train", "test")}
        self.sha256 = {kind: C.sha256(p) for kind, p in self.paths.items()}
        row_of = dataset.reactions.row_of
        self.tables, self.rows = {}, {}
        for kind, path in self.paths.items():
            table = pd.read_parquet(path)
            missing = sorted({int(r) for r in np.r_[table.a_rxn, table.b_rxn]} - set(row_of))
            if missing:
                raise T.TrainingError(f"{path}: {len(missing)} reactions without tokens: {missing[:5]}")
            self.tables[kind] = table
            self.rows[kind] = (np.array([row_of[int(r)] for r in table.a_rxn], dtype=int),
                               np.array([row_of[int(r)] for r in table.b_rxn], dtype=int),
                               table[C.CHANNELS].to_numpy(float))

    def subset(self, reaction_rows, kind: str = "train"):
        """(rows_a, rows_b, targets_kcal) of the rows whose two reactions are both in ``reaction_rows``."""
        rows_a, rows_b, targets = self.rows[kind]
        keep = np.isin(rows_a, reaction_rows) & np.isin(rows_b, reaction_rows)
        return rows_a[keep], rows_b[keep], targets[keep]

    def test_pool(self, reaction_rows=None) -> dict:
        """Every row of fam_test (or those inside ``reaction_rows``, smoke) with the attributes the unit parquet carries."""
        rows_a, rows_b, targets = self.rows["test"]
        table = self.tables["test"]
        keep = np.ones(len(rows_a), dtype=bool) if reaction_rows is None else (np.isin(rows_a, reaction_rows) & np.isin(rows_b, reaction_rows))
        return dict(rows_a=rows_a[keep], rows_b=rows_b[keep], targets=targets[keep], a_rxn=table.a_rxn.to_numpy(int)[keep],
                    b_rxn=table.b_rxn.to_numpy(int)[keep], core=table.core.to_numpy(str)[keep],
                    ref_pair_id=table.ref_pair_id.fillna("").to_numpy(str)[keep], ref_sign=table.ref_sign.to_numpy(float)[keep],
                    in_P_main=table.in_P_main.to_numpy(bool)[keep])

    def reactions(self, kind: str) -> np.ndarray:
        rows_a, rows_b, _ = self.rows[kind]
        return np.unique(np.r_[rows_a, rows_b])


def arm_settings(arm: str, fold: int, name: str, pools: FoldPools | None, **overrides) -> T.UnitSettings:
    """UnitSettings of an arm from the arm table (7-3, U-9)."""
    cfg = C.ARM_CONFIG[arm]
    head = {"plain": "plain", "diff": "diff"}.get(cfg["inner"], "antisym")
    base = dict(fold=fold, arm=arm, name=name, model_kind=arm, swap=cfg["swap"], head=head, outputs=4 if cfg["inner"] == "gnn4" else 3,
                loss=cfg["loss"], pairs=cfg["pairs"], pool_sha256=None if pools is None else dict(pools.sha256),
                tune_seed=K.BASE_SEED + cfg["seed"], grid=list(C.grid_of(arm)), seeds=[s + cfg["seed"] for s in K.FINAL_SEEDS])
    base.update(overrides)
    return T.UnitSettings(**base)


# =========================================================================== gates against the GNN3R2 unit records (R0)
def gnn3r2_unit(fold: int) -> dict:
    return C.read_json(C.GNN3_CV / f"gnn3_fold{fold}.json")


def gate_std_sha(record: dict, reference: dict, label: str) -> dict:
    mine = [f["std_sha256"] for f in record["final"]]
    theirs = [f["std_sha256"] for f in reference["final"]]
    return dict(gate=label, mine=mine, gnn3r2=theirs, ok=bool(mine == theirs))


def finished_fits(record: dict) -> list:
    """Tune + final fits without the diverged cells (IMP3 DEC-18), which carry no gate values."""
    return [f for f in record["tune"] + record["final"] if not f.get("diverged")]


def gate_divergence(record: dict) -> dict:
    cells = record.get("diverged_cells") or []
    return dict(gate="A-div", n=len(cells), cells=[f"{c['cell']['n_layers']}x{c['cell']['width']}@ep{c['epoch']}" for c in cells],
                chosen=f"{record['chosen']['cell']['n_layers']}x{record['chosen']['cell']['width']}", ok=True)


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
    r01 = dict(gate="R0-1", chosen=record["chosen"], gnn3r2=reference["chosen"], want=C.R0_EXPECTED,
               ok=bool(record["chosen"]["cell"] == reference["chosen"]["cell"] == C.R0_EXPECTED["cell"]
                       and record["chosen"]["best_epoch"] == reference["chosen"]["best_epoch"] == C.R0_EXPECTED["best_epoch"]))
    r02 = dict(gate="R0-2", same_pairs=same_pairs, max_abs_yhat=yhat_diff, max_abs_seed_sd=sd_diff, tol=C.R0_YHAT_TOL,
               ok=bool(same_pairs and yhat_diff <= C.R0_YHAT_TOL))
    r03 = dict(gate="R0-3", mae=mae, tol=C.R0_MAE_TOL, ok=bool(same_pairs and all(v["diff"] <= C.R0_MAE_TOL for v in mae.values())))
    std = gate_std_sha(record, reference, "R0-std")
    verdict = "pass" if r02["ok"] else ("pass with deviation (R0-3)" if r03["ok"] else "STOP")
    return {"R0-1": r01, "R0-2": r02, "R0-3": r03, "R0-std": std, "verdict": verdict, "ok": verdict != "STOP",
            "environment": record["environment"], "gnn3r2_environment": reference["environment"]}


# =========================================================================== unit gates A-1 .. A-4 (7-4)
def gate_a1(record: dict, frame: pd.DataFrame, pools: FoldPools, dataset, split) -> dict:
    """Leak checks of every fit (U-8 / original), no NaN, the final pool = the whole fam_train table, the test pool's
    reactions = the fold's test reactions (DECISIONS DEC-8)."""
    fits = finished_fits(record)
    leak_ok = all(f["leak"]["ok"] and f["leak"].get("rows", {"ok": True})["ok"] for f in fits)
    columns = [c for c in ("y", "yhat", "yhat_seed_sd", "yhat_rev") if c in frame.columns]
    finite = bool(np.isfinite(frame[columns].to_numpy(float)).all())
    n_train_table = int(len(pools.tables["train"]))
    final_pool_ok = all(f["n_pool"] == n_train_table for f in record["final"]) if record["settings"]["pairs"] == "pool" else True
    test_rows_ok = bool(np.array_equal(pools.reactions("test"), dataset.reactions_of(split.test)))
    return dict(gate="A-1", leak_ok=leak_ok, finite=finite, n_rows=int(len(frame)), final_pool_rows=[f["n_pool"] for f in record["final"]],
                n_train_table=n_train_table, final_pool_is_whole_table=bool(final_pool_ok), test_pool_reactions_equal_test=test_rows_ok,
                ok=bool(leak_ok and finite and final_pool_ok and test_rows_ok))


def gate_a2(record: dict, required: bool) -> dict:
    fits = finished_fits(record)
    m1_max = float(max(max(f["gate_M1"]["anti_max"], f["gate_M1"]["self_max"]) for f in fits))
    m1_ok = all(f["gate_M1"]["ok"] for f in fits)
    return dict(gate="A-2", required=required, m1_ok=m1_ok, m1_max=m1_max, tol=K.ANTISYMMETRY_TOLERANCE_KCAL,
                anti_max=[f["gate_M1"]["anti_max"] for f in fits], self_max=[f["gate_M1"]["self_max"] for f in fits],
                ok=bool(m1_ok or not required))


def gate_a3(frame: pd.DataFrame, required: bool) -> dict:
    """|barrier - (strain + inter + solv)| of the test predictions (exact for SumBarrier arms; recorded for Y4)."""
    wide = frame.pivot_table(index=["a_rxn", "b_rxn"], columns="target", values="yhat", aggfunc="first")
    residual = (wide["barrier"] - wide[["strain", "inter", "solv"]].sum(1)).abs()
    return dict(gate="A-3", required=required, max_abs=float(residual.max()), mean_abs=float(residual.mean()), tol=C.SUM_TOL_KCAL,
                n=int(len(residual)), ok=bool(residual.max() <= C.SUM_TOL_KCAL or not required))


def gate_a4(frame: pd.DataFrame, pools: FoldPools) -> dict:
    want = int(len(pools.tables["test"])) * len(C.CHANNELS)
    registered = C.read_json(C.P_POOLS)["tables"].get(pools.paths["test"].name, {}).get("n_rows") if C.P_POOLS.is_file() else None
    return dict(gate="A-4", n_rows=int(len(frame)), want=want, registered_test_rows=registered,
                ok=bool(len(frame) == want and (registered is None or registered * len(C.CHANNELS) == want)))


def unit_summary(record: dict, gates: dict) -> dict:
    chosen_key = json.dumps(record["chosen"]["cell"], sort_keys=True)
    return dict(name=record["name"], arm=record["arm"], model=record["model"], fold=record["settings"]["fold"],
                n_diverged_cells=len(record.get("diverged_cells") or []), code_sha256=json.dumps(record["settings"].get("code_sha256")),
                cell=f"{record['chosen']['cell']['n_layers']}x{record['chosen']['cell']['width']}",
                best_epoch=record["chosen"]["best_epoch"], n_parameters=record["n_parameters"][chosen_key],
                seconds_per_epoch_tune=record["seconds_per_epoch"][chosen_key],
                seconds_per_epoch_final=record["seconds_per_epoch_final"], fit_seconds=record["fit_seconds"],
                wall_seconds=record["wall_seconds"], cached_fits=record["cached_fits"],
                n_train=record["n_train"], n_train_reactions=record["n_train_reactions"], n_test=record["n_test"],
                n_test_pool=record.get("n_test_pool", 0), n_pool_tune=record.get("n_pool", {}).get("tune", 0),
                n_pool_final=record.get("n_pool", {}).get("final", 0), n_validation_pool=record.get("n_validation_pool", 0),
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


def replace_stale(dataset, split, name: str, out_dir: Path, settings: T.UnitSettings) -> dict:
    """--replace-stale (IMP3 DEC-17): unit files made with another fingerprint are moved to <out_dir>/stale/<name>__<time>/."""
    import shutil
    fingerprint = json.loads(json.dumps(settings.as_dict(dataset, split), default=T._json_default))
    unit_dir, candidates = out_dir / name, []
    fit_records = sorted(unit_dir.glob("tune_*.json")) + sorted(unit_dir.glob("final_*.json")) if unit_dir.is_dir() else []
    for path in [out_dir / f"{name}.json"] + fit_records:     # fit records only: self_rows.json carries no fingerprint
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
    """R0 (7-1): every new argument at its default = im_training's operations; compared with the GNN3R2 fold-4 unit."""
    split = dataset.fold_split(fold)
    name = C.unit_name("CTRL", fold)
    settings = T.UnitSettings(fold=fold, arm="CTRL", name=name, model_kind="GNN")
    if REPLACE_STALE["on"]:
        replace_stale(dataset, split, name, out_dir, settings)
    try:
        record = T.run_unit(dataset, split, name, out_dir, "CTRL", "GNN", settings, model_builder=build_gnn3, log_every=log_every)
    except T.TrainingError as error:
        write_error_gates(out_dir, name, "CTRL", "GNN", error)
        return 3
    gates = r0_checks(record, out_dir / f"{name}.parquet", fold)
    C.write_json(C.R0_CHECK, dict(spec="docs/specs/ABL3.md 7-1", unit=name, **gates,
                                  written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID")))
    write_gates(out_dir, record, {k: v for k, v in gates.items() if k.startswith("R0")}, overall_ok=gates["ok"])
    print(json.dumps(dict(verdict=gates["verdict"], r01=gates["R0-1"]["ok"], r02=gates["R0-2"]["max_abs_yhat"],
                          r03={t: v["diff"] for t, v in gates["R0-3"]["mae"].items()}), indent=1))
    return 0 if gates["ok"] else 3


def arm_components(arm: str, dataset, split, pools: FoldPools, test_reactions=None) -> dict:
    """model_builder, loss_fn, swap, require_antisymmetry, pool_builder, validation_pool, test_pool of one arm (7-3)."""
    cfg = C.ARM_CONFIG[arm]
    inner_rows, train_rows, val_rows = (dataset.reactions_of(split.inner_train), dataset.reactions_of(split.train),
                                        dataset.reactions_of(split.inner_val))

    def pool_builder(stage):
        return pools.subset(inner_rows if stage == "tune" else train_rows)
    validation_pool = pools.subset(val_rows)
    if len(validation_pool[0]) == 0:
        raise T.TrainingError(f"{arm}: V_fam is empty")
    return dict(model_builder=AM.builder_for(arm), loss_fn=T.LOSSES[cfg["loss"]], swap=bool(cfg["swap"]),
                require_antisymmetry=cfg["antisym"] == "required", pool_builder=pool_builder if cfg["pairs"] == "pool" else None,
                validation_pool=validation_pool, test_pool=pools.test_pool(test_reactions))


def run_arm(dataset, arm: str, out_dir: Path, fold: int, log_every: int) -> int:
    split = dataset.fold_split(fold)
    pools = FoldPools(dataset, fold)
    name = C.unit_name(arm, fold)
    settings = arm_settings(arm, fold, name, pools)
    if REPLACE_STALE["on"]:
        replace_stale(dataset, split, name, out_dir, settings)
    try:
        parts = arm_components(arm, dataset, split, pools)
        record = T.run_unit(dataset, split, name, out_dir, arm, arm, settings, log_every=log_every, **parts)
    except T.TrainingError as error:
        write_error_gates(out_dir, name, arm, arm, error)
        return 3
    frame = pd.read_parquet(out_dir / f"{name}.parquet")
    cfg = C.ARM_CONFIG[arm]
    gates = {"A-1": gate_a1(record, frame, pools, dataset, split), "A-2": gate_a2(record, cfg["antisym"] == "required"),
             "A-3": gate_a3(frame, bool(cfg["sum"])), "A-4": gate_a4(frame, pools), "A-div": gate_divergence(record)}
    return 0 if write_gates(out_dir, record, gates) else 3


# =========================================================================== self-test C-1 .. C-8 (7-2)
def _model64(arm: str, dataset, scale, cell=None, seed: int = K.BASE_SEED):
    T.seed_everything(seed)
    cell = cell or (C.GRID_WIDTH[0] if C.ARM_CONFIG[arm]["grid"] == "width" else SELFTEST_CELL)
    model = AM.builder_for(arm)(cell, dataset.reactions.token_width, dataset.reactions.n_global, len(K.TARGETS), K.DROPOUT)
    model = model.to(CPU).double()                           # cast first: the scale is then stored exactly (C-3, review fix)
    if hasattr(model, "set_target_scale"):
        model.set_target_scale(scale)
    return model.eval()


def _f(model, tensors, rows_a, rows_b, scale):
    return T.predict_pairs_fast(model, tensors, rows_a, rows_b) * scale


def selftest(dataset) -> int:
    split = dataset.fold_split(4)
    pools = FoldPools(dataset, 4)
    standardizer = Standardizer.from_training_pairs(dataset, split.train)
    scale = standardizer.target_scale
    tensors = standardizer.tensors(dataset.reactions, dtype=torch.float64, device=CPU)
    rng = np.random.default_rng(K.BASE_SEED)
    rows_a_all, rows_b_all, _ = pools.rows["test"]
    pick = rng.choice(len(rows_a_all), size=200, replace=False)
    a, b = rows_a_all[pick], rows_b_all[pick]
    test_rows = pools.reactions("test")
    out = {}
    # C-1 antisymmetry of every untrained model but PLAIN / PLAINFLIP;  C-6 PLAIN is not antisymmetric
    c1, c6 = {}, {}
    for arm in C.ARMS:
        model = _model64(arm, dataset, scale)
        anti = float(np.abs(_f(model, tensors, a, b, scale) + _f(model, tensors, b, a, scale)).max())
        self_value = float(np.abs(_f(model, tensors, a, a, scale)).max())
        if C.ARM_CONFIG[arm]["inner"] == "plain":
            c6[arm] = dict(anti_max=anti, ok=bool(anti >= C.SELFTEST_MIN))
        else:
            c1[arm] = dict(anti_max=anti, self_max=self_value, ok=bool(anti <= C.SELFTEST_TOL and self_value <= C.SELFTEST_TOL))
    out["C-1"] = dict(per_arm=c1, n=200, tol=C.SELFTEST_TOL, ok=all(v["ok"] for v in c1.values()))
    out["C-6"] = dict(per_arm=c6, n=200, min=C.SELFTEST_MIN, ok=all(v["ok"] for v in c6.values()))
    # C-2 DIFF transitivity on 200 random reaction triplets
    model = _model64("DIFF", dataset, scale)
    triplets = np.stack([rng.choice(test_rows, size=3, replace=False) for _ in range(200)])
    x, y, z = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    violation = float(np.abs(_f(model, tensors, x, z, scale) - _f(model, tensors, x, y, scale) - _f(model, tensors, y, z, scale)).max())
    out["C-2"] = dict(arm="DIFF", n=200, max_abs=violation, tol=C.SELFTEST_TOL, ok=bool(violation <= C.SELFTEST_TOL))
    # C-3 SumBarrier: 4th column x s_4 = sum of the first three x their scale; forward before set_target_scale raises
    model = _model64("B0", dataset, scale)
    output = T.predict_pairs_fast(model, tensors, a, b)
    residual = float(np.abs(output[:, 3] * scale[3] - (output[:, :3] * scale[:3]).sum(1)).max())
    T.seed_everything(K.BASE_SEED)
    unset = AM.builder_for("B0")(SELFTEST_CELL, dataset.reactions.token_width, dataset.reactions.n_global).to(CPU).double().eval()
    try:
        T.predict_pairs_fast(unset, tensors, a[:4], b[:4])
        raised = False
    except RuntimeError:
        raised = True
    out["C-3"] = dict(max_abs=residual, tol=C.SELFTEST_TOL, forward_before_scale_raises=raised, ok=bool(residual <= C.SELFTEST_TOL and raised))
    # C-4 invariances: G ignores atoms, A ignores the global features, A0G ignores the bonds
    c4 = {}
    perturbed_atoms = dict(tensors, atom_features=tensors["atom_features"] + torch.randn_like(tensors["atom_features"]),
                           positions_angstrom=tensors["positions_angstrom"] + torch.randn_like(tensors["positions_angstrom"]))
    perturbed_global = dict(tensors, global_features=tensors["global_features"] + torch.randn_like(tensors["global_features"]))
    no_edges = dict(tensors, edge_types=torch.zeros_like(tensors["edge_types"]))
    for arm, other in (("G", perturbed_atoms), ("A", perturbed_global), ("A0G", no_edges)):
        model = _model64(arm, dataset, scale)
        change = float(np.abs(_f(model, tensors, a, b, scale) - _f(model, other, a, b, scale)).max())
        c4[arm] = dict(max_change=change, ok=bool(change <= C.SELFTEST_TOL))
    control = _model64("B0", dataset, scale)                           # B0 must react to all three (the check is not vacuous)
    c4["B0_control"] = {name: float(np.abs(_f(control, tensors, a, b, scale) - _f(control, other, a, b, scale)).max())
                        for name, other in (("atoms", perturbed_atoms), ("global", perturbed_global), ("edges", no_edges))}
    c4["B0_control"]["ok"] = bool(all(v >= C.SELFTEST_MIN for k, v in c4["B0_control"].items() if k != "ok"))
    out["C-4"] = dict(per_arm=c4, tol=C.SELFTEST_TOL, ok=all(v["ok"] for v in c4.values()))
    # C-5 swap=False: the same pair order as swap=True, no pair reversed (reference epoch and pool epoch)
    targets = torch.tensor(dataset.targets_kcal[split.inner_train][:500] / scale, dtype=torch.float32)
    ra, rb = dataset.rows_a[split.inner_train][:500], dataset.rows_b[split.inner_train][:500]
    with_swap = list(iterate_training_batches(np.random.default_rng(7), ra, rb, targets, 64))
    without = list(T.iterate_training_batches_noswap(np.random.default_rng(7), ra, rb, targets, 64))
    pool_rows = pools.subset(dataset.reactions_of(split.inner_train))
    pool_targets = torch.tensor(pool_rows[2] / T.pool_target_scale(pool_rows[2]), dtype=torch.float32)
    pool_with = list(T.iterate_pool_batches(np.random.default_rng(7), pool_rows[0], pool_rows[1], pool_targets, 300, 64, True))
    pool_without = list(T.iterate_pool_batches(np.random.default_rng(7), pool_rows[0], pool_rows[1], pool_targets, 300, 64, False))
    table_pairs = set(zip(ra.tolist(), rb.tolist()))
    pool_pairs = set(zip(pool_rows[0].tolist(), pool_rows[1].tolist()))

    def same_order_no_flip(with_s, without_s, allowed):
        same, flipped, in_table, n_swapped = True, 0, True, 0
        for (xa, xb, _), (ya, yb, _) in zip(with_s, without_s):
            same &= len(xa) == len(ya) and bool(np.all((xa == ya) & (xb == yb) | (xa == yb) & (xb == ya)))
            n_swapped += int(((xa == yb) & (xb == ya) & (xa != xb)).sum())
            flipped += int(sum((p, q) not in allowed for p, q in zip(ya.tolist(), yb.tolist())))
        return dict(same_order=bool(same and len(with_s) == len(without_s)), n_reversed_without_swap=flipped,
                    n_swapped_with_swap=n_swapped, ok=bool(same and flipped == 0 and n_swapped > 0))
    out["C-5"] = dict(reference=same_order_no_flip(with_swap, without, table_pairs), pool=same_order_no_flip(pool_with, pool_without, pool_pairs))
    out["C-5"]["ok"] = bool(out["C-5"]["reference"]["ok"] and out["C-5"]["pool"]["ok"])
    # C-7 predict_pairs_fast = model(batch, index_a, index_b) in eval mode (500 random pairs, float64)
    pick7 = rng.choice(len(rows_a_all), size=500, replace=False)
    a7, b7 = rows_a_all[pick7], rows_b_all[pick7]
    c7 = {}
    for arm in C.ARMS:
        model = _model64(arm, dataset, scale)
        fast = T.predict_pairs_fast(model, tensors, a7, b7)
        with torch.no_grad():
            batch, index_a, index_b = make_reaction_batch(tensors, a7, b7)
            direct = model(batch, index_a, index_b).double().cpu().numpy()
        c7[arm] = dict(max_abs=float(np.abs(fast - direct).max()), ok=bool(np.abs(fast - direct).max() <= C.SELFTEST_TOL))
    out["C-7"] = dict(per_arm=c7, n=500, tol=C.SELFTEST_TOL, ok=all(v["ok"] for v in c7.values()))
    # C-8 pool target scale = column std (ddof 0) computed separately
    separate = np.sqrt(((pool_rows[2] - pool_rows[2].mean(0)) ** 2).mean(0))
    difference = float(np.abs(T.pool_target_scale(pool_rows[2]) - separate).max())
    out["C-8"] = dict(max_abs=difference, tol=1e-12, scale=T.pool_target_scale(pool_rows[2]).tolist(), n_pool=int(len(pool_rows[0])),
                      ok=bool(difference <= 1e-12))
    bad = [k for k, v in out.items() if not v["ok"]]
    report = dict(spec="docs/specs/ABL3.md 7-2", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
                  host=socket.gethostname(), device="cpu float64", cell=SELFTEST_CELL, fold=4, all_pass=not bad, failed=bad,
                  environment=T.environment(), checks=out)
    C.write_json(C.SELFTEST, report)
    print(json.dumps(dict(all_pass=not bad, failed=bad, **{k: v["ok"] for k, v in out.items()},
                          C1_max={a: v["anti_max"] for a, v in c1.items()}, C6=c6, C2=violation, C3=residual, C8=difference), indent=1, default=str))
    return 0 if not bad else 3


# =========================================================================== smoke
def smoke(dataset, arm: str, fold: int, log_every: int) -> int:
    """Tiny end-to-end run of run_unit (2 epochs, one cell, 2 seeds) into $AB/smoke; no gate, no registered output."""
    out_dir = C.AB / "smoke" / "units"
    unit = C.split_unit(fold)
    record = dict(train=unit["inner_train"][:96] + unit["inner_val"][:32], test=unit["test"][:64],
                  inner_train=unit["inner_train"][:96], inner_val=unit["inner_val"][:32])
    split = T.split_from_record(dataset, record, f"smoke {arm}")
    name = f"SMOKE_{arm}__f{fold}"
    t0 = time.time()
    if arm == "CTRL":
        settings = T.UnitSettings(fold=fold, arm=arm, name=name, model_kind="GNN", grid=[SELFTEST_CELL], seeds=list(K.FINAL_SEEDS[:2]), n_epochs=2)
        parts = dict(model_builder=build_gnn3)
    else:
        pools = FoldPools(dataset, fold)
        cell = C.GRID_WIDTH[0] if C.ARM_CONFIG[arm]["grid"] == "width" else SELFTEST_CELL
        settings = arm_settings(arm, fold, name, pools, grid=[cell], seeds=[s + C.ARM_CONFIG[arm]["seed"] for s in K.FINAL_SEEDS[:2]], n_epochs=2)
        parts = arm_components(arm, dataset, split, pools, test_reactions=dataset.reactions_of(split.test))
        if len(parts["test_pool"]["rows_a"]) == 0:
            raise SystemExit(f"smoke {arm}: empty test pool")
    replace_stale(dataset, split, name, out_dir, settings)   # smoke output is never a result: always move stale records aside
    record = T.run_unit(dataset, split, name, out_dir, arm, arm, settings, log_every=log_every, **parts)
    frame = pd.read_parquet(out_dir / f"{name}.parquet")
    summary = dict(smoke=name, seconds=round(time.time() - t0, 1), chosen=record["chosen"], n_rows=int(len(frame)),
                   finite=bool(np.isfinite(frame.yhat).all()), n_pool=record["n_pool"], n_test_pool=record["n_test_pool"],
                   n_validation_pool=record["n_validation_pool"], n_parameters=record["n_parameters"], cached=record["cached_fits"],
                   device=str(T.DEVICE), m1=[f["gate_M1"] for f in record["final"]])
    if arm != "CTRL":
        summary["sum_residual_max"] = gate_a3(frame, False)["max_abs"]
    print(json.dumps(summary, indent=1, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--fold", type=int, choices=range(K.N_FOLDS))
    parser.add_argument("--fold-from-array", action="store_true", help="fold = $SLURM_ARRAY_TASK_ID")
    parser.add_argument("--selftest", action="store_true", help="C-1 .. C-8 before training (CPU float64)")
    parser.add_argument("--smoke", action="store_true", help="tiny run into $AB/smoke (before pre-registration)")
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
    print(f"[abl3 train_unit] arm={args.arm} fold={args.fold} selftest={args.selftest} smoke={args.smoke} device={T.DEVICE} "
          f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')} host={socket.gethostname()} {time.strftime('%Y-%m-%d %H:%M:%S')}",
          flush=True)
    if not args.smoke and not args.selftest:
        prereg.gate()
    dataset = C.dataset()
    if args.selftest:
        return selftest(dataset)
    if args.arm is None or args.fold is None:
        parser.error("--arm and --fold are required")
    if args.smoke:
        return smoke(dataset, args.arm, args.fold, args.log_every)
    if args.arm == "CTRL":
        if args.fold != 4:
            parser.error("R0 runs on fold 4 (spec 7-1)")
        return run_ctrl(dataset, args.out, args.fold, args.log_every)
    return run_arm(dataset, args.arm, args.out, args.fold, args.log_every)


if __name__ == "__main__":
    sys.exit(main())
