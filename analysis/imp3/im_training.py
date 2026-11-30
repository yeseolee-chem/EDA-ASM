"""Training GNN3: one fit with early stopping and the per-unit tune / final procedure.

IMP3 copy of gnn3/gnn3/training.py (docs/specs/IMP3.md 3-3). Changed against the original, nothing else:
    T-1  train_one_fit(..., model_builder=build_model, extra_pairs=None): with both defaults the operations and the
         random-number calls are exactly the original ones (checked by R0);
    T-2  iterate_training_batches_extra: the AP epoch rule of spec 6-2 (used only when extra_pairs is given; without
         extra pairs the original iterate_training_batches is called);
    T-3  run_unit(dataset, split, name, out_dir, arm, ...) replaces run_cross_validation_unit(dataset, fold, out_dir);
         split_from_record builds a FoldSplit from any split record (LC);
    T-4  fit-level cache: <out_dir>/<name>/tune_<i>.json, final_<j>.json + .npy, <out_dir>/<name>__seed<j>.pt;
    T-5  UnitSettings.as_dict adds code "imp3-1", arm, name, model kind, extra-pair / LC split sha256 and the sha256 of
         this file (and eq_model.py for EQ), so a code fix after pre-registration refuses every cached fit;
    T-6  save_model_file records model "GNN" or "EQ";
    T-7  unit json adds n_parameters, seconds per epoch, n_extra_pairs.
seed_everything, identity_penalty_loss, swap_pair_order, iterate_training_batches, check_antisymmetry, check_no_leak and
predictions_kcal are IMPORTED from gnn3.training (spec 3-3 last bullet); PairDataset / Standardizer / FoldSplit from
gnn3.data; the model from gnn3.model. train_one_fit is the original fit loop with the two extra arguments.

Rules (identical to the published runs, see gnn3/gnn3/constants.py):
    * standardise features with the training reactions, targets with the training pairs (``Standardizer``);
    * loss = mean |f - y| (standardised) + 0.1 * mean |barrier - (strain + inter + solv)| / s_barrier (kcal scale);
    * AdamW (lr 1e-3, weight decay 1e-4), cosine learning-rate decay over 300 epochs, dropout 0.1, 64 pairs per step;
    * every epoch the pairs are shuffled and each pair is randomly presented as (a, b) or (b, a) with the sign of its
      target flipped accordingly (order augmentation; the antisymmetric head makes both views consistent);
    * tuning: each grid cell is trained on the inner-training pairs with early stopping (patience 30) on the
      inner-validation pairs; the cell with the lowest validation metric (mean of the 4 standardised MAEs) wins;
    * final: the winning cell is retrained on all outer-training pairs for exactly its best epoch count, with 5 seeds;
      the test prediction is the mean of the 5 (their standard deviation = "seed spread").
"""
from __future__ import annotations

import copy
import json
import os
import socket
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import constants as K  # noqa: E402
from gnn3.data import FoldSplit, PairDataset, Standardizer, default_device, file_sha256, list_sha256  # noqa: E402
from gnn3.model import GNNPairModel, build_model, make_reaction_batch, predict_standardized  # noqa: E402
from gnn3.training import (check_antisymmetry, check_no_leak, identity_penalty_loss,  # noqa: E402
                           iterate_training_batches, predictions_kcal, seed_everything, swap_pair_order)

# Deterministic cuDNN kernels (= fu2/train.py module settings, also set by gnn3.training on import).
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = default_device()
CODE_VERSION = "imp3-1"                                  # T-5 (the original was "gnn3-clean-1")
PREDICTION_COLUMNS = ["pair_id", "ref_kind", "pos", "fold", "rung", "arm", "model", "target", "y", "yhat", "base", "beta",
                      "yhat_seed_sd"]                  # = the original K_predictions / KM_predictions columns
CODE_FILES = {"GNN": ("im_training.py",), "EQ": ("im_training.py", "eq_model.py")}      # T-5 code identity per model kind


class TrainingError(RuntimeError):
    """A fit produced non-finite numbers, a check failed, or a cached result does not match the current settings."""


class DivergenceError(TrainingError):
    """The training loss or the validation metric became non-finite (DEC-18): the fit diverged under the shared rules."""

    def __init__(self, message: str, epoch: int, history: list):
        super().__init__(message)
        self.epoch, self.history = epoch, history


def code_sha256(model_kind: str) -> dict:
    return {name: C.sha256(C.HERE / name) for name in CODE_FILES[model_kind]}


# =========================================================================== batches with extra pairs (T-2)
def iterate_training_batches_extra(rng: np.random.Generator, rows_a_all: np.ndarray, rows_b_all: np.ndarray,
                                   targets_std: torch.Tensor, extra_rows_a: np.ndarray, extra_rows_b: np.ndarray,
                                   extra_targets_std: torch.Tensor, batch_size: int):
    """One epoch of training batches with the AP extra pairs (spec 6-2).

    With n reference pairs and a pool of m extra pairs: 1. ``pick = rng.choice(m, size=min(n, m), replace=False)``;
    2. the reference pairs are followed by the picked extra pairs (length n + |pick|); 3. ``order = rng.permutation``,
    ``swap = rng.random < 0.5`` over that list; 4. batches of ``batch_size``, swapped pairs presented as (b, a) with the
    target negated. The rng calls happen in the order 1 -> 3. All targets share the same ``target_scale``.
    """
    n_pairs, n_extra = len(rows_a_all), len(extra_rows_a)
    pick = rng.choice(n_extra, size=min(n_pairs, n_extra), replace=False)
    rows_a_epoch = np.concatenate([rows_a_all, extra_rows_a[pick]])
    rows_b_epoch = np.concatenate([rows_b_all, extra_rows_b[pick]])
    targets_epoch = torch.cat([targets_std, extra_targets_std[torch.as_tensor(pick, device=extra_targets_std.device)]])
    n_total = len(rows_a_epoch)
    order, swap = rng.permutation(n_total), rng.random(n_total) < 0.5
    for start in range(0, n_total, batch_size):
        chosen = order[start:start + batch_size]
        rows_a, rows_b, sign = swap_pair_order(rows_a_epoch[chosen], rows_b_epoch[chosen], swap[chosen])
        targets = targets_epoch[torch.as_tensor(chosen, device=targets_epoch.device)] * torch.as_tensor(
            sign[:, None], dtype=targets_epoch.dtype, device=targets_epoch.device)
        yield rows_a, rows_b, targets


# =========================================================================== one fit (T-1)
@dataclass
class FitResult:
    """Outcome of ``train_one_fit`` (= gnn3.training.FitResult + n_parameters, n_extra_pairs)."""

    model: GNNPairModel
    standardizer: Standardizer
    tensors: dict
    history: list
    best_epoch: int
    best_validation: float
    best_validation_per_target: list | None
    seconds: float
    n_parameters: int = 0                                # T-7
    n_extra_pairs: int = 0                               # T-7

    @property
    def target_scale(self) -> np.ndarray:
        return self.standardizer.target_scale

    @property
    def seconds_per_epoch(self) -> float:
        return self.seconds / max(1, len(self.history))


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def train_one_fit(dataset: PairDataset, cell: dict, train_pairs, validation_pairs=None, seed: int = K.BASE_SEED,
                  n_epochs: int = K.MAX_EPOCHS, patience: int = K.PATIENCE_EPOCHS, dropout: float = K.DROPOUT,
                  batch_size: int = K.BATCH_SIZE_PAIRS, log_every: int | None = None, model_builder=build_model,
                  extra_pairs=None) -> FitResult:
    """Train one network on ``train_pairs`` (= gnn3.training.train_one_fit = fu2 train.fit).

    Parameters
    ----------
    dataset : PairDataset
    cell : dict(n_layers, width)
    train_pairs : array [n_train] int
        Pair rows used for the gradient steps AND for every standardisation statistic.
    validation_pairs : array [n_val] int, optional
        When given: evaluated after every epoch, early stopping with ``patience``, the weights of the best epoch are
        returned. When None: exactly ``n_epochs`` epochs (the final fits).
    seed : int
        Resets numpy / torch random generators; also seeds the shuffling generator.
    n_epochs, patience, dropout, batch_size, log_every : see constants.py
    model_builder : callable(cell, token_width, n_global, n_outputs, dropout) -> nn.Module   (T-1; default = GNN3)
    extra_pairs : (rows_a, rows_b, targets_kcal) arrays, optional   (T-1; AP: the epoch rule of spec 6-2)
        Extra training pairs given as reaction rows and kcal/mol targets [m, 4]; they take no part in the
        standardisation statistics and are scaled with the training-pair ``target_scale``.

    Returns
    -------
    FitResult
        best_epoch = epoch of the lowest validation metric (1-based), or n_epochs without validation.

    Raises
    ------
    TrainingError
        A non-finite loss or validation value.
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    standardizer = Standardizer.from_training_pairs(dataset, train_pairs)
    tensors = standardizer.tensors(dataset.reactions)
    target_scale = torch.tensor(standardizer.target_scale, dtype=torch.float32, device=DEVICE)
    train_targets = torch.tensor(dataset.targets_kcal[train_pairs] / standardizer.target_scale, dtype=torch.float32,
                                 device=DEVICE)
    model = model_builder(cell, dataset.reactions.token_width, dataset.reactions.n_global, len(K.TARGETS),
                          dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=K.LEARNING_RATE, weight_decay=K.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=K.MAX_EPOCHS)
    rows_a_all, rows_b_all = dataset.rows_a[train_pairs], dataset.rows_b[train_pairs]
    if extra_pairs is not None:                                                  # T-1 / T-2 (AP only)
        extra_rows_a, extra_rows_b, extra_targets_kcal = extra_pairs
        extra_rows_a, extra_rows_b = np.asarray(extra_rows_a, dtype=int), np.asarray(extra_rows_b, dtype=int)
        if len(extra_rows_a) == 0:
            raise TrainingError("extra_pairs given but empty")
        extra_targets = torch.tensor(np.asarray(extra_targets_kcal, dtype=float) / standardizer.target_scale,
                                     dtype=torch.float32, device=DEVICE)
    history, best = [], dict(value=np.inf, epoch=0, state=None, per_target=None)
    start = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses = []
        if extra_pairs is None:
            batches = iterate_training_batches(rng, rows_a_all, rows_b_all, train_targets, batch_size)
        else:
            batches = iterate_training_batches_extra(rng, rows_a_all, rows_b_all, train_targets, extra_rows_a,
                                                     extra_rows_b, extra_targets, batch_size)
        for rows_a, rows_b, targets in batches:
            batch, index_a, index_b = make_reaction_batch(tensors, rows_a, rows_b)
            loss, l1, penalty = identity_penalty_loss(model(batch, index_a, index_b), targets, target_scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append((float(loss), float(l1), float(penalty)))
        schedule.step()
        record = dict(epoch=epoch, loss=float(np.mean([x[0] for x in losses])), l1=float(np.mean([x[1] for x in losses])),
                      pen=float(np.mean([x[2] for x in losses])), t=time.time() - start)
        if not all(np.isfinite([value for triple in losses for value in triple])):
            raise DivergenceError(f"training loss not finite at epoch {epoch} (cell {cell})", epoch, history)
        if validation_pairs is not None:
            prediction = predict_standardized(model, tensors, dataset.rows_a[validation_pairs],
                                              dataset.rows_b[validation_pairs])
            mae_per_target = np.abs(prediction - dataset.targets_kcal[validation_pairs] / standardizer.target_scale).mean(0)
            record["val"] = float(mae_per_target[K.VALIDATION_INDICES].mean())
            if not np.isfinite(record["val"]):
                raise DivergenceError(f"validation metric not finite at epoch {epoch} (cell {cell})", epoch, history)
            if record["val"] < best["value"]:
                best = dict(value=record["val"], epoch=epoch, state=copy.deepcopy(model.state_dict()),
                            per_target=mae_per_target.tolist())
        history.append(record)
        if log_every and (epoch % log_every == 0 or epoch == 1):
            print(f"    ep {epoch} {record}", flush=True)
        if validation_pairs is not None and epoch - best["epoch"] >= patience:
            break
    if validation_pairs is not None:
        if best["state"] is None or best["epoch"] < 1:
            raise TrainingError(f"no finite best epoch (cell {cell})")
        model.load_state_dict(best["state"])
    return FitResult(model, standardizer, tensors, history, best["epoch"] if validation_pairs is not None else n_epochs,
                     best["value"], best["per_target"], time.time() - start, count_parameters(model),
                     0 if extra_pairs is None else int(len(extra_rows_a)))


def check_extra_pairs(dataset: PairDataset, extra_pairs, fit_pairs, test_pairs) -> dict:
    """AP: every extra pair joins two training reactions of this fit and no test reaction; a != b.

    Raises
    ------
    TrainingError
        On a violation.
    """
    rows_a, rows_b, _ = extra_pairs
    rows_a, rows_b = np.asarray(rows_a, dtype=int), np.asarray(rows_b, dtype=int)
    fit_reactions = set(dataset.reactions_of(fit_pairs).tolist())
    test_reactions = set(dataset.reactions_of(test_pairs).tolist()) if len(np.asarray(test_pairs)) else set()
    used = set(rows_a.tolist()) | set(rows_b.tolist())
    if used & test_reactions:
        raise TrainingError("extra pairs: a test reaction is among the extra pairs")
    if not used <= fit_reactions:
        raise TrainingError("extra pairs: a reaction outside the fit's training reactions")
    if (rows_a == rows_b).any():
        raise TrainingError("extra pairs: a == b")
    return dict(n_extra=int(len(rows_a)), n_extra_reactions=len(used), test_overlap=0, ok=True)


# =========================================================================== saving
def save_model_file(path: Path, fit: FitResult, cell: dict, dataset: PairDataset, extra: dict, model_kind: str = "GNN") -> None:
    """Write one trained network atomically (torch.save) with everything needed to use it later
    (= gnn3.training.save_model_file; T-6: model "GNN" or "EQ").

    File keys: state (weights), cell, std (mu, sd, gmu, gsd, sy), layout (token layout), d_in, d_glob, TARGETS,
    M (10 -> 4 matrix rows), model, variant "A+G", code_version, plus ``extra``.
    """
    from gnn3.channels import channel_matrix
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state=fit.model.state_dict(), cell=cell, std=fit.standardizer.as_saved(),
                   layout=dataset.reactions.layout.as_saved(), d_in=int(dataset.reactions.token_width),
                   d_glob=int(dataset.reactions.n_global), TARGETS=list(K.TARGETS), M=channel_matrix().tolist(),
                   model=model_kind, variant=K.VARIANT, code_version=CODE_VERSION, **extra)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
    os.replace(temporary, path)


def write_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    np.save(temporary, np.ascontiguousarray(values))
    os.replace(temporary, path)


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def environment() -> dict:
    """Software and GPU versions (recorded in every result)."""
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", numpy=np.__version__,
                pandas=pd.__version__, deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
                deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


# =========================================================================== splits (T-3)
def split_from_record(dataset: PairDataset, record: dict, name: str = "split") -> FoldSplit:
    """A FoldSplit from any record with the lists train / test / inner_train / inner_val of pair ids
    (= PairDataset.fold_split with the record given instead of read from the T1 files; same checks)."""
    lists, dropped = {}, {}
    for list_name in K.FOLD_LISTS:
        rows = np.array([dataset.row_of_pair[q] for q in record[list_name]], dtype=int)
        keep = dataset.usable_pair[rows]
        lists[list_name] = rows[keep]
        dropped[list_name] = dict(no_tokens=int((~dataset.has_tokens[rows]).sum()), not_usable=int((~keep).sum()))
    as_set = {n: set(lists[n].tolist()) for n in K.FOLD_LISTS}
    if as_set["test"] & as_set["train"]:
        raise TrainingError(f"{name}: test pair in train")
    if as_set["inner_train"] | as_set["inner_val"] != as_set["train"] or as_set["inner_train"] & as_set["inner_val"]:
        raise TrainingError(f"{name}: inner lists do not partition the training list")
    if set(dataset.reactions_of(lists["test"]).tolist()) & set(dataset.reactions_of(lists["train"]).tolist()):
        raise TrainingError(f"{name}: a test reaction is also a training reaction")
    ids = {n: dataset.pair_ids(lists[n]) for n in K.FOLD_LISTS}
    return FoldSplit(**lists, dropped=dropped,
                     pairs_sha256=list_sha256(ids["train"] + ["|"] + ids["test"] + ["|"] + ids["inner_train"] + ["|"]
                                              + ids["inner_val"]),
                     validation_sha256=list_sha256(ids["inner_val"]), test_sha256=list_sha256(ids["test"]))


# =========================================================================== one unit (T-3 / T-4)
@dataclass
class UnitSettings:
    """Everything that determines a unit's result (stored with it; a mismatch refuses the cache)."""

    fold: int
    arm: str = "CTRL"
    name: str = ""
    model_kind: str = "GNN"                              # "GNN" or "EQ" (T-5)
    extra_sha256: str | None = None                      # AP: sha256 of the fold's extra-pair table (T-5)
    lc_split_sha256: str | None = None                   # LC: sha256 of the split file (T-5)
    grid: list = field(default_factory=lambda: list(K.GRID))
    seeds: list = field(default_factory=lambda: list(K.FINAL_SEEDS))
    n_epochs: int = K.MAX_EPOCHS

    def as_dict(self, dataset: PairDataset, split) -> dict:
        return dict(code=CODE_VERSION, code_sha256=code_sha256(self.model_kind), arm=self.arm, name=self.name,
                    model=self.model_kind, fold=self.fold, grid=self.grid, seeds=self.seeds, n_epochs=self.n_epochs,
                    split_pairs_sha256=split.pairs_sha256, inputs_sha256=dataset.sha256, extra_sha256=self.extra_sha256,
                    lc_split_sha256=self.lc_split_sha256,
                    rules=dict(lam=K.IDENTITY_PENALTY_WEIGHT, lr=K.LEARNING_RATE, wd=K.WEIGHT_DECAY, dropout=K.DROPOUT,
                               batch=K.BATCH_SIZE_PAIRS, max_epochs=K.MAX_EPOCHS, patience=K.PATIENCE_EPOCHS,
                               tune_seed=K.BASE_SEED))


def _cached_fit(path: Path, fingerprint: dict, stage: str, index: int, chosen: dict | None = None):
    """The fit record at ``path`` when it exists with the same unit fingerprint / stage / index (T-4); a final fit must
    also have been trained with the currently chosen cell and epoch count."""
    if not path.is_file():
        return None
    old = json.loads(path.read_text())
    if old.get("settings") != fingerprint or old.get("stage") != stage or old.get("index") != index:
        raise TrainingError(f"{path} was made with other settings / inputs (delete the unit folder to retrain)")
    if chosen is not None and (old["result"].get("cell") != chosen["cell"] or old["result"].get("epochs") != chosen["best_epoch"]):
        raise TrainingError(f"{path} was trained with another cell / epoch count than the one now chosen: "
                            f"{old['result'].get('cell')} x {old['result'].get('epochs')} vs {chosen}")
    return old


def run_unit(dataset: PairDataset, split: FoldSplit, name: str, out_dir: Path, arm: str, model_label: str,
             settings: UnitSettings, model_builder=build_model, extra_builder=None, fit_checks=None,
             log_every: int | None = 50) -> dict:
    """Tune the grid on ``split``'s inner lists, train the final 5 seeds, predict the test pairs
    (= gnn3.training.run_cross_validation_unit generalised, T-3; fit-level cache, T-4).

    Parameters
    ----------
    dataset, split : the data and the FoldSplit (train, test, inner_train, inner_val)
    name : unit name (files <out_dir>/<name>.json, .parquet, <name>__seed<j>.pt, <out_dir>/<name>/tune_<i>.json,
           final_<j>.json, final_<j>.npy)
    arm, model_label : the ``arm`` and ``model`` columns of the prediction parquet
    model_builder : as train_one_fit
    extra_builder : callable(pair_rows) -> (rows_a, rows_b, targets_kcal) or None   (AP: extra pairs of one fit)
    fit_checks : callable(fit, stage, seed) -> dict, optional   (EQ-1; a dict with ok False raises TrainingError after
                 the fit record was written with the failed check)

    A tuning fit that diverges (DivergenceError: non-finite loss / validation metric under the shared rules) is recorded
    as that cell's result with val = inf and diverged = true and takes no part in the choice (DEC-18); when every cell
    diverged, or a final fit diverges, a TrainingError stops the unit.

    Returns
    -------
    dict
        The unit record (also the json content): chosen cell / best epoch, tuning results, per-seed fits.
    """
    out_dir = Path(out_dir)
    unit_dir = out_dir / name
    unit_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = json.loads(json.dumps(settings.as_dict(dataset, split), default=_json_default))
    record_path = out_dir / f"{name}.json"
    if record_path.is_file():
        old = json.loads(record_path.read_text())
        if old.get("settings") != fingerprint:
            raise TrainingError(f"{record_path} was made with other settings / inputs (delete the unit files to retrain)")
        print(f"  {name}: cached", flush=True)
        return old
    unit_start = time.time()
    train, test, inner_train, inner_val = split.train, split.test, split.inner_train, split.inner_val
    tuning, cached_fits = [], 0
    for cell_index, cell in enumerate(settings.grid):
        fit_path = unit_dir / f"tune_{cell_index}.json"
        old = _cached_fit(fit_path, fingerprint, "tune", cell_index)
        if old is not None:
            if not old["result"].get("ok", True):
                raise TrainingError(f"{fit_path} records a failed check: {old['result'].get('fit_checks')}")
            tuning.append(old["result"])
            cached_fits += 1
            print(f"  {name} cell {cell}: cached fit", flush=True)
            continue
        extra = extra_builder(inner_train) if extra_builder is not None else None
        try:
            fit = train_one_fit(dataset, cell, inner_train, inner_val, seed=K.BASE_SEED, n_epochs=settings.n_epochs,
                                log_every=log_every, model_builder=model_builder, extra_pairs=extra)
        except DivergenceError as error:                                     # DEC-18: the cell is out, the unit goes on
            result = dict(cell=cell, grid_index=cell_index, best_epoch=None, val=float("inf"), val_per_target=None,
                          val_kcal_mae=None, epochs_run=int(error.epoch), seconds=None, seconds_per_epoch=None,
                          n_parameters=None, n_extra_pairs=0 if extra is None else int(len(extra[0])), extra_check=None,
                          gate_M1=None, sy=None, leak=None, diverged=True, error=str(error), ok=True,
                          history=[dict(epoch=h["epoch"], loss=h["loss"], val=h.get("val")) for h in error.history])
            print(f"  {name} cell {cell}: DIVERGED at epoch {error.epoch} ({error}); cell excluded", flush=True)
            write_json(fit_path, dict(settings=fingerprint, stage="tune", index=cell_index, result=result,
                                      environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
            tuning.append(result)
            continue
        leak = check_no_leak(fit, dataset, inner_train, (inner_val, test), test)
        extra_check = check_extra_pairs(dataset, extra, inner_train, test) if extra is not None else None
        antisymmetry = check_antisymmetry(fit, dataset, test, seed=K.BASE_SEED + cell_index)
        validation_kcal = np.abs(predictions_kcal(fit, dataset, inner_val) - dataset.targets_kcal[inner_val]).mean(0)
        result = dict(cell=cell, grid_index=cell_index, best_epoch=fit.best_epoch, val=fit.best_validation,
                      val_per_target=fit.best_validation_per_target,
                      val_kcal_mae=dict(zip(K.TARGETS, validation_kcal.tolist())), epochs_run=len(fit.history),
                      seconds=fit.seconds, seconds_per_epoch=fit.seconds_per_epoch, n_parameters=fit.n_parameters,
                      n_extra_pairs=fit.n_extra_pairs, extra_check=extra_check, gate_M1=antisymmetry,
                      sy=fit.target_scale.tolist(), leak=leak,
                      history=[dict(epoch=h["epoch"], loss=h["loss"], val=h.get("val")) for h in fit.history])
        if fit_checks is not None:
            result["fit_checks"] = fit_checks(fit, "tune", K.BASE_SEED)
        result["ok"] = bool(antisymmetry["ok"] and (fit_checks is None or result["fit_checks"].get("ok", False)))
        print(f"  {name} cell {cell}: val {fit.best_validation:.4f} at epoch {fit.best_epoch} ({fit.seconds:.0f} s) "
              f"gate {antisymmetry} params {fit.n_parameters}", flush=True)
        write_json(fit_path, dict(settings=fingerprint, stage="tune", index=cell_index, result=result,
                                  environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
        if not antisymmetry["ok"]:
            raise TrainingError(f"antisymmetry check failed ({name}, cell {cell}): {antisymmetry}")
        if not result["ok"]:
            raise TrainingError(f"fit check failed ({name}, cell {cell}): {result['fit_checks']}")
        tuning.append(result)
        del fit
    best = min(range(len(tuning)), key=lambda i: (tuning[i]["val"], i))        # ties: earlier grid cell
    if not np.isfinite(tuning[best]["val"]):
        raise TrainingError(f"{name}: every grid cell diverged ({[t.get('error') for t in tuning]})")
    cell, best_epoch = tuning[best]["cell"], tuning[best]["best_epoch"]
    chosen = dict(cell=cell, best_epoch=best_epoch)
    seed_predictions, finals = [], []
    for seed_index, seed in enumerate(settings.seeds):
        fit_path = unit_dir / f"final_{seed_index}.json"
        npy_path = unit_dir / f"final_{seed_index}.npy"
        pt_path = out_dir / f"{name}__seed{seed - K.BASE_SEED}.pt"
        old = _cached_fit(fit_path, fingerprint, "final", seed_index, chosen)
        if old is not None and npy_path.is_file() and pt_path.is_file():
            if not old["result"].get("ok", True):
                raise TrainingError(f"{fit_path} records a failed check: {old['result'].get('fit_checks')}")
            finals.append(old["result"])
            seed_predictions.append(np.load(npy_path))
            cached_fits += 1
            print(f"  {name} seed {seed}: cached fit", flush=True)
            continue
        extra = extra_builder(train) if extra_builder is not None else None
        fit = train_one_fit(dataset, cell, train, None, seed=seed, n_epochs=best_epoch, log_every=log_every,
                            model_builder=model_builder, extra_pairs=extra)
        leak = check_no_leak(fit, dataset, train, (test,), test)
        extra_check = check_extra_pairs(dataset, extra, train, test) if extra is not None else None
        antisymmetry = check_antisymmetry(fit, dataset, test, seed=seed)
        prediction = predictions_kcal(fit, dataset, test)
        result = dict(seed=seed, cell=cell, epochs=best_epoch, seconds=fit.seconds, seconds_per_epoch=fit.seconds_per_epoch,
                      n_parameters=fit.n_parameters, n_extra_pairs=fit.n_extra_pairs, extra_check=extra_check,
                      gate_M1=antisymmetry, sy=fit.target_scale.tolist(), leak=leak, std_sha256=fit.standardizer.sha256(),
                      finite=bool(np.isfinite(prediction).all()), history_tail=fit.history[-3:])
        if fit_checks is not None:
            result["fit_checks"] = fit_checks(fit, "final", seed)
        result["ok"] = bool(antisymmetry["ok"] and result["finite"]
                            and (fit_checks is None or result["fit_checks"].get("ok", False)))
        write_json(fit_path, dict(settings=fingerprint, stage="final", index=seed_index, result=result,
                                  environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
        if not antisymmetry["ok"]:
            raise TrainingError(f"antisymmetry check failed ({name}, seed {seed}): {antisymmetry}")
        if not result["finite"]:
            raise TrainingError(f"non-finite test prediction ({name}, seed {seed})")
        if not result["ok"]:
            raise TrainingError(f"fit check failed ({name}, seed {seed}): {result['fit_checks']}")
        save_model_file(pt_path, fit, cell, dataset, dict(fold=settings.fold, seed=seed, best_epoch=best_epoch,
                                                          arm=arm, unit=name), settings.model_kind)
        write_npy(npy_path, prediction)
        seed_predictions.append(prediction)
        finals.append(result)
        del fit
    stacked = np.stack(seed_predictions)                                   # [seeds, n_test, 4] kcal/mol
    pair_ids = dataset.pairs.index.to_numpy()[test].astype(str)
    frames = [pd.DataFrame(dict(pair_id=pair_ids, ref_kind=dataset.pairs.ref_kind.to_numpy()[test],
                                pos=dataset.pairs.pos.to_numpy()[test], fold=int(settings.fold), rung="lf3", arm=arm,
                                model=model_label, target=target, y=dataset.targets_kcal[test, j],
                                yhat=stacked[:, :, j].mean(0), base=0.0, beta=0.0, yhat_seed_sd=stacked[:, :, j].std(0)))
              for j, target in enumerate(K.TARGETS)]
    predictions = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]
    parquet_path = out_dir / f"{name}.parquet"
    temporary = parquet_path.with_name(f".{parquet_path.name}.{os.getpid()}.tmp")
    predictions.to_parquet(temporary, index=False)
    os.replace(temporary, parquet_path)
    all_fits = [f for f in tuning + finals if not f.get("diverged")]
    record = dict(name=name, arm=arm, model=model_label, settings=fingerprint, tune=tuning,
                  chosen=dict(cell=cell, best_epoch=best_epoch, index=best, grid_index=tuning[best]["grid_index"]),
                  final=finals, val_kcal_mae=tuning[best]["val_kcal_mae"], n_train=int(len(train)), n_test=int(len(test)),
                  n_inner_train=int(len(inner_train)), n_inner_val=int(len(inner_val)),
                  n_train_reactions=int(len(dataset.reactions_of(train))), dropped=split.dropped,
                  n_parameters={json.dumps(t["cell"], sort_keys=True): t["n_parameters"] for t in tuning},
                  seconds_per_epoch={json.dumps(t["cell"], sort_keys=True): t["seconds_per_epoch"] for t in tuning},
                  seconds_per_epoch_final=float(np.mean([f["seconds_per_epoch"] for f in finals])),
                  n_extra_pairs=dict(tune=int(tuning[best]["n_extra_pairs"]), final=int(finals[0]["n_extra_pairs"])),
                  diverged_cells=[dict(cell=t["cell"], epoch=t["epochs_run"], error=t["error"]) for t in tuning if t.get("diverged")],
                  fit_seconds=float(sum(f["seconds"] for f in all_fits)), cached_fits=cached_fits,
                  parquet_sha256=file_sha256(parquet_path), environment=environment(),
                  wall_seconds=time.time() - unit_start, host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"))
    write_json(record_path, record)
    return record
