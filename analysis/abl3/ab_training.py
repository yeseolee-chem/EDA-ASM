"""Training for ABL3: one fit with early stopping and the per-unit tune / final procedure.

Copy of analysis/imp3/im_training.py (docs/specs/ABL3.md 3-3). Changed against it, nothing else:
    U-1  train_one_fit(..., loss_fn=identity_penalty_loss)
    U-2  train_one_fit(..., swap=True): False keeps the rng calls (permutation, random) and ignores the draws
    U-3  run_unit(..., require_antisymmetry=True): False records the M-1 values without failing (PLAIN, PLAINFLIP)
    U-4  after the model is built: model.set_target_scale(target_scale) when the model has that method (SumBarrier)
    U-5  train_one_fit(..., pair_pool=None) and run_unit(..., pool_builder=None): the epoch rule of spec 5-3 on the pool;
         the target scale becomes the pool's column std (ddof 0)
    U-6  train_one_fit(..., validation_pool=None) and run_unit(..., validation_pool=None, test_pool=None): validation
         metric and final test predictions on pool pairs
    U-7  predict_pairs_fast: reaction vectors once per reaction (256 reactions per batch), the head per pair
    U-8  check_no_leak_pool: feature statistics and target scale recomputed from the fit's training reactions / pool;
         validation and test reactions outside the training reactions; pool reactions inside them
    U-9  CODE_VERSION "abl3-2"; UnitSettings adds swap, head, outputs, loss, pairs, pool_sha256 and the seeds;
         CODE_FILES = ab_training.py + ab_models.py for every arm
With every new argument at its default the operations and random-number calls are exactly im_training.py's (R0 checks).
The unit parquet of a pool arm is long: a_rxn, b_rxn, fold, arm, model, target, y, yhat, yhat_seed_sd (+ yhat_rev, the
ensemble prediction of (b, a), and the pool attributes core, ref_pair_id, ref_sign, in_P_main, for Phase X / C).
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
import ab_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import constants as K  # noqa: E402
from gnn3.data import FoldSplit, PairDataset, Standardizer, default_device, file_sha256, list_sha256  # noqa: E402
from gnn3.model import GNNPairModel, build_model, make_reaction_batch, predict_standardized  # noqa: E402
from gnn3.training import (check_antisymmetry, check_no_leak, identity_penalty_loss,  # noqa: E402
                           iterate_training_batches, predictions_kcal, seed_everything, swap_pair_order)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = default_device()
CODE_VERSION = "abl3-2"                                  # U-9
PREDICTION_COLUMNS = ["pair_id", "ref_kind", "pos", "fold", "rung", "arm", "model", "target", "y", "yhat", "base", "beta",
                      "yhat_seed_sd"]                  # the CTRL (R0) parquet = the GNN3R2 layout
POOL_COLUMNS = ["a_rxn", "b_rxn", "fold", "arm", "model", "target", "y", "yhat", "yhat_seed_sd", "yhat_rev", "core",
                "ref_pair_id", "ref_sign", "in_P_main"]
CODE_FILES = ("ab_training.py", "ab_models.py")       # U-9: the same code identity for every arm
ENCODE_BATCH_REACTIONS, PAIR_BATCH = 256, 8192


class TrainingError(RuntimeError):
    """A fit produced non-finite numbers, a check failed, or a cached result does not match the current settings."""


class DivergenceError(TrainingError):
    """The training loss or the validation metric became non-finite (IMP3 DEC-18): the fit diverged under the shared rules."""

    def __init__(self, message: str, epoch: int, history: list):
        super().__init__(message)
        self.epoch, self.history = epoch, history


def code_sha256() -> dict:
    return {name: C.sha256(C.HERE / name) for name in CODE_FILES}


# =========================================================================== losses (4-3)
def l1_channels_loss(prediction_std: torch.Tensor, target_std: torch.Tensor, target_scale: torch.Tensor):
    """Y3: mean |f[:, :3] - y[:, :3]| (the three channels only); returns (loss, l1, penalty = 0)."""
    l1 = (prediction_std[:, :3] - target_std[:, :3]).abs().mean()
    return l1, l1, torch.zeros((), dtype=l1.dtype, device=l1.device)


LOSSES = {"id4": identity_penalty_loss, "l1_4": identity_penalty_loss, "l1_3": l1_channels_loss}


# =========================================================================== batches
def iterate_training_batches_noswap(rng: np.random.Generator, rows_a_all: np.ndarray, rows_b_all: np.ndarray,
                                    targets_std: torch.Tensor, batch_size: int):
    """U-2: the original epoch (same rng calls: one permutation, one uniform draw per pair) without applying the swap."""
    n_pairs = len(rows_a_all)
    order, _swap = rng.permutation(n_pairs), rng.random(n_pairs) < 0.5
    for start in range(0, n_pairs, batch_size):
        chosen = order[start:start + batch_size]
        yield rows_a_all[chosen], rows_b_all[chosen], targets_std[torch.as_tensor(chosen, device=targets_std.device)]


def iterate_pool_batches(rng: np.random.Generator, pool_rows_a: np.ndarray, pool_rows_b: np.ndarray,
                         pool_targets_std: torch.Tensor, n_pick: int, batch_size: int, swap: bool):
    """One epoch on the pool (spec 5-3, U-5): pick = rng.choice(m, size=min(n_pick, m), replace=False); order =
    rng.permutation(len(pick)); swap = rng.random(len(pick)) < 0.5 (used or discarded, U-2); batches of batch_size."""
    n_pool = len(pool_rows_a)
    pick = rng.choice(n_pool, size=min(n_pick, n_pool), replace=False)
    order, swap_mask = rng.permutation(len(pick)), rng.random(len(pick)) < 0.5
    for start in range(0, len(pick), batch_size):
        position = order[start:start + batch_size]
        chosen = pick[position]
        rows_a, rows_b = pool_rows_a[chosen], pool_rows_b[chosen]
        targets = pool_targets_std[torch.as_tensor(chosen, device=pool_targets_std.device)]
        if swap:
            rows_a, rows_b, sign = swap_pair_order(rows_a, rows_b, swap_mask[position])
            targets = targets * torch.as_tensor(sign[:, None], dtype=targets.dtype, device=targets.device)
        yield rows_a, rows_b, targets


def iterate_training_batches_extra(rng, rows_a_all, rows_b_all, targets_std, extra_rows_a, extra_rows_b,
                                   extra_targets_std, batch_size):
    """IMP3 AP epoch rule (kept from im_training.py; not used by any ABL3 arm)."""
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


# =========================================================================== fast pair prediction (U-7)
@torch.no_grad()
def encode_reactions(model, tensors: dict, rows: np.ndarray, batch_size: int = ENCODE_BATCH_REACTIONS) -> torch.Tensor:
    """Reaction vectors of the sorted unique ``rows`` (model.encode_reactions, eval mode, batches of 256 reactions)."""
    model.eval()
    parts = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        batch, _, _ = make_reaction_batch(tensors, chunk, chunk)      # unique sorted rows = chunk (already sorted, unique)
        parts.append(model.encode_reactions(batch))
    return torch.cat(parts) if parts else torch.zeros(0)


@torch.no_grad()
def predict_pairs_fast(model, tensors: dict, rows_a, rows_b, pair_batch: int = PAIR_BATCH) -> np.ndarray:
    """Standardised pair outputs [n_pairs, n_out] (float64): every reaction encoded once, then ``model.pair_output`` on the
    pairs in batches (U-7). ``model`` must provide encode_reactions and pair_output (ab_models)."""
    rows_a, rows_b = np.asarray(rows_a, dtype=int), np.asarray(rows_b, dtype=int)
    if len(rows_a) == 0:
        return np.zeros((0, 4))
    unique = np.unique(np.concatenate([rows_a, rows_b]))
    vectors = encode_reactions(model, tensors, unique)
    device = vectors.device
    index_a = torch.as_tensor(np.searchsorted(unique, rows_a), device=device)
    index_b = torch.as_tensor(np.searchsorted(unique, rows_b), device=device)
    model.eval()
    chunks = []
    for start in range(0, len(rows_a), pair_batch):
        chunks.append(model.pair_output(vectors[index_a[start:start + pair_batch]],
                                        vectors[index_b[start:start + pair_batch]]).double().cpu().numpy())
    return np.concatenate(chunks)


# =========================================================================== one fit (U-1 .. U-6)
@dataclass
class FitResult:
    """Outcome of ``train_one_fit`` (= im_training.FitResult + n_pool, n_validation_pool)."""

    model: torch.nn.Module
    standardizer: Standardizer
    tensors: dict
    history: list
    best_epoch: int
    best_validation: float
    best_validation_per_target: list | None
    seconds: float
    n_parameters: int = 0
    n_extra_pairs: int = 0
    n_pool: int = 0
    n_validation_pool: int = 0

    @property
    def target_scale(self) -> np.ndarray:
        return self.standardizer.target_scale

    @property
    def seconds_per_epoch(self) -> float:
        return self.seconds / max(1, len(self.history))


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def pool_target_scale(targets_kcal) -> np.ndarray:
    """U-5: column std over the pool (ddof 0; the mean is not subtracted from the targets themselves)."""
    return np.asarray(targets_kcal, dtype=float).std(0)


def train_one_fit(dataset: PairDataset, cell: dict, train_pairs, validation_pairs=None, seed: int = K.BASE_SEED,
                  n_epochs: int = K.MAX_EPOCHS, patience: int = K.PATIENCE_EPOCHS, dropout: float = K.DROPOUT,
                  batch_size: int = K.BATCH_SIZE_PAIRS, log_every: int | None = None, model_builder=build_model,
                  extra_pairs=None, loss_fn=identity_penalty_loss, swap: bool = True, pair_pool=None,
                  validation_pool=None, n_pick: int | None = None) -> FitResult:
    """Train one network (= im_training.train_one_fit with U-1 .. U-6).

    Parameters (new against im_training)
    ----------
    loss_fn : callable(prediction_std, target_std, target_scale) -> (loss, l1, penalty)      (U-1)
    swap : bool   order augmentation; False keeps the rng calls and ignores the draws          (U-2)
    pair_pool : (rows_a, rows_b, targets_kcal), optional                                       (U-5)
        Training pairs come from this pool with the epoch rule of spec 5-3 (``n_pick`` = number of training reactions,
        default len(reactions_of(train_pairs))); the target scale is the pool's column std. ``train_pairs`` still gives
        the training reactions for the feature statistics (their reactions = the fit's training reactions).
    validation_pool : (rows_a, rows_b, targets_kcal), optional                                 (U-6)
        Early stopping on these pairs (predict_pairs_fast) instead of ``validation_pairs``.
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    standardizer = Standardizer.from_training_pairs(dataset, train_pairs)
    if pair_pool is not None:                                                    # U-5: the pool sets the target scale
        pool_rows_a, pool_rows_b, pool_targets_kcal = pair_pool
        pool_rows_a, pool_rows_b = np.asarray(pool_rows_a, dtype=int), np.asarray(pool_rows_b, dtype=int)
        if len(pool_rows_a) == 0:
            raise TrainingError("pair_pool given but empty")
        standardizer.target_scale = pool_target_scale(pool_targets_kcal)
        if n_pick is None:
            n_pick = int(len(dataset.reactions_of(train_pairs)))
    tensors = standardizer.tensors(dataset.reactions)
    target_scale = torch.tensor(standardizer.target_scale, dtype=torch.float32, device=DEVICE)
    train_targets = torch.tensor(dataset.targets_kcal[train_pairs] / standardizer.target_scale, dtype=torch.float32,
                                 device=DEVICE)
    model = model_builder(cell, dataset.reactions.token_width, dataset.reactions.n_global, len(K.TARGETS),
                          dropout).to(DEVICE)
    if hasattr(model, "set_target_scale"):                                       # U-4
        model.set_target_scale(standardizer.target_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=K.LEARNING_RATE, weight_decay=K.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=K.MAX_EPOCHS)
    rows_a_all, rows_b_all = dataset.rows_a[train_pairs], dataset.rows_b[train_pairs]
    if extra_pairs is not None:                                                  # IMP3 AP (unused here)
        extra_rows_a, extra_rows_b, extra_targets_kcal = extra_pairs
        extra_rows_a, extra_rows_b = np.asarray(extra_rows_a, dtype=int), np.asarray(extra_rows_b, dtype=int)
        if len(extra_rows_a) == 0:
            raise TrainingError("extra_pairs given but empty")
        extra_targets = torch.tensor(np.asarray(extra_targets_kcal, dtype=float) / standardizer.target_scale,
                                     dtype=torch.float32, device=DEVICE)
    if pair_pool is not None:
        pool_targets = torch.tensor(np.asarray(pool_targets_kcal, dtype=float) / standardizer.target_scale,
                                    dtype=torch.float32, device=DEVICE)
    if validation_pool is not None:                                              # U-6
        val_rows_a, val_rows_b, val_targets_kcal = validation_pool
        val_rows_a, val_rows_b = np.asarray(val_rows_a, dtype=int), np.asarray(val_rows_b, dtype=int)
        val_targets_std = np.asarray(val_targets_kcal, dtype=float) / standardizer.target_scale
    validating = validation_pairs is not None or validation_pool is not None
    history, best = [], dict(value=np.inf, epoch=0, state=None, per_target=None)
    start = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses = []
        if pair_pool is not None:
            batches = iterate_pool_batches(rng, pool_rows_a, pool_rows_b, pool_targets, n_pick, batch_size, swap)
        elif extra_pairs is not None:
            batches = iterate_training_batches_extra(rng, rows_a_all, rows_b_all, train_targets, extra_rows_a,
                                                     extra_rows_b, extra_targets, batch_size)
        elif swap:
            batches = iterate_training_batches(rng, rows_a_all, rows_b_all, train_targets, batch_size)
        else:
            batches = iterate_training_batches_noswap(rng, rows_a_all, rows_b_all, train_targets, batch_size)
        for rows_a, rows_b, targets in batches:
            batch, index_a, index_b = make_reaction_batch(tensors, rows_a, rows_b)
            loss, l1, penalty = loss_fn(model(batch, index_a, index_b), targets, target_scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append((float(loss), float(l1), float(penalty)))
        schedule.step()
        record = dict(epoch=epoch, loss=float(np.mean([x[0] for x in losses])), l1=float(np.mean([x[1] for x in losses])),
                      pen=float(np.mean([x[2] for x in losses])), t=time.time() - start)
        if not all(np.isfinite([value for triple in losses for value in triple])):
            raise DivergenceError(f"training loss not finite at epoch {epoch} (cell {cell})", epoch, history)
        if validating:
            if validation_pool is not None:
                prediction = predict_pairs_fast(model, tensors, val_rows_a, val_rows_b)
                mae_per_target = np.abs(prediction - val_targets_std).mean(0)
            else:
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
        if validating and epoch - best["epoch"] >= patience:
            break
    if validating:
        if best["state"] is None or best["epoch"] < 1:
            raise TrainingError(f"no finite best epoch (cell {cell})")
        model.load_state_dict(best["state"])
    return FitResult(model, standardizer, tensors, history, best["epoch"] if validating else n_epochs,
                     best["value"], best["per_target"], time.time() - start, count_parameters(model),
                     0 if extra_pairs is None else int(len(extra_rows_a)), 0 if pair_pool is None else int(len(pool_rows_a)),
                     0 if validation_pool is None else int(len(val_rows_a)))


def pool_predictions_kcal(fit: FitResult, rows_a, rows_b) -> np.ndarray:
    """ΔΔ predictions in kcal/mol on pool pairs (predict_pairs_fast x target scale). [n_pairs, 4]"""
    return predict_pairs_fast(fit.model, fit.tensors, rows_a, rows_b) * fit.target_scale


# =========================================================================== checks
def check_antisymmetry_rows(fit: FitResult, dataset: PairDataset, rows_a, rows_b, seed: int,
                            n_pairs: int = K.ANTISYMMETRY_CHECK_PAIRS) -> dict:
    """M-1 on pool pairs (A-2): f(a,b) + f(b,a) and f(a,a) in float64 on ``n_pairs`` random pairs of (rows_a, rows_b)."""
    rng = np.random.default_rng(seed)
    rows_a, rows_b = np.asarray(rows_a, dtype=int), np.asarray(rows_b, dtype=int)
    chosen = rng.choice(len(rows_a), size=min(n_pairs, len(rows_a)), replace=False)
    model64 = copy.deepcopy(fit.model).double().eval()
    tensors64 = fit.standardizer.tensors(dataset.reactions, dtype=torch.float64, device=DEVICE)
    a, b = rows_a[chosen], rows_b[chosen]
    f_ab, f_ba, f_aa = (predict_pairs_fast(model64, tensors64, x, y) * fit.target_scale for x, y in ((a, b), (b, a), (a, a)))
    anti, self_value = float(np.abs(f_ab + f_ba).max()), float(np.abs(f_aa).max())
    return dict(n=int(len(chosen)), anti_max=anti, self_max=self_value,
                ok=bool(anti <= K.ANTISYMMETRY_TOLERANCE_KCAL and self_value <= K.ANTISYMMETRY_TOLERANCE_KCAL))


def check_no_leak_pool(fit: FitResult, dataset: PairDataset, train_pairs, pair_pool, other_row_sets, test_rows) -> dict:
    """U-8: the feature statistics equal those recomputed from the fit's training reactions, the target scale equals
    the pool's std (or the training pairs' std without a pool), no validation / test reaction is a training reaction,
    the pool's reactions are training reactions.

    Raises
    ------
    TrainingError
        On any violation.
    """
    reference = Standardizer.from_training_pairs(dataset, train_pairs)
    mine = fit.standardizer
    for name in ("numeric_mean", "numeric_std", "global_mean", "global_std"):
        if not np.array_equal(getattr(mine, name), getattr(reference, name)):
            raise TrainingError(f"leak check: {name} differs from the training-reaction statistics")
    expected_scale = pool_target_scale(pair_pool[2]) if pair_pool is not None else reference.target_scale
    if not np.array_equal(mine.target_scale, expected_scale):
        raise TrainingError("leak check: target scale differs from the pool / training-pair std")
    train_reactions = set(dataset.reactions_of(train_pairs).tolist())
    if set(np.asarray(mine.reaction_rows).tolist()) != train_reactions:
        raise TrainingError("leak check: scaling reactions differ from the training reactions")
    for other in other_row_sets:
        if set(np.asarray(other, dtype=int).tolist()) & train_reactions:
            raise TrainingError("leak check: a validation reaction is a training reaction")
    if set(np.asarray(test_rows, dtype=int).tolist()) & train_reactions:
        raise TrainingError("leak check: a test reaction is a training reaction")
    if pair_pool is not None:
        pool_reactions = set(np.asarray(pair_pool[0], dtype=int).tolist()) | set(np.asarray(pair_pool[1], dtype=int).tolist())
        if not pool_reactions <= train_reactions:
            raise TrainingError("leak check: a pool reaction is not a training reaction")
    return dict(n_train_rxns=len(train_reactions), n_pool=0 if pair_pool is None else int(len(pair_pool[0])),
                n_test_rxns=int(len(np.unique(np.asarray(test_rows, dtype=int)))), ok=True)


# =========================================================================== saving
def save_model_file(path: Path, fit: FitResult, cell: dict, dataset: PairDataset, extra: dict, model_kind: str = "GNN") -> None:
    """Write one trained network atomically with everything needed to use it later (= im_training.save_model_file)."""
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
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", numpy=np.__version__,
                pandas=pd.__version__, deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
                deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


# =========================================================================== splits
def split_from_record(dataset: PairDataset, record: dict, name: str = "split") -> FoldSplit:
    """A FoldSplit from any record with the lists train / test / inner_train / inner_val of pair ids (= PairDataset.fold_split)."""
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


# =========================================================================== one unit
@dataclass
class UnitSettings:
    """Everything that determines a unit's result (stored with it; a mismatch refuses the cache)."""

    fold: int
    arm: str = "CTRL"
    name: str = ""
    model_kind: str = "GNN"
    swap: bool = True                                    # U-9
    head: str = "antisym"                                # antisym | plain | diff
    outputs: int = 4                                     # 4 = GNN3R2 layout, 3 = SumBarrier
    loss: str = "id4"                                    # id4 | l1_4 | l1_3
    pairs: str = "ref"                                   # ref | pool
    pool_sha256: dict | None = None                      # sha256 of the fold's fam_train / fam_test tables
    tune_seed: int = K.BASE_SEED
    grid: list = field(default_factory=lambda: list(K.GRID))
    seeds: list = field(default_factory=lambda: list(K.FINAL_SEEDS))
    n_epochs: int = K.MAX_EPOCHS

    def as_dict(self, dataset: PairDataset, split) -> dict:
        return dict(code=CODE_VERSION, code_sha256=code_sha256(), arm=self.arm, name=self.name, model=self.model_kind,
                    fold=self.fold, swap=self.swap, head=self.head, outputs=self.outputs, loss=self.loss, pairs=self.pairs,
                    pool_sha256=self.pool_sha256, tune_seed=self.tune_seed, grid=self.grid, seeds=self.seeds,
                    n_epochs=self.n_epochs, split_pairs_sha256=split.pairs_sha256, inputs_sha256=dataset.sha256,
                    rules=dict(lam=K.IDENTITY_PENALTY_WEIGHT, lr=K.LEARNING_RATE, wd=K.WEIGHT_DECAY, dropout=K.DROPOUT,
                               batch=K.BATCH_SIZE_PAIRS, max_epochs=K.MAX_EPOCHS, patience=K.PATIENCE_EPOCHS))


def _cached_fit(path: Path, fingerprint: dict, stage: str, index: int, chosen: dict | None = None):
    if not path.is_file():
        return None
    old = json.loads(path.read_text())
    if old.get("settings") != fingerprint or old.get("stage") != stage or old.get("index") != index:
        raise TrainingError(f"{path} was made with other settings / inputs (--replace-stale moves it aside)")
    if chosen is not None and (old["result"].get("cell") != chosen["cell"] or old["result"].get("epochs") != chosen["best_epoch"]):
        raise TrainingError(f"{path} was trained with another cell / epoch count than the one now chosen")
    return old


def _leak(fit, dataset, train_pairs, pool, pooled, other_pair_sets, test_pairs, other_row_sets, test_rows):
    """A-1: U-8 for a pool fit; the original check_no_leak otherwise (CTRL, REF), plus the reaction-level part of U-8
    (validation / test reactions outside the training reactions) when the fit predicts pool pairs (REF)."""
    if pool is not None:
        return check_no_leak_pool(fit, dataset, train_pairs, pool, other_row_sets, test_rows)
    leak = check_no_leak(fit, dataset, train_pairs, other_pair_sets, test_pairs)
    if pooled:
        leak["rows"] = check_no_leak_pool(fit, dataset, train_pairs, None, other_row_sets, test_rows)
    return leak


def _antisymmetry(fit, dataset, split, test_pool, seed):
    if test_pool is not None:
        return check_antisymmetry_rows(fit, dataset, test_pool["rows_a"], test_pool["rows_b"], seed=seed)
    return check_antisymmetry(fit, dataset, split.test, seed=seed)


def run_unit(dataset: PairDataset, split: FoldSplit, name: str, out_dir: Path, arm: str, model_label: str,
             settings: UnitSettings, model_builder=build_model, extra_builder=None, fit_checks=None,
             log_every: int | None = 50, require_antisymmetry: bool = True, loss_fn=identity_penalty_loss,
             swap: bool = True, pool_builder=None, validation_pool=None, test_pool=None) -> dict:
    """Tune the grid on the inner split, train the final 5 seeds, predict the test pairs (= im_training.run_unit + U-3 .. U-6).

    Parameters (new against im_training)
    ----------
    require_antisymmetry : False records M-1 without failing (U-3)
    loss_fn, swap : passed to train_one_fit (U-1, U-2)
    pool_builder : callable(stage) -> (rows_a, rows_b, targets_kcal) for stage "tune" (inner training reactions) and
                   "final" (all training reactions), or None (reference pairs, U-5)
    validation_pool : (rows_a, rows_b, targets_kcal) of V_fam for the tuning fits (U-6)
    test_pool : dict(rows_a, rows_b, targets, a_rxn, b_rxn, core, ref_pair_id, ref_sign, in_P_main) for the final test
                predictions; None = the GNN3R2 layout on split.test (CTRL)
    """
    out_dir = Path(out_dir)
    unit_dir = out_dir / name
    unit_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = json.loads(json.dumps(settings.as_dict(dataset, split), default=_json_default))
    record_path = out_dir / f"{name}.json"
    if record_path.is_file():
        old = json.loads(record_path.read_text())
        if old.get("settings") != fingerprint:
            raise TrainingError(f"{record_path} was made with other settings / inputs (--replace-stale moves it aside)")
        print(f"  {name}: cached", flush=True)
        return old
    unit_start = time.time()
    train, test, inner_train, inner_val = split.train, split.test, split.inner_train, split.inner_val
    test_rows = np.unique(np.r_[test_pool["rows_a"], test_pool["rows_b"]]) if test_pool is not None else dataset.reactions_of(test)
    val_rows = np.unique(np.r_[validation_pool[0], validation_pool[1]]) if validation_pool is not None else dataset.reactions_of(inner_val)
    pooled = pool_builder is not None or validation_pool is not None or test_pool is not None
    tuning, cached_fits = [], 0
    for cell_index, cell in enumerate(settings.grid):
        fit_path = unit_dir / f"tune_{cell_index}.json"
        old = _cached_fit(fit_path, fingerprint, "tune", cell_index)
        if old is not None:
            if not old["result"].get("ok", True):
                raise TrainingError(f"{fit_path} records a failed check: {old['result']}")
            tuning.append(old["result"])
            cached_fits += 1
            print(f"  {name} cell {cell}: cached fit", flush=True)
            continue
        extra = extra_builder(inner_train) if extra_builder is not None else None
        pool = pool_builder("tune") if pool_builder is not None else None
        try:
            fit = train_one_fit(dataset, cell, inner_train, None if validation_pool is not None else inner_val,
                                seed=settings.tune_seed, n_epochs=settings.n_epochs, log_every=log_every,
                                model_builder=model_builder, extra_pairs=extra, loss_fn=loss_fn, swap=swap, pair_pool=pool,
                                validation_pool=validation_pool)
        except DivergenceError as error:
            result = dict(cell=cell, grid_index=cell_index, best_epoch=None, val=float("inf"), val_per_target=None,
                          val_kcal_mae=None, epochs_run=int(error.epoch), seconds=None, seconds_per_epoch=None,
                          n_parameters=None, n_extra_pairs=0, n_pool=0 if pool is None else int(len(pool[0])), extra_check=None,
                          gate_M1=None, sy=None, leak=None, diverged=True, error=str(error), ok=True,
                          history=[dict(epoch=h["epoch"], loss=h["loss"], val=h.get("val")) for h in error.history])
            print(f"  {name} cell {cell}: DIVERGED at epoch {error.epoch} ({error}); cell excluded", flush=True)
            write_json(fit_path, dict(settings=fingerprint, stage="tune", index=cell_index, result=result,
                                      environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
            tuning.append(result)
            continue
        leak = _leak(fit, dataset, inner_train, pool, pooled, (inner_val, test), test, (val_rows,), test_rows)
        antisymmetry = _antisymmetry(fit, dataset, split, test_pool, settings.tune_seed + cell_index)
        if validation_pool is not None:
            validation_kcal = np.abs(pool_predictions_kcal(fit, validation_pool[0], validation_pool[1])
                                     - np.asarray(validation_pool[2], dtype=float)).mean(0)
        else:
            validation_kcal = np.abs(predictions_kcal(fit, dataset, inner_val) - dataset.targets_kcal[inner_val]).mean(0)
        result = dict(cell=cell, grid_index=cell_index, best_epoch=fit.best_epoch, val=fit.best_validation,
                      val_per_target=fit.best_validation_per_target,
                      val_kcal_mae=dict(zip(C.CHANNELS, validation_kcal.tolist())), epochs_run=len(fit.history),
                      seconds=fit.seconds, seconds_per_epoch=fit.seconds_per_epoch, n_parameters=fit.n_parameters,
                      n_extra_pairs=fit.n_extra_pairs, n_pool=fit.n_pool, n_validation_pool=fit.n_validation_pool,
                      extra_check=None, gate_M1=antisymmetry, sy=fit.target_scale.tolist(), leak=leak,
                      history=[dict(epoch=h["epoch"], loss=h["loss"], val=h.get("val")) for h in fit.history])
        if fit_checks is not None:
            result["fit_checks"] = fit_checks(fit, "tune", settings.tune_seed)
        result["ok"] = bool((antisymmetry["ok"] or not require_antisymmetry)
                            and (fit_checks is None or result["fit_checks"].get("ok", False)))
        print(f"  {name} cell {cell}: val {fit.best_validation:.4f} at epoch {fit.best_epoch} ({fit.seconds:.0f} s) "
              f"gate {antisymmetry} params {fit.n_parameters}", flush=True)
        write_json(fit_path, dict(settings=fingerprint, stage="tune", index=cell_index, result=result,
                                  environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
        if require_antisymmetry and not antisymmetry["ok"]:
            raise TrainingError(f"antisymmetry check failed ({name}, cell {cell}): {antisymmetry}")
        if not result["ok"]:
            raise TrainingError(f"fit check failed ({name}, cell {cell}): {result.get('fit_checks')}")
        tuning.append(result)
        del fit
    best = min(range(len(tuning)), key=lambda i: (tuning[i]["val"], i))
    if not np.isfinite(tuning[best]["val"]):
        raise TrainingError(f"{name}: every grid cell diverged ({[t.get('error') for t in tuning]})")
    cell, best_epoch = tuning[best]["cell"], tuning[best]["best_epoch"]
    chosen = dict(cell=cell, best_epoch=best_epoch)
    seed_predictions, seed_reverse, seed_self, finals = [], [], [], []
    for seed_index, seed in enumerate(settings.seeds):
        fit_path = unit_dir / f"final_{seed_index}.json"
        npy_path = unit_dir / f"final_{seed_index}.npy"
        rev_path, self_path = unit_dir / f"final_{seed_index}_rev.npy", unit_dir / f"final_{seed_index}_self.npy"
        pt_path = out_dir / f"{name}__seed{seed_index}.pt"
        old = _cached_fit(fit_path, fingerprint, "final", seed_index, chosen)
        have = npy_path.is_file() and pt_path.is_file() and (test_pool is None or (rev_path.is_file() and self_path.is_file()))
        if old is not None and have:
            if not old["result"].get("ok", True):
                raise TrainingError(f"{fit_path} records a failed check: {old['result']}")
            finals.append(old["result"])
            seed_predictions.append(np.load(npy_path))
            if test_pool is not None:
                seed_reverse.append(np.load(rev_path))
                seed_self.append(np.load(self_path))
            cached_fits += 1
            print(f"  {name} seed {seed}: cached fit", flush=True)
            continue
        extra = extra_builder(train) if extra_builder is not None else None
        pool = pool_builder("final") if pool_builder is not None else None
        fit = train_one_fit(dataset, cell, train, None, seed=seed, n_epochs=best_epoch, log_every=log_every,
                            model_builder=model_builder, extra_pairs=extra, loss_fn=loss_fn, swap=swap, pair_pool=pool)
        leak = _leak(fit, dataset, train, pool, pooled, (test,), test, (), test_rows)
        antisymmetry = _antisymmetry(fit, dataset, split, test_pool, seed)
        if test_pool is not None:
            prediction = pool_predictions_kcal(fit, test_pool["rows_a"], test_pool["rows_b"])
            reverse = pool_predictions_kcal(fit, test_pool["rows_b"], test_pool["rows_a"])
            self_prediction = pool_predictions_kcal(fit, test_rows, test_rows)
        else:
            prediction = predictions_kcal(fit, dataset, test)
            reverse = self_prediction = None
        finite = bool(np.isfinite(prediction).all() and (reverse is None or np.isfinite(reverse).all()))
        result = dict(seed=seed, cell=cell, epochs=best_epoch, seconds=fit.seconds, seconds_per_epoch=fit.seconds_per_epoch,
                      n_parameters=fit.n_parameters, n_extra_pairs=fit.n_extra_pairs, n_pool=fit.n_pool, extra_check=None,
                      gate_M1=antisymmetry, sy=fit.target_scale.tolist(), leak=leak, std_sha256=fit.standardizer.sha256(),
                      finite=finite, history_tail=fit.history[-3:])
        if fit_checks is not None:
            result["fit_checks"] = fit_checks(fit, "final", seed)
        result["ok"] = bool((antisymmetry["ok"] or not require_antisymmetry) and finite
                            and (fit_checks is None or result["fit_checks"].get("ok", False)))
        write_json(fit_path, dict(settings=fingerprint, stage="final", index=seed_index, result=result,
                                  environment=environment(), written=time.strftime("%Y-%m-%d %H:%M:%S")))
        if require_antisymmetry and not antisymmetry["ok"]:
            raise TrainingError(f"antisymmetry check failed ({name}, seed {seed}): {antisymmetry}")
        if not finite:
            raise TrainingError(f"non-finite test prediction ({name}, seed {seed})")
        if not result["ok"]:
            raise TrainingError(f"fit check failed ({name}, seed {seed}): {result.get('fit_checks')}")
        save_model_file(pt_path, fit, cell, dataset, dict(fold=settings.fold, seed=seed, best_epoch=best_epoch, arm=arm,
                                                          unit=name, outputs=settings.outputs, head=settings.head),
                        settings.model_kind)
        write_npy(npy_path, prediction)
        if test_pool is not None:
            write_npy(rev_path, reverse)
            write_npy(self_path, self_prediction)
            seed_reverse.append(reverse)
            seed_self.append(self_prediction)
        seed_predictions.append(prediction)
        finals.append(result)
        del fit
    stacked = np.stack(seed_predictions)                                   # [seeds, n_test, 4] kcal/mol
    if test_pool is None:
        pair_ids = dataset.pairs.index.to_numpy()[test].astype(str)
        frames = [pd.DataFrame(dict(pair_id=pair_ids, ref_kind=dataset.pairs.ref_kind.to_numpy()[test],
                                    pos=dataset.pairs.pos.to_numpy()[test], fold=int(settings.fold), rung="lf3", arm=arm,
                                    model=model_label, target=target, y=dataset.targets_kcal[test, j],
                                    yhat=stacked[:, :, j].mean(0), base=0.0, beta=0.0, yhat_seed_sd=stacked[:, :, j].std(0)))
                  for j, target in enumerate(K.TARGETS)]
        predictions = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]
    else:
        reverse_mean = np.stack(seed_reverse).mean(0)
        frames = [pd.DataFrame(dict(a_rxn=test_pool["a_rxn"], b_rxn=test_pool["b_rxn"], fold=int(settings.fold), arm=arm,
                                    model=model_label, target=target, y=test_pool["targets"][:, j], yhat=stacked[:, :, j].mean(0),
                                    yhat_seed_sd=stacked[:, :, j].std(0), yhat_rev=reverse_mean[:, j], core=test_pool["core"],
                                    ref_pair_id=test_pool["ref_pair_id"], ref_sign=test_pool["ref_sign"],
                                    in_P_main=test_pool["in_P_main"]))
                  for j, target in enumerate(C.CHANNELS)]
        predictions = pd.concat(frames, ignore_index=True)[POOL_COLUMNS]
        write_npy(unit_dir / "self_mean.npy", np.stack(seed_self).mean(0))
        write_json(unit_dir / "self_rows.json", dict(reaction_rows=test_rows.tolist(),
                                                     rxn_id=dataset.reactions.reaction_ids[test_rows].tolist()))
    parquet_path = out_dir / f"{name}.parquet"
    temporary = parquet_path.with_name(f".{parquet_path.name}.{os.getpid()}.tmp")
    predictions.to_parquet(temporary, index=False)
    os.replace(temporary, parquet_path)
    all_fits = [f for f in tuning + finals if not f.get("diverged")]
    record = dict(name=name, arm=arm, model=model_label, settings=fingerprint, tune=tuning,
                  chosen=dict(cell=cell, best_epoch=best_epoch, index=best, grid_index=tuning[best]["grid_index"]),
                  final=finals, val_kcal_mae=tuning[best]["val_kcal_mae"], n_train=int(len(train)), n_test=int(len(test)),
                  n_inner_train=int(len(inner_train)), n_inner_val=int(len(inner_val)),
                  n_train_reactions=int(len(dataset.reactions_of(train))), n_test_reactions=int(len(test_rows)),
                  n_test_pool=0 if test_pool is None else int(len(test_pool["rows_a"])),
                  n_pool=dict(tune=int(tuning[best]["n_pool"]), final=int(finals[0]["n_pool"])),
                  n_validation_pool=int(tuning[best].get("n_validation_pool", 0)), dropped=split.dropped,
                  require_antisymmetry=bool(require_antisymmetry),
                  n_parameters={json.dumps(t["cell"], sort_keys=True): t["n_parameters"] for t in tuning},
                  seconds_per_epoch={json.dumps(t["cell"], sort_keys=True): t["seconds_per_epoch"] for t in tuning},
                  seconds_per_epoch_final=float(np.mean([f["seconds_per_epoch"] for f in finals])),
                  n_extra_pairs=dict(tune=0, final=0),
                  diverged_cells=[dict(cell=t["cell"], epoch=t["epochs_run"], error=t["error"]) for t in tuning if t.get("diverged")],
                  fit_seconds=float(sum(f["seconds"] for f in all_fits)), cached_fits=cached_fits,
                  parquet_sha256=file_sha256(parquet_path), environment=environment(),
                  wall_seconds=time.time() - unit_start, host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"))
    write_json(record_path, record)
    return record
