#!/usr/bin/env python3
"""transfer_x.py — D1XT (docs/specs/D1XT.md; the D1XT row of DECISIONS.md): transfer learning for the interior cells.
Pretrained network = rel2 final network m (trained on D1 only, unchanged). Fine-tuning = a few more epochs on D1 + D1X
with a fixed share rho of interior pairs per epoch (D1 pairs kept in every epoch against forgetting).

    python transfer_x.py prep                                  # pairgnn env, CPU: checks, six inner data folders
    python transfer_x.py train --arm gate                      # pairgnn env, GPU: T-0 (start = rel2 net, planned share)
    python transfer_x.py train --arm Fsel --task i --ntasks n  # pairgnn env, GPU: share i of the 144 inner fine-tunes
    python transfer_x.py train --arm Fcv  --task i --ntasks n  # pairgnn env, GPU: share i of the 96 fine-tunes for c*
    python transfer_x.py select                                # reactot (py.slurm), CPU: c_f per outer fold, and c*
    python transfer_x.py train --arm F    --task i --ntasks n  # pairgnn env, GPU: test networks (<= 20)
    python transfer_x.py train --arm TL   --task i --ntasks n  # pairgnn env, GPU: the final TL model (5 networks)
    python transfer_x.py predict                               # pairgnn env, GPU: axis pairs of F, TL and lam0 (KV-0)
    python transfer_x.py runs                                  # any env: results/transfer/T_runs.csv

Data folders (all read only, from D1XK): K4_f = rel2 data + the eligible rows outside fold f; K1_all = rel2 data + all
229 eligible rows. Inner folders S_<q1>_<q2> = rel2 data + the eligible rows of quarters q1 and q2 (built here, $ST/data).
Fine-tune (one network): start from rel2 final_seed<m>.pt with its own standardisation; E epochs on the folder, AdamW
  lr eta (weight decay as rel2), cosine to 0 over the E epochs, batch, dropout and loss as rel2; each epoch draws
  n_pick = number of training reactions pairs, round(rho n_pick) of them from the pairs that hold an interior
  reaction (with replacement only if more than there are) and the rest from the D1 pairs (without replacement).
  seed 20261019 + m. Cells (eta, E, rho): GRID_F, c = 0 = no fine-tuning (rel2 itself).
Fsel (nested choice, the test): outer fold f, validation quarter g != f, S = the other two quarters: networks m = 0, 1
  fine-tuned on S_<q1>_<q2> predict the evaluated rows of g; c_f = the cell with the lowest barrier MAE over the three g
  (A2 estimate of the mean of the two networks; ties -> lower c). The rows of f are never used to choose c_f.
Fcv (choice for the final model): networks m = 0, 1 fine-tuned on K4_f predict the evaluated rows of f; c* = the cell
  with the lowest barrier MAE over all 190 evaluated rows (ties -> lower c). c* is used only for TL, never to score.
F: networks m = 0..4 fine-tuned on K4_f with c_f (none if c_f = 0: rel2 itself) -> scored on fold f (transfer_eval.py).
TL: networks m = 0..4 fine-tuned on K1_all with c* (the final transfer-learning model; no held-out row is left).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kfold_x as KX  # noqa: E402

RES = HERE / "results"
KRES = RES / "kfold"
TRES = RES / "transfer"
D1XRES = HERE.parent / "results"
SK = KX.SK                                                          # D1XK scratch (read only here)
ST = Path(os.environ.get("D1XT_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer"))
PGS, BASE, FINAL_DIR, TOK_ALL = KX.PGS, KX.BASE, KX.FINAL_DIR, KX.TOK_ALL
FOLDS = KX.FOLDS
SEED0 = 20261019
N_NETS, CHOICE_SEEDS = 5, (0, 1)
INNER = list(itertools.combinations(FOLDS, 2))                      # the two training quarters of an inner fine-tune
PAIRS_D1X_SHA = "af3ad4da304628436bcc361b8c82943a45a6c17399c70a4be1800ac927bc1214"
TOL_KV0 = 1e-4
ETA0 = 1e-3
# cell 0 = no fine-tuning; then eta (small first) x epochs (few first) x rho (small first): ties go to the earlier cell
GRID_F = [dict(c=0, eta=None, epochs=0, rho=None)] + [
    dict(c=k, eta=eta, epochs=e, rho=r) for k, (eta, e, r) in
    enumerate(itertools.product((ETA0 / 10, ETA0 / 3), (5, 20), (0.01, 0.05, 0.2)), start=1)]
INNER_EXPECT = {                                                    # D1XM 3.2 (same construction, same rows)
    "S_E1_E2": dict(n_add=116, n_anchor_pairs=212, n_reactions=8707, n_pairs=277394, sha12="69b02623b947", n_val=94),
    "S_E1_T1": dict(n_add=113, n_anchor_pairs=207, n_reactions=8704, n_pairs=277389, sha12="33363791dec5", n_val=96),
    "S_E1_T2": dict(n_add=114, n_anchor_pairs=214, n_reactions=8705, n_pairs=277396, sha12="8801a979891d", n_val=90),
    "S_E2_T1": dict(n_add=115, n_anchor_pairs=205, n_reactions=8706, n_pairs=277387, sha12="b1572a46e4aa", n_val=100),
    "S_E2_T2": dict(n_add=116, n_anchor_pairs=212, n_reactions=8707, n_pairs=277394, sha12="eb2ed55980dd", n_val=94),
    "S_T1_T2": dict(n_add=113, n_anchor_pairs=207, n_reactions=8704, n_pairs=277389, sha12="3a46965a60bd", n_val=96),
}


# ------------------------------------------------------------------ pure helpers (tested in test_transfer.py)
def mixed_batches(rng: np.random.Generator, d_idx: np.ndarray, x_idx: np.ndarray, n_pick: int, rho: float,
                  batch_size: int = 64):
    """One epoch: round(rho n_pick) pairs from x_idx (with replacement only if more than len(x_idx)), the rest from
    d_idx without replacement, shuffled together, in mini-batches. Yields index arrays into the training pairs."""
    n_x = int(round(rho * n_pick))
    n_d = min(n_pick - n_x, len(d_idx))
    take_x = rng.choice(x_idx, size=n_x, replace=n_x > len(x_idx)) if n_x else np.zeros(0, int)
    take_d = rng.choice(d_idx, size=n_d, replace=False)
    order = rng.permutation(np.concatenate([take_d, take_x]))
    for start in range(0, len(order), batch_size):
        yield order[start:start + batch_size]


def split_runs(runs: list, task: int, ntasks: int) -> list:
    """Contiguous blocks, so that one task loads few data folders."""
    return [runs[k] for k in np.array_split(np.arange(len(runs)), ntasks)[task]]


def inner_set(f: str, g: str) -> tuple:
    """The two quarters an inner fine-tune for outer fold f and validation quarter g is trained on."""
    return tuple(q for q in FOLDS if q not in (f, g))


def choose_cell(table: pd.DataFrame) -> pd.DataFrame:
    """table: rows (fold, c, mae). Per fold the lowest mae; ties -> the lower c (the milder cell)."""
    t = table.sort_values(["fold", "mae", "c"], kind="mergesort")
    return t.groupby("fold", sort=True).head(1).reset_index(drop=True)


def choose_global(table: pd.DataFrame) -> int:
    """table: rows (c, mae) over all evaluated rows. Lowest mae; ties -> the lower c."""
    t = table.sort_values(["mae", "c"], kind="mergesort")
    return int(t.iloc[0].c)


# ------------------------------------------------------------------ inputs
def fold_table() -> pd.DataFrame:
    return pd.read_csv(KRES / "folds.csv", dtype={"job_id": str})


def write_json(path: Path, obj) -> None:
    KX.write_json(path, obj)


def sha(p) -> str:
    return KX.sha(p)


# ------------------------------------------------------------------ prep
def cmd_prep() -> int:
    KX.rel2_imports()
    import make_tables as MT
    stop = []
    kprep = json.loads((KRES / "K_prep.json").read_text())
    if kprep["stop"]:
        stop.append(f"D1XK K_prep.json has stop entries: {kprep['stop']}")
    for ens in [f"K4_{f}" for f in FOLDS] + ["K1_all"]:              # D1XK data folders, unchanged
        for name, h in kprep["ensembles"][ens]["sha256"].items():
            if sha(SK / "data" / ens / name) != h:
                stop.append(f"$SK/data/{ens}/{name} differs from K_prep.json")
    if sha(KX.PAIRS) != PAIRS_D1X_SHA:
        stop.append("$SK/pairs_d1x.csv sha256 differs")
    lam0 = {p.name: sha(p) for p in sorted(FINAL_DIR.glob("final_seed*.pt"))}
    if lam0 != kprep["lam0_sha256"]:
        stop.append("rel2 final networks differ from K_prep.json")
    for f in FOLDS:
        for m in range(10):
            if not (SK / "pred" / f"K4_{f}" / f"seed{m}.csv").is_file():
                stop.append(f"missing $SK/pred/K4_{f}/seed{m}.csv")
    for m in range(N_NETS):
        if not (SK / "pred" / "lam0" / f"seed{m}.csv").is_file():
            stop.append(f"missing $SK/pred/lam0/seed{m}.csv")
    if stop:
        write_json(TRES / "T_prep.json", dict(stop=stop))
        print("\n".join(stop))
        return 3
    F = fold_table()
    lab = {r["job_id"]: r for r in json.load(open(D1XRES / "labels_d1x.json"))}
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    tm_x = pd.read_csv(RES / "T_manifest_all.csv")
    tm_x = tm_x[tm_x.rxn_id >= 3000000].set_index("rxn_id", drop=False)
    three = pd.read_parquet(D1XRES / "labels_d1x_3ch.parquet").set_index("meta_rxn_id")
    el = F[F.eligible]
    rep = dict(spec="docs/specs/D1XT.md", written=time.strftime("%F %T"), rel2=KX.REL2, inner={}, stop=[])
    sk_saved = KX.SK
    KX.SK = ST                                                      # build_folder writes to KX.SK / data / <name>
    try:
        for q1, q2 in INNER:
            name = f"S_{q1}_{q2}"
            jobs = sorted(el[el.fold.isin([q1, q2])].job_id)
            info = KX.build_folder(name, jobs, lab, Q, Ap, tm_x, MT)
            chk = KX.k1_checks(name, info, three)
            val = sorted(F[F.evaluated & ~F.fold.isin([q1, q2])].job_id)
            got = dict(n_add=info["n_add"], n_anchor_pairs=info["n_anchor_pairs"], n_reactions=chk["n_reactions"],
                       n_pairs=chk["n_pairs"], sha12=info["sha256"]["reactions.csv"][:12], n_val=len(val))
            rep["inner"][name] = dict(info, K1=chk, n_val=len(val), expected=INNER_EXPECT[name], got=got)
            for k in ("a_ok", "b_ok", "c_ok"):
                if chk.get(k) is False:
                    rep["stop"].append(f"{name}: K-1 {k[0]} failed")
            if got != INNER_EXPECT[name]:
                rep["stop"].append(f"{name}: {got} != expected {INNER_EXPECT[name]}")
            print(json.dumps(dict(name=name, **got)), flush=True)
    finally:
        KX.SK = sk_saved
    write_json(TRES / "T_prep.json", rep)
    return 3 if rep["stop"] else 0


# ------------------------------------------------------------------ training
def setting() -> dict:
    return json.loads((FINAL_DIR / "final.json").read_text())["setting"]


def interior_ids(ds) -> np.ndarray:
    base = set(pd.read_csv(BASE / "reactions.csv", usecols=["rxn_id"]).rxn_id.astype(int))
    return np.array(sorted(set(int(r) for r in ds.rxn_ids) - base), dtype=int)


def fine_tune(ds, start_pt: Path, seed: int, n_epochs: int, rho: float, lr: float, log_every: int = 5):
    """Fine-tune rel2 network start_pt (its weights and its own standardisation) on ds: n_epochs epochs of
    mixed_batches(rho), AdamW(lr, rel2 weight decay), cosine to 0 over n_epochs, rel2 batch size and loss.
    Returns (pairgnn Fit, record)."""
    import torch
    from pairgnn import constants as K
    from pairgnn import training as T
    from pairgnn.model import pair_batch
    T.seed_everything(seed)
    rng = np.random.default_rng(seed)
    ids = ds.rxn_ids
    train = ds.pairs(ids)
    model, scaler, _ = T.load_model(Path(start_pt), T.DEVICE)
    tensors = scaler.tensors(ds.reactions, T.DEVICE)
    s = torch.tensor(scaler.target_scale, dtype=torch.float32, device=T.DEVICE)
    y = torch.tensor(train.y, dtype=torch.float32, device=T.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=K.WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
    xs = interior_ids(ds)
    is_x = np.isin(train.ids[:, 0], xs) | np.isin(train.ids[:, 1], xs)
    d_idx, x_idx = np.flatnonzero(~is_x), np.flatnonzero(is_x)
    history, start = [], time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        losses, n_x, n_all = [], 0, 0
        for chosen in mixed_batches(rng, d_idx, x_idx, len(ids), rho, K.BATCH_SIZE):
            batch, index_i, index_j = pair_batch(tensors, train.rows_i[chosen], train.rows_j[chosen])
            loss = T.loss_fn(model(batch, index_i, index_j), y[torch.as_tensor(chosen, device=T.DEVICE)], s)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
            n_x += int(is_x[chosen].sum())
            n_all += len(chosen)
        schedule.step()
        rec = dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - start, x_share=n_x / n_all)
        if not np.isfinite(rec["loss"]):
            raise RuntimeError(f"loss not finite at epoch {epoch}")
        history.append(rec)
        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"    epoch {epoch}: loss {rec['loss']:.4f} interior share {rec['x_share']:.4f}", flush=True)
    model.eval()
    fitted = T.Fit(model, scaler, tensors, dict(setting()["cell"]), n_epochs, float("inf"), history, time.time() - start)
    record = dict(n_reactions=int(len(ids)), n_pairs=int(len(train)), n_interior=int(len(xs)),
                  n_interior_pairs=int(len(x_idx)),
                  x_share_mean=float(np.mean([h["x_share"] for h in history])) if history else None)
    return fitted, record


def save_net(out: Path, fitted, seed: int, extra: dict, record: dict, ds) -> None:
    from pairgnn import training as T
    check = T.antisymmetry(fitted, ds.pairs(ds.rxn_ids), seed=seed)
    if not check["ok"]:
        raise SystemExit(f"STOP: antisymmetry check failed for {out}: {check}")
    info = dict(seed=seed, cell=fitted.cell, epochs=int(fitted.best_epoch), seconds=fitted.seconds,
                target_scale=fitted.scaler.target_scale.tolist(), antisymmetry=check,
                loss_tail=[h["loss"] for h in fitted.history[-3:]], **extra, **record)
    T.save_model(out / "final_seed0.pt", fitted, dict(fold="all", seed=seed, epochs=int(fitted.best_epoch), **extra))
    T.write_json(out / "final_seed0.json", info)
    T.write_json(out / "final.json", dict(setting=dict(cell=fitted.cell, epochs=int(fitted.best_epoch)),
                                          n_reactions=record["n_reactions"], n_pairs=record["n_pairs"], seeds=[info],
                                          environment=T.environment()))


def run_list(arm: str) -> list:
    if arm == "Fsel":
        return [dict(arm="Fsel", S=(q1, q2), m=m, cell=c, data=ST / "data" / f"S_{q1}_{q2}",
                     out=ST / "fsel" / f"S_{q1}_{q2}" / f"c{c['c']}_m{m}")
                for q1, q2 in INNER for c in GRID_F[1:] for m in CHOICE_SEEDS]
    if arm == "Fcv":
        return [dict(arm="Fcv", f=f, m=m, cell=c, data=SK / "data" / f"K4_{f}",
                     out=ST / "fcv" / f"K4_{f}" / f"c{c['c']}_m{m}")
                for f in FOLDS for c in GRID_F[1:] for m in CHOICE_SEEDS]
    choice = json.loads((TRES / "T_choice.json").read_text())
    if arm == "F":
        return [dict(arm="F", f=f, m=m, cell=choice["outer"][f], data=SK / "data" / f"K4_{f}",
                     out=ST / "models" / f"F_{f}" / f"seed{m}")
                for f in FOLDS for m in range(N_NETS) if choice["outer"][f]["c"] != 0]
    if arm == "TL":
        if choice["final"]["c"] == 0:
            return []
        return [dict(arm="TL", m=m, cell=choice["final"], data=SK / "data" / "K1_all",
                     out=ST / "models" / "TL" / f"seed{m}") for m in range(N_NETS)]
    raise SystemExit(f"unknown arm {arm}")


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU visible to this task")
    return torch.cuda.get_device_name(0)


def state_diff(a, b) -> float:
    if list(a) != list(b):
        return float("inf")
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def cmd_gate() -> int:
    """T-0 on K4_E1 with rel2 final_seed0: (a) zero epochs give back the rel2 network exactly and keep its
    standardisation; (b) one epoch with rho = 0.05 draws exactly round(0.05 n_pick) interior pairs, the loss is
    finite and the weights move."""
    KX.rel2_imports()
    import torch
    from pairgnn import training as T
    from pairgnn.data import Dataset
    gpu = check_gpu()
    ds = Dataset(SK / "data" / "K4_E1", TOK_ALL)
    start = FINAL_DIR / "final_seed0.pt"
    ref, ref_scaler, _ = T.load_model(start, T.DEVICE)
    zero, _ = fine_tune(ds, start, SEED0, 0, 0.05, ETA0 / 10)
    one, rec = fine_tune(ds, start, SEED0, 1, 0.05, ETA0 / 10, log_every=1)
    d0 = state_diff(ref.state_dict(), zero.model.state_dict())
    d1 = state_diff(ref.state_dict(), one.model.state_dict())
    same_scale = bool(np.array_equal(np.asarray(ref_scaler.target_scale), np.asarray(one.scaler.target_scale)))
    n_pick = len(ds.rxn_ids)
    want = round(0.05 * n_pick) / n_pick
    loss1 = one.history[0]["loss"] if one.history else None
    out = dict(gpu=gpu, torch=torch.__version__, zero_epochs_max_diff=d0, one_epoch_max_diff=d1,
               same_standardisation=same_scale, x_share_epoch1=rec["x_share_mean"], x_share_planned=want,
               n_reactions=n_pick, n_interior=rec["n_interior"], n_interior_pairs=rec["n_interior_pairs"],
               n_pairs=rec["n_pairs"], loss_epoch1=loss1)
    out["pass"] = bool(d0 == 0.0 and d1 > 0.0 and same_scale and loss1 is not None and np.isfinite(loss1)
                       and abs(rec["x_share_mean"] - want) < 1e-12)
    write_json(TRES / "T_gate.json", out)
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 3


def predict_rows(fitted, job_ids: set, lab: pd.DataFrame, pairs_axis: pd.DataFrame) -> pd.DataFrame:
    """Axis-pair predictions (pairs_d1x.csv) of the rows job_ids with a fitted network."""
    from pairgnn.data import Reactions
    from pairgnn.model import predict
    mids = set(lab[lab.job_id.isin(job_ids)].meta_rxn_id.astype(int))
    pv = pairs_axis[pairs_axis.i_rxn.isin(mids)].reset_index(drop=True)
    if pv.i_rxn.nunique() != len(job_ids):
        raise SystemExit(f"STOP: {pv.i_rxn.nunique()} of {len(job_ids)} rows have axis pairs")
    Rv = Reactions(set(pv.i_rxn) | set(pv.j_rxn), TOK_ALL)
    tv = fitted.scaler.tensors(Rv, fitted.tensors["mask"].device)
    yhat = predict(fitted.model, fitted.scaler.target_scale, tv,
                   np.array([Rv.row_of[int(i)] for i in pv.i_rxn]), np.array([Rv.row_of[int(j)] for j in pv.j_rxn]))
    out = pv[["pair_id", "i_rxn", "j_rxn"]].copy()
    for k, t in enumerate(("strain", "inter", "solv", "barrier")):
        out[t] = yhat[:, k]
    return out


def cmd_train(arm: str, task: int, ntasks: int) -> int:
    if arm == "gate":
        return cmd_gate()
    KX.rel2_imports()
    from pairgnn.data import Dataset
    gpu = check_gpu()
    runs = run_list(arm)
    mine = split_runs(runs, task, ntasks) if runs else []
    print(f"[transfer_x] {arm} task {task}/{ntasks}: {len(mine)} of {len(runs)} runs on {gpu}", flush=True)
    cache = {}
    pairs_axis = pd.read_csv(KX.PAIRS)
    F = fold_table()
    lab = pd.read_parquet(RES / "labels_d1x_3ch_f.parquet", columns=["job_id", "meta_rxn_id"])
    for r in mine:
        pred_only = arm in ("Fsel", "Fcv")
        done = r["out"] / ("pred.csv" if pred_only else "final_seed0.pt")
        if done.is_file() and (r["out"] / ("run.json" if pred_only else "final_seed0.json")).is_file():
            print(f"[transfer_x] skip {r['out']}", flush=True)
            continue
        if str(r["data"]) not in cache:
            cache.clear()
            cache[str(r["data"])] = Dataset(r["data"], TOK_ALL)
        ds = cache[str(r["data"])]
        seed = SEED0 + r["m"]
        c = r["cell"]
        start = FINAL_DIR / f"final_seed{r['m']}.pt"
        t0 = time.time()
        fitted, rec = fine_tune(ds, start, seed, int(c["epochs"]), float(c["rho"]), float(c["eta"]))
        extra = dict(arm=arm, c=int(c["c"]), rho=float(c["rho"]), eta=float(c["eta"]), start=start.name)
        if not pred_only:
            save_net(r["out"], fitted, seed, extra, rec, ds)
        else:
            if arm == "Fsel":                                           # the two quarters outside S
                val = set(F[F.evaluated & ~F.fold.isin(r["S"])].job_id)
                tag = dict(S="_".join(r["S"]))
            else:                                                       # Fcv: the evaluated rows of fold f
                val = set(F[F.evaluated & (F.fold == r["f"])].job_id)
                tag = dict(f=r["f"])
            out = predict_rows(fitted, val, lab, pairs_axis)
            r["out"].mkdir(parents=True, exist_ok=True)
            KX.write_atomic(r["out"] / "pred.csv", out.to_csv(index=False))
            write_json(r["out"] / "run.json", dict(**tag, m=r["m"], seed=seed, gpu=gpu, seconds=fitted.seconds,
                                                   loss_tail=[h["loss"] for h in fitted.history[-3:]], **extra, **rec))
        del fitted
        print(f"[transfer_x] done {arm} {r['out']} {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------ choices
def cmd_select() -> int:
    import transfer_eval as TE
    F = fold_table()
    ctx = TE.load_ctx(RES / "labels_d1x_3ch_f.parquet", RES / "anchors_d1x_p4.csv", BASE / "reactions.csv")
    lam0 = [SK / "pred" / "lam0" / f"seed{m}.csv" for m in CHOICE_SEEDS]
    rows = []
    for f in FOLDS:                                                     # nested: c_f from the three other quarters
        for c in GRID_F:
            ae = []
            for g in FOLDS:
                if g == f:
                    continue
                val = F[F.evaluated & (F.fold == g)].job_id.tolist()
                if c["c"] == 0:
                    files = lam0
                else:
                    q1, q2 = inner_set(f, g)
                    files = [ST / "fsel" / f"S_{q1}_{q2}" / f"c{c['c']}_m{m}" / "pred.csv" for m in CHOICE_SEEDS]
                ae.append(TE.inner_abs_errors(val, files, ctx))
            ae = np.concatenate(ae)
            want = int((F.evaluated & (F.fold != f)).sum())
            if len(ae) != want:
                raise SystemExit(f"STOP: fold {f} cell {c['c']}: {len(ae)} inner rows, want {want}")
            rows.append(dict(level="outer", fold=f, c=c["c"], eta=c["eta"], epochs=c["epochs"], rho=c["rho"],
                             n_rows=len(ae), mae=float(ae.mean())))
    cv = []
    for c in GRID_F:                                                    # c* for the final model: plain 4-fold CV
        ae = []
        for f in FOLDS:
            val = F[F.evaluated & (F.fold == f)].job_id.tolist()
            files = lam0 if c["c"] == 0 else [ST / "fcv" / f"K4_{f}" / f"c{c['c']}_m{m}" / "pred.csv"
                                              for m in CHOICE_SEEDS]
            ae.append(TE.inner_abs_errors(val, files, ctx))
        ae = np.concatenate(ae)
        if len(ae) != int(F.evaluated.sum()):
            raise SystemExit(f"STOP: Fcv cell {c['c']}: {len(ae)} rows, want {int(F.evaluated.sum())}")
        cv.append(dict(level="final", fold="all", c=c["c"], eta=c["eta"], epochs=c["epochs"], rho=c["rho"],
                       n_rows=len(ae), mae=float(ae.mean())))
    T = pd.DataFrame(rows + cv)
    pick = choose_cell(T[T.level == "outer"])
    cstar = choose_global(T[T.level == "final"])

    def cell(c, mae):
        g = GRID_F[c]
        return dict(c=int(c), eta=g["eta"], epochs=int(g["epochs"]), rho=g["rho"], mae=float(mae))
    choice = dict(outer={r.fold: cell(r.c, r.mae) for r in pick.itertuples()},
                  final=cell(cstar, float(T[(T.level == "final") & (T.c == cstar)].mae.iloc[0])))
    TRES.mkdir(parents=True, exist_ok=True)
    KX.write_atomic(TRES / "T_select.csv", T.to_csv(index=False))
    write_json(TRES / "T_choice.json", choice)
    print(T[T.level == "outer"].pivot(index="c", columns="fold", values="mae").round(4).to_string())
    print(T[T.level == "final"][["c", "mae"]].round(4).to_string(index=False))
    print(json.dumps(choice, indent=1))
    return 0


# ------------------------------------------------------------------ predict
def cmd_predict() -> int:
    """Axis pairs ($SK/pairs_d1x.csv, 419 pairs) of every F and TL network and, as KV-0, of the rel2 networks with
    the same in-process steps (load_model, the network's own standardisation, predict): lam0 must equal the D1XK files
    made by rel2 predict.py ($SK/pred/lam0/seed<m>.csv) within 1e-4 kcal/mol."""
    KX.rel2_imports()
    from pairgnn import constants as K
    from pairgnn.data import Reactions
    from pairgnn.model import predict
    from pairgnn.training import DEVICE, load_model
    gpu = check_gpu()
    choice = json.loads((TRES / "T_choice.json").read_text())
    pairs = pd.read_csv(KX.PAIRS)
    R = Reactions(set(pairs.i_rxn) | set(pairs.j_rxn), TOK_ALL)
    ri = np.array([R.row_of[int(r)] for r in pairs.i_rxn])
    rj = np.array([R.row_of[int(r)] for r in pairs.j_rxn])
    nets = [("lam0", m, FINAL_DIR / f"final_seed{m}.pt", ST / "pred" / "lam0" / f"seed{m}.csv") for m in range(N_NETS)]
    for f in FOLDS:
        nets += [("F", m, FINAL_DIR / f"final_seed{m}.pt" if choice["outer"][f]["c"] == 0
                  else ST / "models" / f"F_{f}" / f"seed{m}" / "final_seed0.pt",
                  ST / "pred" / "F" / f"F_{f}" / f"seed{m}.csv") for m in range(N_NETS)]
    nets += [("TL", m, FINAL_DIR / f"final_seed{m}.pt" if choice["final"]["c"] == 0
              else ST / "models" / "TL" / f"seed{m}" / "final_seed0.pt",
              ST / "pred" / "TL" / f"seed{m}.csv") for m in range(N_NETS)]
    kv0 = {}
    for arm, m, pt, out in nets:
        if not pt.is_file():
            raise SystemExit(f"STOP: missing {pt}")
        if not out.is_file():
            model, scaler, _ = load_model(pt, DEVICE)
            yhat = predict(model, scaler.target_scale, scaler.tensors(R, DEVICE), ri, rj)
            frame = pairs[["pair_id", "i_rxn", "j_rxn"]].copy()
            for k, t in enumerate(K.TARGETS):
                frame[t] = yhat[:, k]
            out.parent.mkdir(parents=True, exist_ok=True)
            KX.write_atomic(out, frame.to_csv(index=False))
        if arm == "lam0":
            new = pd.read_csv(out).set_index(["i_rxn", "j_rxn"])
            ref = pd.read_csv(SK / "pred" / "lam0" / f"seed{m}.csv").set_index(["i_rxn", "j_rxn"])
            common = new.index.intersection(ref.index)
            d = float(np.abs(new.loc[common, list(K.TARGETS)].to_numpy() - ref.loc[common, list(K.TARGETS)].to_numpy()).max())
            kv0[f"lam0_seed{m}"] = dict(n_pairs=int(len(common)), max_diff=d)
    rows = [dict(arm=p.relative_to(ST / "pred").parts[0], file=str(p.relative_to(ST / "pred")), sha256=sha(p))
            for p in sorted((ST / "pred").rglob("*.csv"))]
    KX.write_atomic(TRES / "T_pred.csv", pd.DataFrame(rows).to_csv(index=False))
    worst = max(v["max_diff"] for v in kv0.values())
    n_ok = all(v["n_pairs"] == len(pairs) for v in kv0.values())
    write_json(TRES / "T_pred_KV0.json", dict(gpu=gpu, max_diff=worst, all_419_pairs=n_ok, detail=kv0))
    want = N_NETS * (1 + len(FOLDS) + 1)
    print(f"{len(rows)} prediction files (want {want}); KV-0 max diff {worst:.3g}, all pairs {n_ok}")
    return 0 if (len(rows) == want and worst <= TOL_KV0 and n_ok) else 3


# ------------------------------------------------------------------ runs
def cmd_runs() -> int:
    rows = []
    for d in sorted((ST / "models").glob("*/seed*")) if (ST / "models").is_dir() else []:
        if not (d / "final_seed0.json").is_file():
            continue
        s = json.loads((d / "final_seed0.json").read_text())
        env = json.loads((d / "final.json").read_text()).get("environment", {})
        rows.append(dict(arm=s["arm"], ens=d.parent.name, m=int(d.name[4:]), seed=s["seed"], c=s["c"], eta=s["eta"],
                         epochs=s["epochs"], rho=s["rho"], x_share_mean=s["x_share_mean"],
                         n_reactions=s["n_reactions"], n_pairs=s["n_pairs"], n_interior=s["n_interior"],
                         n_interior_pairs=s["n_interior_pairs"], seconds=round(float(s["seconds"]), 1),
                         antisymmetry_ok=bool(s["antisymmetry"]["ok"]), gpu=env.get("gpu"),
                         pt_sha256=sha(d / "final_seed0.pt")))
    for sub in ("fsel", "fcv"):
        for p in sorted((ST / sub).glob("*/*/run.json")) if (ST / sub).is_dir() else []:
            s = json.loads(p.read_text())
            rows.append(dict(arm=s["arm"], ens=p.parent.parent.name, m=s["m"], seed=s["seed"], c=s["c"], eta=s["eta"],
                             epochs=None, rho=s["rho"], x_share_mean=s["x_share_mean"], n_reactions=s["n_reactions"],
                             n_pairs=s["n_pairs"], n_interior=s["n_interior"], n_interior_pairs=s["n_interior_pairs"],
                             seconds=round(float(s["seconds"]), 1), gpu=s["gpu"]))
    L = pd.DataFrame(rows)
    KX.write_atomic(TRES / "T_runs.csv", L.to_csv(index=False))
    print(L.groupby("arm").size().to_string() if len(L) else "no runs")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "select", "predict", "runs"])
    ap.add_argument("--arm", choices=["gate", "Fsel", "Fcv", "F", "TL"], default=None)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "prep":
        sys.exit(cmd_prep())
    if a.cmd == "train":
        if a.arm is None:
            raise SystemExit("--arm is required")
        sys.exit(cmd_train(a.arm, int(os.environ.get("SLURM_ARRAY_TASK_ID", a.task)), a.ntasks))
    if a.cmd == "select":
        sys.exit(cmd_select())
    if a.cmd == "predict":
        sys.exit(cmd_predict())
    sys.exit(cmd_runs())
