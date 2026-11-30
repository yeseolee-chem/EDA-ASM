#!/usr/bin/env python3
"""ABL3 Phase C (docs/specs/ABL3.md 9-1): the test-pool predictions of every arm in one table, and the reference-pair view.

    python analysis/abl3/collect.py [--arms B0,...]    env_d1fu2 (analysis/abl3/jobs/run.slurm, repository root), CPU

Copy of analysis/imp3/collect.py for the pool units. Models: B0 and the 11 arms (each = its 5 fold units concatenated) plus
GNN3R2 (the CV predictions, C_ref only). Outputs:
  $AB/C/C_fam.parquet       every unit's test-pool predictions (long: a_rxn, b_rxn, fold, arm, model, target, y, yhat,
                            yhat_seed_sd, yhat_rev, core, ref_pair_id, ref_sign, in_P_main); too large for git ->
                            results/C_fam_index.json carries its sha256 and counts (DECISIONS DEC-5)
  results/C_ref.parquet     the rows with a ref_pair_id (8,175 pairs per model) in gnn3's PREDICTION_COLUMNS layout, y and
                            yhat multiplied by ref_sign (pair-table direction: a = substituted, b = reference) + GNN3R2
  results/C_units.csv       one row per unit (chosen cell, epochs, parameters, seconds per epoch, wall time, gates)
  results/C_report.json     gates C-1 (pair set and fold = GNN3R2's, 8,175), C-2 (y = channel_truth, 1e-9), C-3 (no NaN)
Units missing -> exit 2 (training not finished). An arm with a failed unit gate is excluded and listed as stopped (spec 11;
DEC-9); B0 stopped or C-2 failed -> exit 3 (전체 중단).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import metrics as M  # noqa: E402

TOL = 1e-9
POOL_COLUMNS = ["a_rxn", "b_rxn", "fold", "arm", "model", "target", "y", "yhat", "yhat_seed_sd", "yhat_rev", "core", "ref_pair_id", "ref_sign", "in_P_main"]
REF_COLUMNS = ["pair_id", "ref_kind", "pos", "fold", "rung", "arm", "model", "target", "y", "yhat", "base", "beta", "yhat_seed_sd"]
C_FAM = C.C_DIR / "C_fam.parquet"


def gnn3_evaluate():
    spec = importlib.util.spec_from_file_location("gnn3_evaluate", C.GNN3_PACKAGE / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit_files(name: str) -> dict:
    return dict(json=C.UNITS / f"{name}.json", parquet=C.UNITS / f"{name}.parquet", gates=C.UNITS / f"{name}.gates.json")


def reference_view(frame: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The rows with a ref_pair_id in the PREDICTION_COLUMNS layout, turned to the pair table's direction."""
    part = frame[frame.ref_pair_id != ""].copy()
    sign = part.ref_sign.to_numpy(float)
    attributes = pairs.loc[part.ref_pair_id, ["ref_kind", "pos"]]
    return pd.DataFrame(dict(pair_id=part.ref_pair_id.to_numpy(str), ref_kind=attributes.ref_kind.to_numpy(str), pos=attributes.pos.to_numpy(str),
                             fold=part.fold.to_numpy(int), rung="lf3", arm=part.arm.to_numpy(str), model=part.model.to_numpy(str),
                             target=part.target.to_numpy(str), y=part.y.to_numpy(float) * sign, yhat=part.yhat.to_numpy(float) * sign, base=0.0,
                             beta=0.0, yhat_seed_sd=part.yhat_seed_sd.to_numpy(float)))[REF_COLUMNS]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(C.ARMS))
    args = parser.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in C.ARMS for a in arms):
        raise SystemExit(f"unknown arm in {arms}")
    t0 = time.time()
    names = {a: C.unit_names(a) for a in arms}
    missing = [n for a in arms for n in names[a] if not unit_files(n)["gates"].is_file()]
    if missing:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["units missing"], arms=arms, n_missing=len(missing), missing=missing[:60],
                                                   note="units missing: training not finished (exit 2)"))
        print(f"{len(missing)} units missing (exit 2): {missing[:10]}")
        return 2
    gates_by_unit, rows, stopped = {}, [], {}
    for a in arms:
        bad = []
        for n in names[a]:
            g = C.read_json(unit_files(n)["gates"])
            gates_by_unit[n] = dict(ok=g["ok"], arm=a, gates={k: dict(ok=v.get("ok"), **{kk: vv for kk, vv in v.items()
                                                                                       if kk in ("max_abs_yhat", "max_abs", "m1_max", "n", "cells", "chosen",
                                                                                                 "error", "required", "n_rows", "want", "leak_ok", "finite",
                                                                                                 "final_pool_is_whole_table", "test_pool_reactions_equal_test")})
                                                            for k, v in g["gates"].items() if isinstance(v, dict)})
            if not g["ok"] or not all(p.is_file() for p in unit_files(n).values()):
                bad.append(n)
                continue
            rec = C.read_json(unit_files(n)["json"])
            rows.append(dict(g["summary"], n_parameters_json=json.dumps(rec["n_parameters"]), seconds_per_epoch_json=json.dumps(rec["seconds_per_epoch"])))
        if bad:
            stopped[a] = bad
    if "B0" in stopped:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["B0 stopped"], arms=arms, stopped_arms=stopped, unit_gates=gates_by_unit,
                                                   note="B0 recorded a failed unit gate: 전체 중단 (spec 11)"))
        print(f"STOP: B0 units with a failed gate: {stopped['B0']}")
        return 3
    collected = [a for a in arms if a not in stopped]
    rows = [r for r in rows if r["arm"] in collected]
    E = gnn3_evaluate()
    truth, _ = M.channel_truth(C.PAIRS)
    pairs = pd.read_csv(C.PAIRS, dtype={"pair_id": str}).set_index("pair_id")
    pairs["ref_kind"], pairs["pos"] = pairs.ref_kind.fillna("").astype(str), pairs.pos.fillna("").astype(str)
    G = E.read_predictions(C.GNN3_CV, False)
    frames = [pd.read_parquet(unit_files(n)["parquet"])[POOL_COLUMNS] for a in collected for n in names[a]]
    fam = pd.concat(frames, ignore_index=True)
    fam["ref_pair_id"] = fam.ref_pair_id.fillna("").astype(str)
    ref = reference_view(fam, pairs)
    gnn3r2 = pd.concat([pd.read_parquet(C.GNN3_CV / f"gnn3_fold{k}.parquet") for k in range(C.N_FOLDS)], ignore_index=True)
    gnn3r2 = gnn3r2.assign(pair_id=gnn3r2.pair_id.astype(str), arm=C.REFERENCE_MODEL, model=C.REFERENCE_MODEL)[REF_COLUMNS]
    ref = pd.concat([ref, gnn3r2], ignore_index=True)
    models = collected + [C.REFERENCE_MODEL]
    c1, c2 = {}, {}
    for t in C.CHANNELS:
        g = G[G.target == t]
        gset = set(zip(g.pair_id, g.fold.astype(int)))
        for m in models:
            d = ref[(ref.model == m) & (ref.target == t)]
            c1[f"{m}/{t}"] = dict(n=int(len(d)), equal=bool(set(zip(d.pair_id, d.fold.astype(int))) == gset and len(d) == len(gset) == C.N_TEST))
            c2[f"{m}/{t}"] = float(np.abs(d.y.to_numpy(float) - truth.loc[d.pair_id, t].to_numpy(float)).max()) if len(d) else np.inf
    finite_fam = bool(np.isfinite(fam[["y", "yhat", "yhat_seed_sd", "yhat_rev"]].to_numpy(float)).all())
    finite_ref = bool(np.isfinite(ref[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all())
    c1_bad = sorted({k.split("/")[0] for k, v in c1.items() if not v["equal"]})
    c3_bad = sorted({m for m in collected if not np.isfinite(fam[fam.model == m][["y", "yhat", "yhat_seed_sd", "yhat_rev"]].to_numpy(float)).all()
                     or not np.isfinite(ref[ref.model == m][["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all()})
    for m in c1_bad + c3_bad:                                                  # an arm failing C-1 / C-3 stops (spec 9-1)
        if m != C.REFERENCE_MODEL and m in collected:
            stopped[m] = stopped.get(m, []) + [f"C-1/C-3 failed ({m})"]
    gates = {"C-1": dict(per_model=c1, failed_models=c1_bad, ok=not c1_bad),
             "C-2": dict(per_model=c2, tol=TOL, ok=all(v <= TOL for v in c2.values())),
             "C-3": dict(n_units=len(rows), finite_fam=finite_fam, finite_ref=finite_ref, failed_models=c3_bad, ok=not c3_bad)}
    final_models = [m for m in models if m not in c1_bad and m not in c3_bad]
    final_arms = [a for a in collected if a in final_models]
    fam = fam[fam.model.isin(final_arms)].reset_index(drop=True)
    ref = ref[ref.model.isin(final_models)].reset_index(drop=True)
    rows = [r for r in rows if r["arm"] in final_arms]
    U = pd.DataFrame(rows)
    C.C_DIR.mkdir(parents=True, exist_ok=True)
    C.write_atomic(C_FAM, lambda p: fam.to_parquet(p, index=False))
    C.write_atomic(C.RES / "C_ref.parquet", lambda p: ref.to_parquet(p, index=False))
    C.write_atomic(C.RES / "C_units.csv", U.to_csv(index=False))
    index = dict(path=str(C_FAM), sha256=C.sha256(C_FAM), n_rows=int(len(fam)), n_pairs=int(fam[["a_rxn", "b_rxn", "fold"]].drop_duplicates().shape[0]),
                 n_pairs_per_model={m: int(len(fam[(fam.model == m) & (fam.target == "barrier")])) for m in final_arms}, models=final_arms,
                 columns=POOL_COLUMNS, note="kept in scratch, too large for git (DECISIONS DEC-5)")
    C.write_json(C.RES / "C_fam_index.json", index)
    bad = [g for g, v in gates.items() if not v["ok"]]
    stop = not gates["C-2"]["ok"] or "B0" not in final_arms
    rep = dict(spec="docs/specs/ABL3.md 9-1", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), arms_requested=arms, arms=final_arms, models=final_models, stopped_arms=stopped, n_units=len(rows),
               chosen={r["name"]: dict(cell=r["cell"], best_epoch=int(r["best_epoch"])) for r in rows}, unit_gates=gates_by_unit,
               gpus=sorted(U.gpu.unique().tolist()) if len(U) else [], gates=gates, c_fam=index,
               outputs={str(C.RES / n): C.sha256(C.RES / n) for n in ("C_ref.parquet", "C_units.csv", "C_fam_index.json")},
               all_pass=not bad and not stopped, failed=bad, stop=stop)
    C.write_json(C.RES / "C_report.json", rep)
    print(json.dumps(dict(all_pass=rep["all_pass"], failed=bad, stop=stop, arms=final_arms, stopped=stopped, n_units=len(rows), gpus=rep["gpus"],
                          n_fam_rows=int(len(fam)), n_ref_rows=int(len(ref)), **{g: v["ok"] for g, v in gates.items()}), indent=1))
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
