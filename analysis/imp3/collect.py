#!/usr/bin/env python3
"""IMP3 Phase C (docs/specs/IMP3.md 9-1): the test predictions of every arm in one table.

    python analysis/imp3/collect.py [--arms AP,EQ,LC]    env_d1fu2 (analysis/imp3/jobs/run.slurm, repository root), CPU

Models: GNN3 (the GNN3R2 CV predictions), AP, EQ, LC25_r0 .. LC75_r2; each = its 5 fold units concatenated (8,175 test
pairs). An arm whose units are missing -> exit 2 (resubmit training); an arm with a unit that recorded a failed gate
-> exit 3 (stop that arm, rerun with --arms without it, spec 12-5). Gates C-1 (pair set and fold = GNN3's), C-2 (y =
gnn3.metrics.channel_truth, 1e-9), C-3 (no NaN) -> results/C_report.json. Also results/C_predictions.parquet and
results/C_units.csv (one row per unit: chosen cell, epochs, parameters, seconds per epoch, wall time, gates).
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
import im_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import metrics as M  # noqa: E402

TOL = 1e-9
COLS = ["pair_id", "ref_kind", "pos", "fold", "arm", "model", "target", "y", "yhat", "yhat_seed_sd"]


def gnn3_evaluate():
    spec = importlib.util.spec_from_file_location("gnn3_evaluate", C.GNN3_PACKAGE / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit_files(name: str) -> dict:
    return dict(json=C.UNITS / f"{name}.json", parquet=C.UNITS / f"{name}.parquet", gates=C.UNITS / f"{name}.gates.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(C.ARMS))
    args = parser.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in C.ARMS for a in arms):
        raise SystemExit(f"unknown arm in {arms}")
    t0 = time.time()
    names = {a: C.unit_names(a) for a in arms}
    missing = [n for a in arms for n in names[a] if not all(p.is_file() for p in unit_files(n).values())]
    if missing:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["C-3"], arms=arms, n_missing=len(missing),
                                                   missing=missing[:60], note="units missing: resubmit training"))
        print(f"{len(missing)} units missing (exit 2): {missing[:10]}")
        return 2
    gates_by_unit, rows = {}, []
    for a in arms:
        for n in names[a]:
            g = C.read_json(unit_files(n)["gates"])
            rec = C.read_json(unit_files(n)["json"])
            gates_by_unit[n] = dict(ok=g["ok"], arm=a, gates={k: dict(ok=v.get("ok"), **{kk: vv for kk, vv in v.items()
                                                                                       if kk in ("max_abs_yhat", "max_abs", "m1_max",
                                                                                                 "max_change_kcal", "verdict", "n",
                                                                                                 "cells", "chosen", "error")})
                                                            for k, v in g["gates"].items() if isinstance(v, dict)})
            rows.append(dict(g["summary"], n_parameters_json=json.dumps(rec["n_parameters"]),
                             seconds_per_epoch_json=json.dumps(rec["seconds_per_epoch"])))
    bad_arms = sorted({v["arm"] for v in gates_by_unit.values() if not v["ok"]})
    if bad_arms:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["unit gates"], arms=arms, stopped_arms=bad_arms,
                                                   unit_gates=gates_by_unit, note="an arm recorded a failed gate: rerun "
                                                   "collect.py --arms without it (spec 12-5)"))
        print(f"STOP: arms with a failed unit gate: {bad_arms}")
        return 3
    E = gnn3_evaluate()
    truth, _ = M.channel_truth(C.PAIRS)
    G = E.read_predictions(C.GNN3_CV, False)
    frames = []
    for a in arms:
        for n in names[a]:
            frames.append(pd.read_parquet(unit_files(n)["parquet"])[COLS])
    Cp = pd.concat(frames, ignore_index=True)
    Cp["pair_id"] = Cp.pair_id.astype(str)
    models = [m for a in arms for m in C.models_of(a)]
    c1, c2 = {}, {}
    for t in C.CHANNELS:
        g = G[G.target == t]
        gset = set(zip(g.pair_id, g.fold.astype(int)))
        for m in models:
            d = Cp[(Cp.model == m) & (Cp.target == t)]
            c1[f"{m}/{t}"] = dict(n=int(len(d)), equal=bool(set(zip(d.pair_id, d.fold.astype(int))) == gset
                                                         and len(d) == len(gset) == C.N_TEST))
            c2[f"{m}/{t}"] = float(np.abs(d.y.to_numpy(float) - truth.loc[d.pair_id, t].to_numpy(float)).max()) if len(d) else np.inf
    gates = {"C-1": dict(per_model=c1, ok=all(v["equal"] for v in c1.values())),
             "C-2": dict(per_model=c2, tol=TOL, ok=all(v <= TOL for v in c2.values())),
             "C-3": dict(n_units=len(gates_by_unit), unit_gates_ok=True,
                         finite=bool(np.isfinite(Cp[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all()),
                         ok=bool(np.isfinite(Cp[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all()))}
    U = pd.DataFrame(rows)
    C.write_atomic(C.RES / "C_predictions.parquet", lambda p: Cp.to_parquet(p, index=False))
    C.write_atomic(C.RES / "C_units.csv", U.to_csv(index=False))
    bad = [g for g, v in gates.items() if not v["ok"]]
    rep = dict(spec="docs/specs/IMP3.md 9-1", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), arms=arms, models=models, n_units=len(rows),
               chosen={r["name"]: dict(cell=r["cell"], best_epoch=int(r["best_epoch"])) for r in rows}, unit_gates=gates_by_unit,
               gpus=sorted(U.gpu.unique().tolist()), gates=gates,
               outputs={str(C.RES / n): C.sha256(C.RES / n) for n in ("C_predictions.parquet", "C_units.csv")},
               all_pass=not bad, failed=bad)
    C.write_json(C.RES / "C_report.json", rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, arms=arms, n_units=len(rows), gpus=rep["gpus"],
                          **{g: v["ok"] for g, v in gates.items()}), indent=1))
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
