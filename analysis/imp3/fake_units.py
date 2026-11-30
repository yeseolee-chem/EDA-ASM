#!/usr/bin/env python3
"""IMP3 dry run of Phase C / E / F / R before pre-registration (DECISIONS.md DEC-13): fake units from the GNN3R2 CV
predictions plus seeded noise, written to $IM/smoke/fake_units. Then collect.py / compare.py / figures.py / report.py run
with IMP3_UNITS=$IM/smoke/fake_units and IMP3_RESULTS=$IM/smoke/results. Nothing here enters any result or decision.

    python analysis/imp3/fake_units.py        env_d1fu2 (analysis/imp3/jobs/run.slurm, repository root), CPU
"""
from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402

from train_unit import unit_summary  # noqa: E402

OUT = C.IM / "smoke" / "fake_units"
CELLS = [dict(n_layers=4, width=64), dict(n_layers=4, width=128), dict(n_layers=6, width=64), dict(n_layers=6, width=128)]


def fake_unit(name, arm, model, fold, noise, rng):
    frame = pd.read_parquet(C.GNN3_CV / f"gnn3_fold{fold}.parquet").copy()
    frame["arm"], frame["model"] = arm, model
    frame["yhat"] = frame.yhat + rng.normal(0.0, noise, size=len(frame)) + 0.3 * noise * np.sign(frame.yhat) * (arm == "EQ")
    frame["yhat_seed_sd"] = frame.yhat_seed_sd * (1 + noise)
    frame["pair_id"] = frame.pair_id.astype(str)
    C.write_atomic(OUT / f"{name}.parquet", lambda p: frame.to_parquet(p, index=False))
    keys = [json.dumps(c, sort_keys=True) for c in CELLS]
    params = {k: 60000 + 40000 * i + (25000 if arm == "EQ" else 0) for i, k in enumerate(keys)}
    secs = {k: 3.0 + i + (2.0 if arm == "EQ" else 0) + (3.0 if arm == "AP" else 0) for i, k in enumerate(keys)}
    cell = CELLS[2]
    record = dict(name=name, arm=arm, model=model, settings=dict(fold=fold, code="fake"), chosen=dict(cell=cell, best_epoch=20 + fold),
                  n_parameters=params, seconds_per_epoch=secs, seconds_per_epoch_final=4.5, n_extra_pairs=dict(tune=80000 if arm == "AP" else 0,
                                                                                                                 final=140000 if arm == "AP" else 0),
                  fit_seconds=3600.0 + 100 * fold, wall_seconds=3700.0 + 100 * fold, cached_fits=0, n_train=6500, n_train_reactions=6700,
                  n_test=int(frame.pair_id.nunique()), environment=dict(gpu="FAKE GPU"), host=socket.gethostname(), slurm_job="fake",
                  tune=[], final=[])
    gates = {"FAKE": dict(gate="FAKE", ok=True, max_abs={"x": 0.0}, m1_max=0.0, max_change_kcal=0.0)}
    C.write_json(OUT / f"{name}.json", record)
    C.write_json(OUT / f"{name}.gates.json", dict(unit=name, arm=arm, model=model, ok=True, gates=gates,
                                                  summary=unit_summary(record, gates), written=time.strftime("%Y-%m-%d %H:%M:%S")))


def main() -> int:
    rng = np.random.default_rng(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for k in range(C.N_FOLDS):
        fake_unit(C.unit_name("AP", k), "AP", "AP", k, 0.25, rng)
        fake_unit(C.unit_name("EQ", k), "EQ", "EQ", k, 0.4, rng)
        for pp in C.LC_FRACS:
            for r in C.LC_REPS:
                fake_unit(C.unit_name("LC", k, C.lc_model(pp, r)), "LC", C.lc_model(pp, r), k, 0.8 * (100 / pp) ** 0.5 - 0.6, rng)
    print(f"fake units -> {OUT}: {len(list(OUT.glob('*.parquet')))} parquet files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
