#!/usr/bin/env python3
"""ABL3 dry run of Phase X / C / E / F / R before pre-registration (DECISIONS DEC-12): fake units from the fam_test tables plus
seeded noise, written to $AB/smoke/fake_units. Then consistency.py / collect.py / compare.py / figures.py / report.py run with
ABL3_UNITS=$AB/smoke/fake_units, ABL3_RESULTS=$AB/smoke/results, ABL3_X=$AB/smoke/X, ABL3_C=$AB/smoke/C. Nothing here enters
any result or decision.

    python analysis/abl3/fake_units.py        env_d1fu2 (analysis/abl3/jobs/run.slurm, repository root), CPU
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
import ab_common as C  # noqa: E402

from ab_training import POOL_COLUMNS  # noqa: E402
from train_unit import unit_summary  # noqa: E402

OUT = C.AB / "smoke" / "fake_units"
NOISE = {"B0": 0.5, "B0S": 0.5, "G": 0.9, "A0G": 0.7, "A": 0.55, "NOFLIP": 0.52, "PLAIN": 0.6, "PLAINFLIP": 0.55, "DIFF": 0.56, "REF": 0.5, "Y4": 0.51, "Y3": 0.53}


def fake_unit(arm: str, fold: int, rng: np.random.Generator) -> None:
    name = C.unit_name(arm, fold)
    test = pd.read_parquet(C.pool_path("test", fold))
    cfg = C.ARM_CONFIG[arm]
    cells = C.grid_of(arm)
    noise = NOISE[arm]
    frames = []
    # per-REACTION perturbation differenced into the pair: exactly antisymmetric and transitive (X-1 / X-2 of the dry run
    # must be 0 for the non-plain arms and for DIFF); PLAIN arms get extra per-pair noise and a non-antisymmetric reverse
    reactions = np.unique(np.r_[test.a_rxn.to_numpy(int), test.b_rxn.to_numpy(int)])
    score = pd.DataFrame(rng.normal(0.0, noise / np.sqrt(2), size=(len(reactions), 3)), index=reactions)
    a_rxn, b_rxn = test.a_rxn.to_numpy(int), test.b_rxn.to_numpy(int)
    yhat3 = test[["strain", "inter", "solv"]].to_numpy(float) + score.loc[a_rxn].to_numpy() - score.loc[b_rxn].to_numpy()
    if cfg["inner"] == "plain":
        yhat3 = yhat3 + rng.normal(0.0, 0.3, size=yhat3.shape)
    yhat = np.c_[yhat3, yhat3.sum(1) if cfg["sum"] else test.barrier.to_numpy(float) + rng.normal(0.0, noise, size=len(test))]
    rev = -yhat + (rng.normal(0.0, 0.3, size=yhat.shape) if cfg["inner"] == "plain" else 0.0)
    for j, t in enumerate(C.CHANNELS):
        frames.append(pd.DataFrame(dict(a_rxn=test.a_rxn.to_numpy(int), b_rxn=test.b_rxn.to_numpy(int), fold=fold, arm=arm, model=arm, target=t,
                                        y=test[t].to_numpy(float), yhat=yhat[:, j], yhat_seed_sd=np.abs(rng.normal(0.0, 0.1, size=len(test))),
                                        yhat_rev=rev[:, j], core=test.core.to_numpy(str), ref_pair_id=test.ref_pair_id.fillna("").to_numpy(str),
                                        ref_sign=test.ref_sign.to_numpy(float), in_P_main=test.in_P_main.to_numpy(bool))))
    frame = pd.concat(frames, ignore_index=True)[POOL_COLUMNS]
    C.write_atomic(OUT / f"{name}.parquet", lambda p: frame.to_parquet(p, index=False))
    reactions = np.unique(np.r_[test.a_rxn.to_numpy(int), test.b_rxn.to_numpy(int)])
    unit_dir = OUT / name
    unit_dir.mkdir(parents=True, exist_ok=True)
    self_mean = np.zeros((len(reactions), 4)) if cfg["inner"] != "plain" else rng.normal(0.0, 0.2, size=(len(reactions), 4))
    np.save(unit_dir / "self_mean.npy", self_mean)
    C.write_json(unit_dir / "self_rows.json", dict(reaction_rows=list(range(len(reactions))), rxn_id=reactions.tolist()))
    keys = [json.dumps(c, sort_keys=True) for c in cells]
    params = {k: 60000 + 40000 * i for i, k in enumerate(keys)}
    secs = {k: 3.0 + i for i, k in enumerate(keys)}
    cell = cells[min(2, len(cells) - 1)]
    record = dict(name=name, arm=arm, model=arm, settings=dict(fold=fold, code="fake", pairs=cfg["pairs"]), chosen=dict(cell=cell, best_epoch=20 + fold),
                  n_parameters=params, seconds_per_epoch=secs, seconds_per_epoch_final=4.5, n_extra_pairs=dict(tune=0, final=0),
                  n_pool=dict(tune=160000, final=220000), n_validation_pool=50000, n_test_pool=int(len(test)),
                  fit_seconds=3600.0 + 100 * fold, wall_seconds=3700.0 + 100 * fold, cached_fits=0, n_train=6500, n_train_reactions=6700,
                  n_test=1600, environment=dict(gpu="FAKE GPU"), host=socket.gethostname(), slurm_job="fake", tune=[], final=[])
    gates = {"FAKE": dict(gate="FAKE", ok=True, m1_max=0.0, max_abs=0.0)}
    C.write_json(OUT / f"{name}.json", record)
    C.write_json(OUT / f"{name}.gates.json", dict(unit=name, arm=arm, model=arm, ok=True, gates=gates, summary=unit_summary(record, gates),
                                                  written=time.strftime("%Y-%m-%d %H:%M:%S")))


def main() -> int:
    rng = np.random.default_rng(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in C.ARMS:
        for k in range(C.N_FOLDS):
            fake_unit(arm, k, rng)
    print(f"fake units -> {OUT}: {len(list(OUT.glob('*.parquet')))} parquet files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
