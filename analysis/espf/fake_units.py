#!/usr/bin/env python3
"""ESPF dry run of Phase C / E / F / W before pre-registration (DECISIONS): fake ESPF units (100 main + 20 S-1 + 40 S-2) and a
fake Phase R table from the fam_test tables plus seeded per-reaction noise, written under $EF/smoke. Then collect.py /
compare.py / figures.py / report.py run with ESPF_UNITS=$EF/smoke/fake_units, ESPF_R=$EF/smoke/R_fake, ESPF_RESULTS=$EF/smoke/results,
ESPF_C=$EF/smoke/C. Nothing here enters any result or decision.

    python analysis/espf/fake_units.py        env_espley (jobs/prep_chain.slurm), CPU
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ef_common as C  # noqa: E402

SM = C.EF / "smoke"
UNITS_OUT, R_OUT, RES_OUT = SM / "fake_units", SM / "R_fake", SM / "results"
NOISE = {"Ridge": 0.9, "KRR": 0.75, "SVR": 0.7, "NN2": 0.8, "NN4": 0.78}


def per_reaction_noise(test, rng, scale):
    """noise differenced from per-reaction scores: exactly antisymmetric and transitive."""
    reactions = np.unique(np.r_[test.a_rxn.to_numpy(int), test.b_rxn.to_numpy(int)])
    score = pd.Series(rng.normal(0.0, scale / np.sqrt(2), size=len(reactions)), index=reactions)
    return score.loc[test.a_rxn.to_numpy(int)].to_numpy() - score.loc[test.b_rxn.to_numpy(int)].to_numpy()


def fake_unit(group, model, target, k, rng):
    name = f"{ {'main': 'EB', 's1': 'S1', 's2': 'S2'}[group] }-{model}__{target}__f{k}"
    test = pd.read_parquet(C.pool_path("test", k))
    scale = NOISE[model] * {"main": 1.0, "s1": 1.1, "s2": 0.95}[group]
    seeds = {}
    if model.startswith("NN"):
        for s in C.NN_FINAL_SEEDS:
            seeds[f"yhat_s{s}"] = test[target].to_numpy(float) + per_reaction_noise(test, rng, scale)
        yhat = np.mean(list(seeds.values()), axis=0)
    else:
        yhat = test[target].to_numpy(float) + per_reaction_noise(test, rng, scale)
    pred = pd.DataFrame(dict(a_rxn=test.a_rxn.to_numpy(int), b_rxn=test.b_rxn.to_numpy(int), fold=k, arm=name.split("-")[0], model=model, target=target,
                             y=test[target].to_numpy(float), yhat=yhat, core=test.core.to_numpy(str), ref_pair_id=test.ref_pair_id.fillna("").to_numpy(str),
                             ref_sign=test.ref_sign.to_numpy(float), in_P_main=test.in_P_main.to_numpy(bool), **seeds))
    C.write_atomic(UNITS_OUT / f"{name}.parquet", lambda p: pred.to_parquet(p, index=False))
    inner = [float(scale * 0.8 + 0.02 * j + 0.01 * k) for j in range(C.N_INNER)]
    rec = dict(arm="EB", group=group, model=model, target=target, fold=k, name=name, fingerprint="fake", best_params={"alpha": 1.0} if model == "Ridge" else
               ({"alpha": 0.01, "gamma_delta": 0.01, "gamma_xbar": 0.001} if model == "KRR" else {"C": 10, "epsilon": 0.1, "gamma_delta": 0.01, "gamma_xbar": 0.001}),
               inner_cv_mae=float(np.mean(inner)) if group == "main" else None, inner_fold_mae=inner if group == "main" else None,
               antisym=dict(max_sum=0.0, max_zero=0.0, n=200), scale=dict(n_dropped_delta=0, n_dropped_xbar=0, s_y=1.0), m_train_rows=6800 if group != "s2" else 13600,
               n_cells=8, edge_hits={}, train_mae=0.3, test_mae_P_main=float(np.mean(np.abs(yhat - pred.y)[pred.in_P_main])), test_mae_T_fam=float(np.mean(np.abs(yhat - pred.y))),
               seconds=100.0 + 10 * k, host="fake", versions={}, code="fake", gate_A2_finite=True, gate_A3_leak=True, gate_A4_M1=True, gate_A5_seeds=True, gate_A6_sample=True)
    C.write_json(UNITS_OUT / f"{name}.json", rec)


def fake_r(rng):
    frames = []
    for k in range(C.N_FOLDS):
        test = pd.read_parquet(C.pool_path("test", k))
        for n in C.R_MODELS:
            model = n.split("-")[1]
            for t in C.CHANNELS:
                yhat = test[t].to_numpy(float) + per_reaction_noise(test, rng, NOISE[model] * (1.15 if n.startswith("EB") else 1.05))
                frames.append(pd.DataFrame(dict(a_rxn=test.a_rxn.to_numpy(int), b_rxn=test.b_rxn.to_numpy(int), fold=k, model=n, target=t,
                                                y=test[t].to_numpy(float), yhat=yhat, yhat_seed_sd=0.0)))
    all_ = pd.concat(frames, ignore_index=True)
    sel = pd.read_csv(C.ESPB_C_SELECTION)
    chosen = sel[sel.chosen].set_index("target").candidate.to_dict()
    ref_rows = pd.concat([all_[(all_.target == t) & (all_.model == chosen[t])] for t in C.CHANNELS], ignore_index=True).assign(model=C.ESPB_REF)
    out = pd.concat([all_, ref_rows], ignore_index=True)
    C.write_atomic(R_OUT / "espb_tfam.parquet", lambda p: out.to_parquet(p, index=False))
    C.write_json(RES_OUT / "R_report.json", dict(all_pass=True, failed=[], espb_ref=chosen, fake=True, written=time.strftime("%Y-%m-%d %H:%M:%S")))


def main() -> int:
    rng = np.random.default_rng(1)
    for d in (UNITS_OUT, R_OUT, RES_OUT):
        d.mkdir(parents=True, exist_ok=True)
    for m in C.MODELS:
        for t in C.CHANNELS:
            for k in range(C.N_FOLDS):
                fake_unit("main", m, t, k, rng)
    for t in C.CHANNELS:
        for k in range(C.N_FOLDS):
            fake_unit("s1", "Ridge", t, k, rng)
            for m in C.S2_MODELS:
                fake_unit("s2", m, t, k, rng)
    fake_r(rng)
    print(json.dumps(dict(units=len(list(UNITS_OUT.glob("*.parquet"))), r=str(R_OUT / "espb_tfam.parquet"), results=str(RES_OUT))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
