#!/usr/bin/env python3
"""ABL3 Phase X (docs/specs/ABL3.md 8): antisymmetry and transitivity violations of every arm on the test reactions.

    python analysis/abl3/consistency.py [--arms B0,...]      env_d1fu2 (analysis/abl3/jobs/run.slurm, repository root), CPU

The values come from what every unit stored for the mean of its 5 final networks (DECISIONS DEC-4): yhat = f(a, b) and
yhat_rev = f(b, a) for every pair of the fold's test pool (the unit parquet), self_mean.npy = f(a, a) for every test reaction
(all computed with predict_pairs_fast, U-7). Nothing is re-predicted.
  X-1  |f(a,b) + f(b,a)| over every test pool pair and |f(a,a)| per test reaction: mean, 95th percentile, max (kcal/mol)
  X-2  v = |f(x,z) - f(x,y) - f(y,z)| for same-family test reactions x < y < z, X_TRIPLETS random triplets per fold
       (seed X_SEED + k; all of them when fewer): mean, 95th percentile
Per unit -> $AB/X/<name>.json; per arm (folds pooled) -> results/X_report.json. X-1 must be <= 1e-4 for every arm but
PLAIN / PLAINFLIP and X-2 <= 1e-4 for DIFF: a violation is an implementation error (exit 3, spec 11). Units missing -> exit 2;
an arm with a failed unit gate is skipped (its training stopped).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_common as C  # noqa: E402

PERCENTILE = 95


def unit_files(name: str) -> dict:
    return dict(json=C.UNITS / f"{name}.json", parquet=C.UNITS / f"{name}.parquet", gates=C.UNITS / f"{name}.gates.json",
                self_mean=C.UNITS / name / "self_mean.npy", self_rows=C.UNITS / name / "self_rows.json")


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, float)
    if len(values) == 0:
        return dict(n=0, mean=None, p95=None, max=None)
    return dict(n=int(len(values)), mean=float(values.mean()), p95=float(np.percentile(values, PERCENTILE)), max=float(values.max()))


def triplets_of(fold: int, test_reactions: np.ndarray, families: pd.DataFrame) -> np.ndarray:
    """Same-family test triplets x < y < z, all of them when fewer than X_TRIPLETS, else a random X_TRIPLETS (seed X_SEED + k). [n, 3]"""
    present = set(int(r) for r in test_reactions)
    out = set()
    for _, members in families.groupby("family", sort=True).rxn_id:
        reactions = sorted(int(r) for r in members if int(r) in present)
        out.update(combinations(reactions, 3))
    all_triplets = np.array(sorted(out), dtype=int).reshape(-1, 3)
    if len(all_triplets) <= C.X_TRIPLETS:
        return all_triplets
    rng = np.random.default_rng(C.X_SEED + fold)
    chosen = np.sort(rng.choice(len(all_triplets), size=C.X_TRIPLETS, replace=False))
    return all_triplets[chosen]


def unit_consistency(name: str, fold: int, families: pd.DataFrame) -> dict:
    files = unit_files(name)
    frame = pd.read_parquet(files["parquet"])
    self_mean = np.load(files["self_mean"])                                       # [n_test_reactions, 4]
    self_rows = C.read_json(files["self_rows"])
    rxn_ids = np.asarray(self_rows["rxn_id"], dtype=int)
    per_target, arrays, wide = {}, {}, {}
    for j, target in enumerate(C.CHANNELS):
        part = frame[frame.target == target]
        anti = np.abs(part.yhat.to_numpy(float) + part.yhat_rev.to_numpy(float))
        self_value = np.abs(self_mean[:, j])
        wide[target] = pd.Series(part.yhat.to_numpy(float), index=pd.MultiIndex.from_arrays([part.a_rxn.to_numpy(int), part.b_rxn.to_numpy(int)]))
        per_target[target] = dict(anti=stats(anti), self=stats(self_value))
        arrays[target] = dict(anti=anti, self=self_value)
    test_reactions = np.unique(np.r_[frame.a_rxn.to_numpy(int), frame.b_rxn.to_numpy(int)])
    if not np.array_equal(np.sort(rxn_ids), test_reactions):
        raise SystemExit(f"STOP: {name}: self_rows.json reactions differ from the test pool's reactions")
    triplets = triplets_of(fold, test_reactions, families)
    x, y, z = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    for target in C.CHANNELS:
        series = wide[target]
        f_xz = series.loc[list(zip(x, z))].to_numpy(float)
        f_xy = series.loc[list(zip(x, y))].to_numpy(float)
        f_yz = series.loc[list(zip(y, z))].to_numpy(float)
        violation = np.abs(f_xz - f_xy - f_yz)
        per_target[target]["trans"] = stats(violation)
        arrays[target]["trans"] = violation
    pooled = {key: stats(np.concatenate([arrays[t][key] for t in C.CHANNELS])) for key in ("anti", "self", "trans")}
    record = dict(unit=name, fold=fold, n_pairs=int(len(wide[C.CHANNELS[0]])), n_test_reactions=int(len(test_reactions)),
                  n_triplets=int(len(triplets)), triplet_seed=C.X_SEED + fold, per_target=per_target, pooled=pooled, arrays=arrays)
    return record


def pooled_over_folds(records: list[dict]) -> tuple[dict, dict]:
    """(per target, all targets) statistics over the folds' arrays."""
    keys = ("anti", "self", "trans")
    per_target = {t: {key: stats(np.concatenate([r["arrays"][t][key] for r in records])) for key in keys} for t in C.CHANNELS}
    overall = {key: stats(np.concatenate([r["arrays"][t][key] for r in records for t in C.CHANNELS])) for key in keys}
    return per_target, overall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(C.ARMS))
    args = parser.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in C.ARMS for a in arms):
        raise SystemExit(f"unknown arm in {arms}")
    t0 = time.time()
    names = {a: C.unit_names(a) for a in arms}
    missing = [n for a in arms for n in names[a] if not unit_files(n)["gates"].is_file()]          # = collect.py's test
    if missing:
        C.write_json(C.X_REPORT, dict(all_pass=False, failed=["units missing"], arms={}, arms_requested=arms, n_missing=len(missing),
                                      missing=missing[:60], note="units missing: training not finished (exit 2)"))
        print(f"{len(missing)} units missing (exit 2): {missing[:10]}")
        return 2
    families = pd.read_parquet(C.FAMILIES)
    C.X_DIR.mkdir(parents=True, exist_ok=True)
    report, skipped, violations = {}, {}, []
    for arm in arms:
        gates = {n: C.read_json(unit_files(n)["gates"]) for n in names[arm]}
        bad = [n for n, g in gates.items() if not g.get("ok")]
        incomplete = [n for n in names[arm] if not all(p.is_file() for k, p in unit_files(n).items() if k != "gates")]
        if bad or incomplete:
            skipped[arm] = dict(failed_units=bad, incomplete_units=incomplete, note="training stopped (unit gate failed) or unit incomplete")
            continue
        folds = []
        for k, n in enumerate(names[arm]):
            record = unit_consistency(n, k, families)
            C.write_json(C.X_DIR / f"{n}.json", dict({k_: v for k_, v in record.items() if k_ != "arrays"}, written=time.strftime("%Y-%m-%d %H:%M:%S")))
            folds.append(record)
        per_target, overall = pooled_over_folds(folds)
        expect_zero = dict(x1=C.ARM_CONFIG[arm]["inner"] != "plain", x2=C.ARM_CONFIG[arm]["inner"] == "diff")
        x1 = dict(anti=overall["anti"], self=overall["self"])
        x2 = overall["trans"]
        x1_ok = (not expect_zero["x1"]) or (max(x1["anti"]["max"], x1["self"]["max"]) <= C.X_ZERO_TOL)
        x2_ok = (not expect_zero["x2"]) or (x2["max"] <= C.X_ZERO_TOL)
        if not (x1_ok and x2_ok):
            violations.append(arm)
        report[arm] = dict(group=C.ARM_CONFIG[arm]["group"], changed=C.ARM_CONFIG[arm]["changed"], expect_zero=expect_zero, x1=x1, x2=x2,
                           x1_ok=bool(x1_ok), x2_ok=bool(x2_ok), per_target=per_target,
                           n_pairs=int(sum(f["n_pairs"] for f in folds)), n_test_reactions=int(sum(f["n_test_reactions"] for f in folds)),
                           n_triplets=int(sum(f["n_triplets"] for f in folds)),
                           folds=[dict(unit=f["unit"], n_pairs=f["n_pairs"], n_test_reactions=f["n_test_reactions"], n_triplets=f["n_triplets"],
                                       pooled=f["pooled"], per_target=f["per_target"]) for f in folds])
        print(f"  {arm}: X-1 anti mean {x1['anti']['mean']:.3e} max {x1['anti']['max']:.3e} self max {x1['self']['max']:.3e} "
              f"| X-2 mean {x2['mean']:.3e} p95 {x2['p95']:.3e} max {x2['max']:.3e} | zero ok {x1_ok} {x2_ok}", flush=True)
    out = dict(spec="docs/specs/ABL3.md 8", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), source="stored ensemble predictions of every unit (yhat, yhat_rev, self_mean)",
               definitions=dict(x1="|f(a,b) + f(b,a)| over every test pool pair, |f(a,a)| per test reaction: mean, p95, max (kcal/mol)",
                                x2=f"|f(x,z) - f(x,y) - f(y,z)| on {C.X_TRIPLETS} random same-family test triplets per fold (seed {C.X_SEED} + k)",
                                zero_tol=C.X_ZERO_TOL),
               arms=report, arms_requested=arms, skipped=skipped, implementation_errors=violations, b0_present="B0" in report,
               all_pass=not violations and "B0" in report, failed=(["X zero"] if violations else []) + ([] if "B0" in report else ["B0"]))
    C.write_json(C.X_REPORT, out)
    print(json.dumps(dict(all_pass=out["all_pass"], implementation_errors=violations, skipped=list(skipped), arms=list(report)), indent=1))
    if "B0" not in report:
        return 3
    return 3 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
