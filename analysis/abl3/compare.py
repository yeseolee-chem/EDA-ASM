#!/usr/bin/env python3
"""ABL3 Phase E (docs/specs/ABL3.md 9-2 .. 9-4): evaluation with the GNN3R2 scoring code (gnn3.metrics).
Copied from analysis/imp3/compare.py (gnn3_evaluate, holm, check_e0, errors, paired, cost_table); the tables are ABL3's.

    python analysis/abl3/compare.py         env_d1fu2 (analysis/abl3/jobs/run.slurm, repository root), CPU

E-0: the GNN3R2 CV predictions re-scored with M.channel_truth / M.pair_sets / M.assemble / M.error_table reproduce
analysis/gnn3r2/results/eval/metrics.csv (<= 1e-12), else STOP (exit 3). Then (every comparison is against B0):
  E_primary.csv    arm x target on P_main (all positions): MAE(B0), MAE(arm), d = MAE(arm) - MAE(B0) with core-bootstrap 95 % CI
                   and two-sided p (gnn3.metrics.bootstrap_mae_difference: 2,000 resamples, seed 20261019), the relative
                   difference r = d / MAE(B0) with its CI from the same resamples, Holm per arm over the 4 targets, the
                   registered target verdict (B0가 낫다 / arm이 낫다 / 차이 없음) and arm verdict (동등 / B0가 필요); the B0S
                   seed-wobble flag (판정 보류)
  E_secondary.csv  T_fam (every pool pair), test_all (all, para), P_main para, positions, series, anchor pairs vs B0 (Holm within
                   each group of 4 targets, direction for description only); GNN3R2 vs B0 (no verdict); zero predictor; shrinkage
                   slope
  E_metrics.csv, E_rank.csv, E_breakdown.csv, E_cost.csv, E_consistency.csv (X-1 / X-2 from results/X_report.json)
Writes results/E_report.json. Exit 0 pass, 3 = STOP (E-0 or B0 missing).
"""
from __future__ import annotations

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

E0_TOL = 1e-12
KEYS = ["model", "eval_set", "target", "pos"]
POSITIONS = ["p", "m", "o", "direct"]
SERIES = ["R1", "R2"]
B0_BETTER, ARM_BETTER, SAME = "B0가 낫다", "arm이 낫다", "차이 없음"
EQUIVALENT, NEEDS_B0, HOLD = "동등", "B0가 필요", "판정 보류"
BASE = "B0"


def gnn3_evaluate():
    spec = importlib.util.spec_from_file_location("gnn3_evaluate", C.GNN3_PACKAGE / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def holm(p):
    """Holm-adjusted p values (step-down, monotone, capped at 1)"""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def check_e0(E, truth, attrs, sets):
    pred = E.read_predictions(C.GNN3_CV, False)
    long = M.assemble({"GNN3": pred}, truth, attrs, sets)
    ids = sorted(long.pair_id.unique())
    mine = M.error_table(long, ids, ["GNN3"])
    ref = pd.read_csv(C.GNN3_METRICS)
    mm = mine.merge(ref, on=KEYS, how="outer", suffixes=("", "_ref"), indicator=True)
    num = [c for c in ref.columns if c not in KEYS and pd.api.types.is_numeric_dtype(ref[c])]
    diffs = {}
    for c in num:
        a, b = mm[c].to_numpy(float), mm[f"{c}_ref"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(a - b))
        diffs[c] = float(np.nanmax(np.where(np.isnan(d), np.inf, d))) if len(d) else 0.0
    ok = bool((mm._merge == "both").all() and len(mine) == len(ref) and max(diffs.values()) <= E0_TOL)
    return dict(n_rows=int(len(mine)), n_ref=int(len(ref)), unmatched=int((mm._merge != "both").sum()), max_abs=diffs, tol=E0_TOL, ok=ok), pred


def bootstrap_relative(errors_x, errors_b, cores):
    """M.bootstrap_mae_difference's arithmetic, step by step, plus the relative difference r = d / MAE(b) with its interval
    from the same resamples (9-2). The absolute results must equal M's exactly (asserted; DECISIONS DEC-17)."""
    abs_x, abs_b = np.abs(errors_x), np.abs(errors_b)
    unique_cores, core_index = np.unique(cores, return_inverse=True)
    sum_x, sum_b, count = np.bincount(core_index, abs_x), np.bincount(core_index, abs_b), np.bincount(core_index)
    rng = np.random.default_rng(C.BOOT_SEED)
    n_cores = len(unique_cores)
    weights = np.stack([np.bincount(rng.integers(0, n_cores, n_cores), minlength=n_cores) for _ in range(C.BOOT_N)])
    n_resampled = weights @ count
    mae_x, mae_b = (weights @ sum_x) / n_resampled, (weights @ sum_b) / n_resampled
    resampled = (weights @ sum_x) / n_resampled - (weights @ sum_b) / n_resampled
    difference = abs_x.mean() - abs_b.mean()
    lower, upper = np.percentile(resampled, [2.5, 97.5])
    p_value = min(1.0, 2 * min((1 + (resampled <= 0).sum()) / (C.BOOT_N + 1), (1 + (resampled >= 0).sum()) / (C.BOOT_N + 1)))
    reference = M.bootstrap_mae_difference(errors_x, errors_b, cores, C.BOOT_N, C.BOOT_SEED)
    mine = (float(difference), float(lower), float(upper), float(p_value))
    if mine != reference:
        raise SystemExit(f"STOP: bootstrap_relative differs from gnn3.metrics.bootstrap_mae_difference: {mine} vs {reference}")
    ratio = (mae_x - mae_b) / mae_b
    r_lower, r_upper = np.percentile(ratio, [2.5, 97.5])
    return dict(d=mine[0], ci_lo=mine[1], ci_hi=mine[2], p=mine[3], r=float(difference / abs_b.mean()), r_lo=float(r_lower), r_hi=float(r_upper))


def errors(long, model, set_name, target, sub=None):
    """(pair_id-sorted frame of one model / set / target) for paired comparisons"""
    f = long[(long.model == model) & (long.target == target)]
    f = f[M.set_mask(f, set_name)]
    if sub is not None:
        col, val = sub
        f = f[f[col] == val]
    return f.sort_values("pair_id", kind="mergesort")


def paired(long, mx, mb, set_name, target, sub=None):
    fx, fb = errors(long, mx, set_name, target, sub), errors(long, mb, set_name, target, sub)
    if list(fx.pair_id) != list(fb.pair_id):
        raise SystemExit(f"STOP: {mx} / {mb} {set_name} {target} {sub}: pair lists differ")
    ex, eb = (fx.yhat - fx.y).to_numpy(float), (fb.yhat - fb.y).to_numpy(float)
    return dict(n=int(len(fx)), n_cores=int(fx.core.nunique()), mae_model=float(np.abs(ex).mean()), mae_versus=float(np.abs(eb).mean()),
                **bootstrap_relative(ex, eb, fx.core.to_numpy()))


def paired_fam(fam, mx, mb, target):
    """T_fam (9-4): every pool pair of the fold tables, errors of mx against mb, core bootstrap."""
    keys = ["fold", "a_rxn", "b_rxn"]
    fx = fam[(fam.model == mx) & (fam.target == target)].sort_values(keys, kind="mergesort")
    fb = fam[(fam.model == mb) & (fam.target == target)].sort_values(keys, kind="mergesort")
    if not np.array_equal(fx[keys].to_numpy(), fb[keys].to_numpy()):
        raise SystemExit(f"STOP: {mx} / {mb} T_fam {target}: pair lists differ")
    ex, eb = (fx.yhat - fx.y).to_numpy(float), (fb.yhat - fb.y).to_numpy(float)
    return dict(n=int(len(fx)), n_cores=int(fx.core.nunique()), mae_model=float(np.abs(ex).mean()), mae_versus=float(np.abs(eb).mean()),
                **bootstrap_relative(ex, eb, fx.core.to_numpy()))


def add_holm(rows, scope):
    ps = [r["p"] for r in rows]
    for r, a in zip(rows, holm(ps)):
        r.update(p_holm=float(a), holm_scope=scope)
    return rows


def target_verdict(d, p_holm):
    if p_holm < 0.05:
        return B0_BETTER if d > 0 else ARM_BETTER
    return SAME


def arm_verdict(rows):
    return EQUIVALENT if all(r["r_hi"] <= C.EQUIVALENT_MARGIN for r in rows) else NEEDS_B0


def cost_table(units: pd.DataFrame) -> pd.DataFrame:
    """One row per arm: unit totals once, and the parameter count / tuning seconds per epoch of every grid cell as columns."""
    rows = []
    for (arm, model), g in units.groupby(["arm", "model"], sort=False):
        params, secs = {}, {}
        for pj, sj in zip(g.n_parameters_json, g.seconds_per_epoch_json):
            for cell, n in json.loads(pj).items():
                if n is not None:
                    params.setdefault(cell, set()).add(int(n))
            for cell, s in json.loads(sj).items():
                if s is not None:
                    secs.setdefault(cell, []).append(float(s))
        chosen_params = float(g.n_parameters.astype(float).mean())
        row = dict(arm=arm, model=model, changed=C.ARM_CONFIG.get(arm, {}).get("changed", ""), n_units=int(len(g)),
                   n_diverged_cells=int(g.n_diverged_cells.sum()) if "n_diverged_cells" in g else 0, wall_hours_total=float(g.wall_seconds.sum() / 3600),
                   fit_hours_total=float(g.fit_seconds.sum() / 3600), seconds_per_epoch_final_mean=float(g.seconds_per_epoch_final.mean()),
                   chosen_cells=json.dumps(g.cell.value_counts().to_dict()), best_epochs=json.dumps(g.best_epoch.tolist()),
                   n_parameters_chosen_mean=chosen_params, n_pool_final_mean=float(g.n_pool_final.mean()) if "n_pool_final" in g else np.nan,
                   gpus=json.dumps(sorted(g.gpu.unique().tolist())))
        for cell in sorted(set(params) | set(secs), key=lambda c: (json.loads(c)["n_layers"], json.loads(c)["width"])):
            c = json.loads(cell)
            label = f"{c['n_layers']}x{c['width']}"
            row[f"n_parameters_{label}"] = sorted(params[cell])[0] if cell in params else np.nan
            row[f"sec_per_epoch_{label}"] = float(np.mean(secs[cell])) if cell in secs else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


CONSISTENCY_COLUMNS = ["arm", "group", "changed", "target", "anti_mean", "anti_p95", "anti_max", "self_mean", "self_p95", "self_max", "trans_mean",
                       "trans_p95", "trans_max", "n_pairs", "n_triplets", "expect_zero_x1", "expect_zero_x2", "x1_ok", "x2_ok"]


def consistency_table(x_report: dict) -> pd.DataFrame:
    rows = []
    arms = x_report.get("arms") if isinstance(x_report.get("arms"), dict) else {}
    for arm, rec in arms.items():
        rows.append(dict(arm=arm, group=rec["group"], changed=rec["changed"], target="all", anti_mean=rec["x1"]["anti"]["mean"], anti_p95=rec["x1"]["anti"]["p95"],
                         anti_max=rec["x1"]["anti"]["max"], self_mean=rec["x1"]["self"]["mean"], self_p95=rec["x1"]["self"]["p95"], self_max=rec["x1"]["self"]["max"],
                         trans_mean=rec["x2"]["mean"], trans_p95=rec["x2"]["p95"], trans_max=rec["x2"]["max"], n_pairs=rec["n_pairs"], n_triplets=rec["n_triplets"],
                         expect_zero_x1=rec["expect_zero"]["x1"], expect_zero_x2=rec["expect_zero"]["x2"], x1_ok=rec["x1_ok"], x2_ok=rec["x2_ok"]))
        for t, v in rec["per_target"].items():
            rows.append(dict(arm=arm, group=rec["group"], changed=rec["changed"], target=t, anti_mean=v["anti"]["mean"], anti_p95=v["anti"]["p95"],
                             anti_max=v["anti"]["max"], self_mean=v["self"]["mean"], self_p95=v["self"]["p95"], self_max=v["self"]["max"],
                             trans_mean=v["trans"]["mean"], trans_p95=v["trans"]["p95"], trans_max=v["trans"]["max"]))
    return pd.DataFrame(rows, columns=CONSISTENCY_COLUMNS)     # explicit columns: an empty table still has a header


def main() -> int:
    t0 = time.time()
    E = gnn3_evaluate()
    truth, attrs = M.channel_truth(C.PAIRS)
    sets = M.pair_sets(C.S_FOLDS)
    e0, gnn3 = check_e0(E, truth, attrs, sets)
    if not e0["ok"]:
        C.write_json(C.RES / "E_report.json", dict(all_pass=False, failed=["E-0"], gates={"E-0": e0}))
        print(json.dumps(e0, indent=1))
        return 3
    crep = C.read_json(C.RES / "C_report.json")
    ref = pd.read_parquet(C.RES / "C_ref.parquet")
    cols = ["pair_id", "fold", "target", "yhat", "yhat_seed_sd"]
    arms = [a for a in C.ARMS if a in crep["arms"]]
    if BASE not in arms:
        C.write_json(C.RES / "E_report.json", dict(all_pass=False, failed=["B0 missing"], gates={"E-0": e0}))
        print("STOP: B0 not among the collected arms")
        return 3
    models = {C.REFERENCE_MODEL: gnn3}
    for m in arms:
        d = ref[ref.model == m][cols]
        models[m] = d.assign(pair_id=d.pair_id.astype(str))
    long = M.assemble(models, truth, attrs, sets)
    ids = sorted(long.pair_id.unique())
    names = list(models)
    ablations = [a for a in arms if a != BASE]
    C.write_atomic(C.RES / "E_metrics.csv", M.error_table(long, ids, names).to_csv(index=False))
    C.write_atomic(C.RES / "E_rank.csv", M.ranking_table(long, ids, names).to_csv(index=False))
    C.write_atomic(C.RES / "E_breakdown.csv", pd.concat([M.breakdown_table(long, ids, m) for m in names], ignore_index=True).to_csv(index=False))
    # primary (registered): P_main, all positions, arm vs B0, Holm per arm over the 4 targets
    prim = []
    for arm in ablations:
        rows = add_holm([dict(arm=arm, changed=C.ARM_CONFIG[arm]["changed"], target=t, **paired(long, arm, BASE, "P_main", t)) for t in C.CHANNELS],
                        f"{arm}: 4 targets")
        for r in rows:
            r["mae_b0"], r["mae_arm"] = r.pop("mae_versus"), r.pop("mae_model")
            r["verdict"] = target_verdict(r["d"], r["p_holm"])
        verdict = arm_verdict(rows)
        for r in rows:
            r["arm_verdict"] = verdict
        prim += rows
    b0s = [r for r in prim if r["arm"] == "B0S"]
    wobble = bool(b0s) and any(r["r_lo"] < -C.EQUIVALENT_MARGIN or r["r_hi"] > C.EQUIVALENT_MARGIN for r in b0s)
    for r in prim:
        r["hold"] = wobble
        r["arm_verdict_shown"] = f"{r['arm_verdict']} · {HOLD}" if wobble else r["arm_verdict"]
    P_ = pd.DataFrame(prim, columns=["arm", "changed", "target", "n", "n_cores", "mae_b0", "mae_arm", "d", "ci_lo", "ci_hi", "r", "r_lo", "r_hi", "p",
                                     "p_holm", "holm_scope", "verdict", "arm_verdict", "hold", "arm_verdict_shown"])
    C.write_atomic(C.RES / "E_primary.csv", P_.to_csv(index=False))
    # secondary (descriptive; Holm within each group of 4 targets; direction read with the primary rule, not a registered verdict)
    sec = []
    groups = [("test_all", None, "all"), ("test_all", ("pos", "p"), "para")]
    groups += [("P_main", ("pos", p), p) for p in POSITIONS] + [("P_main", ("series", s), s) for s in SERIES]
    groups += [("test_all", ("ref_kind", "anchor"), "anchor")]
    fam_index = C.read_json(C.RES / "C_fam_index.json")
    if C.sha256(fam_index["path"]) != fam_index["sha256"]:
        raise SystemExit("STOP: C_fam.parquet differs from results/C_fam_index.json")
    fam = pd.read_parquet(fam_index["path"], columns=["fold", "a_rxn", "b_rxn", "model", "target", "y", "yhat", "core"])
    for arm in ablations:
        rows = [dict(comparison=f"{arm} vs B0", eval_set="T_fam", subset="all", target=t, model=arm, versus=BASE, **paired_fam(fam, arm, BASE, t)) for t in C.CHANNELS]
        sec += add_holm(rows, f"{arm} vs B0 / T_fam: 4 targets")
        for r in rows:
            r["direction"] = target_verdict(r["d"], r["p_holm"])
        for st, sub, label in groups:
            rows = [dict(comparison=f"{arm} vs B0", eval_set=st, subset=label, target=t, model=arm, versus=BASE, **paired(long, arm, BASE, st, t, sub))
                    for t in C.CHANNELS]
            sec += add_holm(rows, f"{arm} vs B0 / {st} / {label}: 4 targets")
            for r in rows:
                r["direction"] = target_verdict(r["d"], r["p_holm"])
    for st, sub, label in [("P_main", None, "all"), ("P_main", ("pos", "p"), "para"), ("test_all", None, "all")]:      # GNN3R2 reference row
        rows = [dict(comparison="GNN3R2 vs B0", eval_set=st, subset=label, target=t, model=C.REFERENCE_MODEL, versus=BASE,
                     **paired(long, C.REFERENCE_MODEL, BASE, st, t, sub)) for t in C.CHANNELS]
        sec += add_holm(rows, f"GNN3R2 vs B0 / {st} / {label}: 4 targets")
        for r in rows:
            r["direction"] = "참고 (판정 없음)"
    for t in C.CHANNELS:                                               # T_fam MAE of B0 itself (its interval against the zero predictor)
        fb = fam[(fam.model == BASE) & (fam.target == t)].sort_values(["fold", "a_rxn", "b_rxn"], kind="mergesort")
        eb = (fb.yhat - fb.y).to_numpy(float)
        stat = bootstrap_relative(eb, np.zeros(len(eb)), fb.core.to_numpy())
        sec.append(dict(comparison="B0 T_fam MAE", eval_set="T_fam", subset="all", target=t, model=BASE, versus="zero", n=int(len(fb)),
                        n_cores=int(fb.core.nunique()), mae_model=float(np.abs(eb).mean()), mae_versus=0.0, d=stat["d"], ci_lo=stat["ci_lo"],
                        ci_hi=stat["ci_hi"], p=stat["p"], holm_scope="none", mae_zero=float(np.abs(fb.y).mean())))
    for nm in names:                                                   # zero predictor
        for sub, label in ((None, "all"), (("pos", "p"), "para")):
            for t in C.CHANNELS:
                f = errors(long, nm, "P_main", t, sub)
                mae, mae0 = float(np.abs(f.yhat - f.y).mean()), float(np.abs(f.y).mean())
                sec.append(dict(comparison="zero predictor", eval_set="P_main", subset=label, target=t, model=nm, versus="zero", n=int(len(f)),
                                mae_model=mae, mae_versus=mae0, d=mae - mae0, improvement=mae0 - mae, improvement_rate=1.0 - mae / mae0, holm_scope="none"))
    for nm in names:                                                   # shrinkage slope
        for t in C.CHANNELS:
            f = errors(long, nm, "P_main", t)
            slope, intercept = np.polyfit(f.y.to_numpy(float), f.yhat.to_numpy(float), 1)
            sec.append(dict(comparison="shrinkage slope", eval_set="P_main", subset="all", target=t, model=nm, versus="", n=int(len(f)),
                            slope=float(slope), intercept=float(intercept), holm_scope="none"))
    C.write_atomic(C.RES / "E_secondary.csv", pd.DataFrame(sec).to_csv(index=False))
    units = pd.read_csv(C.RES / "C_units.csv")
    C.write_atomic(C.RES / "E_cost.csv", cost_table(units).to_csv(index=False))
    x_report = C.read_json(C.X_REPORT) if C.X_REPORT.is_file() else {}
    C.write_atomic(C.RES / "E_consistency.csv", consistency_table(x_report).to_csv(index=False))
    arm_verdicts = {a: arm_verdict([r for r in prim if r["arm"] == a]) for a in ablations}
    outs = ("E_primary.csv", "E_secondary.csv", "E_metrics.csv", "E_rank.csv", "E_breakdown.csv", "E_cost.csv", "E_consistency.csv")
    rep = dict(spec="docs/specs/ABL3.md 9", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), models=names, arms=arms, ablations=ablations, base=BASE, n_pairs=len(ids), gates={"E-0": e0},
               primary=P_.to_dict("records"), arm_verdicts=arm_verdicts, seed_wobble=wobble,
               seed_wobble_rule=f"B0S r 95 % interval outside +-{C.EQUIVALENT_MARGIN} on any target -> {HOLD}",
               b0s_r={r["target"]: dict(r=r["r"], r_lo=r["r_lo"], r_hi=r["r_hi"]) for r in b0s},
               consistency=dict(implementation_errors=x_report.get("implementation_errors"), skipped=x_report.get("skipped")),
               inputs={str(p): C.sha256(p) for p in (C.PAIRS, C.S_FOLDS, C.GNN3_METRICS, C.RES / "C_ref.parquet", C.RES / "C_units.csv")},
               c_fam_sha256=fam_index["sha256"], outputs={str(C.RES / n): C.sha256(C.RES / n) for n in outs}, all_pass=True, failed=[])
    C.write_json(C.RES / "E_report.json", rep)
    print(json.dumps(dict(E0=e0["ok"], n_pairs=len(ids), arms=arms, arm_verdicts=arm_verdicts, seed_wobble=wobble,
                          primary=[{k: r[k] for k in ("arm", "target", "mae_b0", "mae_arm", "d", "r", "r_hi", "p_holm", "verdict")} for r in prim]),
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
