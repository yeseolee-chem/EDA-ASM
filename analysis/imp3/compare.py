#!/usr/bin/env python3
"""IMP3 Phase E (docs/specs/IMP3.md 9-2, 9-3): evaluation with the GNN3R2 scoring code (gnn3.metrics).
Copied from analysis/espb/compare.py (gnn3_evaluate, holm, check_e0, errors, paired); the tables are IMP3's.

    python analysis/imp3/compare.py         env_d1fu2 (analysis/imp3/jobs/run.slurm, repository root), CPU

E-0: the GNN3R2 CV predictions re-scored with M.channel_truth / M.pair_sets / M.assemble / M.error_table must reproduce
analysis/gnn3r2/results/eval/metrics.csv (numeric columns <= 1e-12), else STOP (exit 3). Then:
  E_primary.csv    AP, EQ vs GNN3 on P_main (all positions, 4 targets): MAE, d = MAE(arm) - MAE(GNN3), core bootstrap 95 %
                   CI and two-sided p (2,000 resamples, seed 20261019), Holm per arm over the 4 targets, the registered
                   target verdict (개선 / 악화 / 차이 없음) and arm verdict (채택 후보 / 채택 안 함)
  E_secondary.csv  the same comparison on test_all (all, para), P_main para, P_main positions and series, anchor pairs;
                   zero predictor (MAE(0), improvement rate); shrinkage slope (OLS slope of yhat on y, P_main, 4 targets)
  E_lc.csv, E_lc_fit.json   learning curve: P_main MAE at 25 / 50 / 75 / 100 % of the training cores, log-log fit, d75 per
                   repetition with CI, the registered verdict, the 2 x extrapolation (flagged as not measured)
  E_metrics.csv, E_rank.csv, E_breakdown.csv, E_cost.csv
Writes results/E_report.json. Exit 0 pass, 3 = STOP (E-0).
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
import im_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import metrics as M  # noqa: E402

E0_TOL = 1e-12
KEYS = ["model", "eval_set", "target", "pos"]
POSITIONS = ["p", "m", "o", "direct"]
SERIES = ["R1", "R2"]
IMPROVED, WORSE, SAME = "개선", "악화", "차이 없음"
CANDIDATE, NOT_ADOPTED = "채택 후보", "채택 안 함"
DECREASING, FLAT = "아직 내려가는 중", "평평"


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
    return dict(n_rows=int(len(mine)), n_ref=int(len(ref)), unmatched=int((mm._merge != "both").sum()), max_abs=diffs,
                tol=E0_TOL, ok=ok), pred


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
    d, lo, hi, p = M.bootstrap_mae_difference(ex, eb, fx.core.to_numpy(), C.BOOT_N, C.BOOT_SEED)
    return dict(n=int(len(fx)), n_cores=int(fx.core.nunique()), mae_model=float(np.abs(ex).mean()),
                mae_versus=float(np.abs(eb).mean()), d=d, ci_lo=lo, ci_hi=hi, p=p)


def add_holm(rows, scope):
    ps = [r["p"] for r in rows]
    for r, a in zip(rows, holm(ps)):
        r.update(p_holm=float(a), holm_scope=scope)
    return rows


def target_verdict(d, p_holm):
    if p_holm < 0.05:
        return IMPROVED if d < 0 else WORSE
    return SAME


def arm_verdict(rows):
    v = {r["target"]: r["verdict"] for r in rows}
    return CANDIDATE if v["barrier"] == IMPROVED and all(v[t] != WORSE for t in ("strain", "inter", "solv")) else NOT_ADOPTED


def learning_curve(long, lc_models):
    """E_lc.csv rows and E_lc_fit.json (9-3)."""
    splits = C.read_json(C.P_LC_SPLITS)
    s_splits = C.read_json(C.S_SPLITS)
    cores100 = float(np.mean(list(splits["train_cores"].values())))
    pairs100 = float(np.mean([s_splits["units"][f"T1__f{k}.json"]["n_train"] for k in range(C.N_FOLDS)]))
    size = {}
    for pp in C.LC_FRACS:
        for r in C.LC_REPS:
            files = [splits["files"][f"{C.lc_model(pp, r)}__f{k}.json"] for k in range(C.N_FOLDS)]
            size[(pp, r)] = (float(np.mean([f["n_cores"] for f in files])), float(np.mean([f["n_train"] for f in files])))
    rows, fit = [], {}
    for t in C.CHANNELS:
        g = errors(long, "GNN3", "P_main", t)
        mae100 = float(np.abs(g.yhat - g.y).mean())
        means_x, means_y, fracs = [], [], []
        d75 = []
        for pp in C.LC_FRACS:
            maes = []
            for r in C.LC_REPS:
                m = C.lc_model(pp, r)
                if m not in lc_models:
                    continue
                f = errors(long, m, "P_main", t)
                mae = float(np.abs(f.yhat - f.y).mean())
                maes.append(mae)
                row = dict(target=t, frac_pct=pp, rep=r, model=m, n_cores=size[(pp, r)][0], n_pairs=size[(pp, r)][1], mae=mae)
                if pp == 75:
                    pr = paired(long, m, "GNN3", "P_main", t)
                    row.update(d75=pr["d"], ci_lo=pr["ci_lo"], ci_hi=pr["ci_hi"], p=pr["p"],
                               decreasing_rep=bool(pr["d"] > 0 and pr["ci_lo"] > 0))
                    d75.append(row)
                rows.append(row)
            if maes:
                x = float(np.mean([size[(pp, r)][0] for r in C.LC_REPS if C.lc_model(pp, r) in lc_models]))
                rows.append(dict(target=t, frac_pct=pp, rep="mean", model=f"LC{pp}", n_cores=x,
                                 n_pairs=float(np.mean([size[(pp, r)][1] for r in C.LC_REPS if C.lc_model(pp, r) in lc_models])),
                                 mae=float(np.mean(maes)), mae_min=float(min(maes)), mae_max=float(max(maes)), n_reps=len(maes)))
                means_x.append(x)
                means_y.append(float(np.mean(maes)))
                fracs.append(pp)
        rows.append(dict(target=t, frac_pct=100, rep="mean", model="GNN3", n_cores=cores100, n_pairs=pairs100, mae=mae100,
                         mae_min=mae100, mae_max=mae100, n_reps=1))
        means_x.append(cores100)
        means_y.append(mae100)
        fracs.append(100)
        lx, ly = np.log(np.asarray(means_x)), np.log(np.asarray(means_y))
        slope, intercept = np.polyfit(lx, ly, 1)
        predicted = intercept + slope * lx
        ss_res, ss_tot = float(((ly - predicted) ** 2).sum()), float(((ly - ly.mean()) ** 2).sum())
        n_dec = int(sum(r["decreasing_rep"] for r in d75))
        fit[t] = dict(alpha=float(intercept), beta=float(-slope), r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                      points=dict(n_cores=means_x, mae=means_y, frac_pct=fracs),
                      d75=[{k: r[k] for k in ("rep", "model", "mae", "d75", "ci_lo", "ci_hi", "p", "decreasing_rep")} for r in d75],
                      n_decreasing_reps=n_dec, verdict=DECREASING if n_dec >= 2 else FLAT,
                      extrapolation_2x=dict(n_cores=2 * cores100, mae=float(np.exp(intercept + slope * np.log(2 * cores100))),
                                            note="외삽이며 측정값이 아님 (extrapolation of the log-log fit, not measured)"))
    return pd.DataFrame(rows), fit


def cost_table(units: pd.DataFrame) -> pd.DataFrame:
    """One row per (arm, model): unit totals once, and the parameter count / tuning seconds per epoch of every grid cell as
    columns n_parameters_<cell>, sec_per_epoch_<cell> (review F2: no repeated totals)."""
    rows = []
    for (arm, model), g in units.groupby(["arm", "model"], sort=False):
        params, secs = {}, {}
        for pj, sj in zip(g.n_parameters_json, g.seconds_per_epoch_json):
            for cell, n in json.loads(pj).items():
                if n is not None:                                            # None = the cell diverged (DEC-18)
                    params.setdefault(cell, set()).add(int(n))
            for cell, s in json.loads(sj).items():
                if s is not None:
                    secs.setdefault(cell, []).append(float(s))
        row = dict(arm=arm, model=model, n_units=int(len(g)), n_diverged_cells=int(g.n_diverged_cells.sum()) if "n_diverged_cells" in g else 0,
                   wall_hours_total=float(g.wall_seconds.sum() / 3600),
                   fit_hours_total=float(g.fit_seconds.sum() / 3600), seconds_per_epoch_final_mean=float(g.seconds_per_epoch_final.mean()),
                   chosen_cells=json.dumps(g.cell.value_counts().to_dict()), best_epochs=json.dumps(g.best_epoch.tolist()),
                   n_extra_final_mean=float(g.n_extra_final.mean()), gpus=json.dumps(sorted(g.gpu.unique().tolist())))
        for cell in sorted(set(params) | set(secs), key=lambda c: (json.loads(c)["n_layers"], json.loads(c)["width"])):
            c = json.loads(cell)
            label = f"{c['n_layers']}x{c['width']}"
            row[f"n_parameters_{label}"] = sorted(params[cell])[0] if cell in params else np.nan
            row[f"sec_per_epoch_{label}"] = float(np.mean(secs[cell])) if cell in secs else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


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
    cp = pd.read_parquet(C.RES / "C_predictions.parquet")
    cols = ["pair_id", "fold", "target", "yhat", "yhat_seed_sd"]
    models = {"GNN3": gnn3}
    for m in crep["models"]:
        d = cp[cp.model == m][cols]
        models[m] = d.assign(pair_id=d.pair_id.astype(str))
    long = M.assemble(models, truth, attrs, sets)
    ids = sorted(long.pair_id.unique())
    names = list(models)
    arms = [a for a in ("AP", "EQ") if a in names]
    lc = [m for m in C.lc_models() if m in names]
    main_models = ["GNN3"] + arms
    C.write_atomic(C.RES / "E_metrics.csv", M.error_table(long, ids, names).to_csv(index=False))
    C.write_atomic(C.RES / "E_rank.csv", M.ranking_table(long, ids, main_models).to_csv(index=False))
    C.write_atomic(C.RES / "E_breakdown.csv", pd.concat([M.breakdown_table(long, ids, m) for m in main_models],
                                                        ignore_index=True).to_csv(index=False))
    # primary (registered): P_main, all positions, arm vs GNN3, Holm per arm over the 4 targets
    prim = []
    for arm in arms:
        rows = add_holm([dict(arm=arm, target=t, **paired(long, arm, "GNN3", "P_main", t)) for t in C.CHANNELS],
                        f"{arm}: 4 targets")
        for r in rows:
            r["mae_gnn3"], r["mae_arm"] = r.pop("mae_versus"), r.pop("mae_model")
            r["verdict"] = target_verdict(r["d"], r["p_holm"])
        verdict = arm_verdict(rows)
        for r in rows:
            r["arm_verdict"] = verdict
        prim += rows
    P_ = pd.DataFrame(prim, columns=["arm", "target", "n", "n_cores", "mae_gnn3", "mae_arm", "d", "ci_lo", "ci_hi", "p", "p_holm",
                                     "holm_scope", "verdict", "arm_verdict"])
    C.write_atomic(C.RES / "E_primary.csv", P_.to_csv(index=False))
    # secondary (descriptive; Holm within each group of 4 targets)
    sec = []
    groups = [("test_all", None, "all"), ("test_all", ("pos", "p"), "para")]      # P_main para = the "p" position row below
    groups += [("P_main", ("pos", p), p) for p in POSITIONS] + [("P_main", ("series", s), s) for s in SERIES]
    groups += [("test_all", ("ref_kind", "anchor"), "anchor")]
    for arm in arms:
        for st, sub, label in groups:
            rows = [dict(comparison=f"{arm} vs GNN3", eval_set=st, subset=label, target=t, model=arm, versus="GNN3",
                         **paired(long, arm, "GNN3", st, t, sub)) for t in C.CHANNELS]
            for r in rows:
                r["verdict"] = None
            sec += add_holm(rows, f"{arm} vs GNN3 / {st} / {label}: 4 targets")
            for r in rows:
                r["verdict"] = target_verdict(r["d"], r["p_holm"])
    for nm in names:                                                   # zero predictor
        for sub, label in ((None, "all"), (("pos", "p"), "para")):
            for t in C.CHANNELS:
                f = errors(long, nm, "P_main", t, sub)
                mae, mae0 = float(np.abs(f.yhat - f.y).mean()), float(np.abs(f.y).mean())
                sec.append(dict(comparison="zero predictor", eval_set="P_main", subset=label, target=t, model=nm, versus="zero",
                                n=int(len(f)), mae_model=mae, mae_versus=mae0, d=mae - mae0, improvement=mae0 - mae,
                                improvement_rate=1.0 - mae / mae0, holm_scope="none"))
    for nm in main_models:                                             # shrinkage slope, 4 targets
        for t in C.CHANNELS:
            f = errors(long, nm, "P_main", t)
            slope, intercept = np.polyfit(f.y.to_numpy(float), f.yhat.to_numpy(float), 1)
            sec.append(dict(comparison="shrinkage slope", eval_set="P_main", subset="all", target=t, model=nm, versus="",
                            n=int(len(f)), slope=float(slope), intercept=float(intercept), holm_scope="none"))
    C.write_atomic(C.RES / "E_secondary.csv", pd.DataFrame(sec).to_csv(index=False))
    lc_rows, lc_fit = (learning_curve(long, lc) if lc else (pd.DataFrame(), {}))
    C.write_atomic(C.RES / "E_lc.csv", lc_rows.to_csv(index=False))
    C.write_json(C.RES / "E_lc_fit.json", dict(spec="docs/specs/IMP3.md 9-3", models=lc, rule="log MAE = alpha - beta log(cores); "
                                               "verdict = still decreasing when >= 2 of 3 reps have d75 > 0 with CI excluding 0",
                                               boot=dict(n=C.BOOT_N, seed=C.BOOT_SEED), targets=lc_fit))
    units = pd.read_csv(C.RES / "C_units.csv")
    C.write_atomic(C.RES / "E_cost.csv", cost_table(units).to_csv(index=False))
    outs = ("E_primary.csv", "E_secondary.csv", "E_lc.csv", "E_lc_fit.json", "E_metrics.csv", "E_rank.csv", "E_breakdown.csv",
            "E_cost.csv")
    rep = dict(spec="docs/specs/IMP3.md 9", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), models=names, arms=arms, lc_models=lc, n_pairs=len(ids), gates={"E-0": e0},
               primary=P_.to_dict("records"), arm_verdicts={a: arm_verdict([r for r in prim if r["arm"] == a]) for a in arms},
               lc_verdicts={t: v["verdict"] for t, v in lc_fit.items()},
               inputs={str(p): C.sha256(p) for p in (C.PAIRS, C.S_FOLDS, C.GNN3_METRICS, C.RES / "C_predictions.parquet",
                                                    C.RES / "C_units.csv")},
               outputs={str(C.RES / n): C.sha256(C.RES / n) for n in outs}, all_pass=True, failed=[])
    C.write_json(C.RES / "E_report.json", rep)
    print(json.dumps(dict(E0=e0["ok"], n_pairs=len(ids), arms=arms, arm_verdicts=rep["arm_verdicts"], lc=rep["lc_verdicts"],
                          primary=[{k: r[k] for k in ("arm", "target", "mae_gnn3", "mae_arm", "d", "p_holm", "verdict")} for r in prim]),
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
