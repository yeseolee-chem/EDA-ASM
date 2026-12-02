#!/usr/bin/env python3
"""ESPF Phase E (docs/specs/ESPF.md 8): comparison with the GNN3R2 scoring code (gnn3.metrics). Copy of analysis/abl3/compare.py
(holm, bootstrap_relative, errors, paired, paired_fam, add_holm) with ESPF's tables.

    python analysis/espf/compare.py         env_d1fu2 (gnn3/jobs/run.slurm, repository root), CPU

E-0: B0 / REF re-scored from abl3's C_ref.parquet (P_H) and $AB/C/C_fam.parquet (T_fam) with the same function
(gnn3.metrics.bootstrap_mae_difference, 2,000 core resamples, seed 20261019) reproduce abl3's E_primary.csv (P_H MAE) and
E_secondary.csv ("REF vs B0" T_fam row: MAE, d, CI; "B0 T_fam MAE" row) <= 1e-9, else STOP (exit 3).
  E_primary.csv       ESPF vs B0 on {P_H, T_fam} x 4 targets (8 tests): MAE(B0), MAE(ESPF) + chosen candidate, d = MAE(ESPF) - MAE(B0)
                      with the core-bootstrap 95 % CI and two-sided p, r = d / MAE(B0) with its CI from the same resamples, Holm over
                      all 8, the registered one-line reading (B0 lower / ESPF lower / 차이 없음)
  E_secondary.csv     "2x2 MAE" ({B0, REF, ESPF, ESPB-REF} x {P_H, T_fam} x targets, MAE + CI); "all-pairs effect" (Delta_GNN = MAE(B0) -
                      MAE(REF), Delta_ESP = MAE(ESPF) - MAE(ESPB-REF), interaction = Delta_ESP - Delta_GNN, same core resamples);
                      "ESPF vs B0" on P_H positions / series / para and T_fam series (Holm per group of 4 targets, direction for
                      description only); "subset MAE" of the 2x2 models on those subsets; "zero predictor" (MAE(0), improvement rate)
  E_candidates.csv    ESPF 10 + ESPB 8 candidates: V_fam score and rank (ESPF; ESPB-EA = the same model, ESPB-EB: none), ESPB's own
                      inner score, P_H and T_fam MAE with CI
  E_sensitivity.csv   S-1 (Ridge m = N vs whole pool), S-2 (KRR / SVR m = 2N vs m = N): MAE with CI and the paired difference
  E_consistency.csv   transitivity violation |f(x,z) - f(x,y) - f(y,z)| on 20,000 same-family test triplets per fold (seed 20261130 + k)
                      from the test-pool predictions, every model (E-A candidates: 0 by construction)
  E_metrics.csv       gnn3.metrics.error_table on P_H (MAE, RMSE, Pearson r, sign accuracy) for the models above
Writes results/E_report.json. Exit 0 pass, 3 = STOP (E-0, missing C outputs).
"""
from __future__ import annotations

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
import ef_common as C  # noqa: E402

C.path_setup()
from gnn3 import metrics as M  # noqa: E402

E0_TOL = 1e-9
POSITIONS = ["p", "m", "o", "direct"]
SERIES = ["R1", "R2"]
P_H, T_FAM = "P_H", "T_fam"
SEC_COLUMNS = ["comparison", "eval_set", "subset", "target", "model", "versus", "n", "n_cores", "mae_model", "mae_versus", "d", "ci_lo", "ci_hi", "p",
               "r", "r_lo", "r_hi", "p_holm", "holm_scope", "direction", "mae_zero", "improvement_rate"]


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


def weights_of(cores):
    """the core-bootstrap weights of M.bootstrap_mae_difference (same rng, same draws) -> (core index, counts, weights)."""
    unique_cores, core_index = np.unique(cores, return_inverse=True)
    count = np.bincount(core_index)
    rng = np.random.default_rng(C.BOOT_SEED)
    n_cores = len(unique_cores)
    weights = np.stack([np.bincount(rng.integers(0, n_cores, n_cores), minlength=n_cores) for _ in range(C.BOOT_N)])
    return core_index, count, weights


def interval(resampled, point):
    lower, upper = np.percentile(resampled, [2.5, 97.5])
    p_value = min(1.0, 2 * min((1 + (resampled <= 0).sum()) / (C.BOOT_N + 1), (1 + (resampled >= 0).sum()) / (C.BOOT_N + 1)))
    return dict(d=float(point), ci_lo=float(lower), ci_hi=float(upper), p=float(p_value))


def bootstrap_relative(errors_x, errors_b, cores):
    """M.bootstrap_mae_difference's arithmetic, step by step, plus r = d / MAE(b) with its interval from the same resamples; the
    absolute results must equal M's exactly (asserted; abl3 DEC-17)."""
    abs_x, abs_b = np.abs(errors_x), np.abs(errors_b)
    core_index, count, weights = weights_of(cores)
    sum_x, sum_b = np.bincount(core_index, abs_x), np.bincount(core_index, abs_b)
    n_resampled = weights @ count
    mae_x, mae_b = (weights @ sum_x) / n_resampled, (weights @ sum_b) / n_resampled
    resampled = (weights @ sum_x) / n_resampled - (weights @ sum_b) / n_resampled
    out = interval(resampled, abs_x.mean() - abs_b.mean())
    reference = M.bootstrap_mae_difference(errors_x, errors_b, cores, C.BOOT_N, C.BOOT_SEED)
    if (out["d"], out["ci_lo"], out["ci_hi"], out["p"]) != reference:
        raise SystemExit(f"STOP: bootstrap_relative differs from gnn3.metrics.bootstrap_mae_difference: {out} vs {reference}")
    mb = abs_b.mean()
    if mb > 0:
        ratio = (mae_x - mae_b) / mae_b
        r_lower, r_upper = np.percentile(ratio, [2.5, 97.5])
        out.update(r=float(out["d"] / mb), r_lo=float(r_lower), r_hi=float(r_upper))
    else:
        out.update(r=np.nan, r_lo=np.nan, r_hi=np.nan)
    return out


def effects(err, cores):
    """Delta_GNN, Delta_ESP and their interaction from ONE set of core resamples (8-3 (2)); Delta_GNN must equal M's pairwise value."""
    core_index, count, weights = weights_of(cores)
    n_resampled = weights @ count
    mae = {k: (weights @ np.bincount(core_index, np.abs(e))) / n_resampled for k, e in err.items()}
    point = {k: float(np.abs(e).mean()) for k, e in err.items()}
    gnn = interval(mae[C.BASE] - mae[C.REF], point[C.BASE] - point[C.REF])
    esp = interval(mae[C.ESPF] - mae[C.ESPB_REF], point[C.ESPF] - point[C.ESPB_REF])
    inter = interval((mae[C.ESPF] - mae[C.ESPB_REF]) - (mae[C.BASE] - mae[C.REF]), (point[C.ESPF] - point[C.ESPB_REF]) - (point[C.BASE] - point[C.REF]))
    ref = M.bootstrap_mae_difference(err[C.BASE], err[C.REF], cores, C.BOOT_N, C.BOOT_SEED)
    if (gnn["d"], gnn["ci_lo"], gnn["ci_hi"], gnn["p"]) != ref:
        raise SystemExit(f"STOP: effects() resamples differ from gnn3.metrics.bootstrap_mae_difference: {gnn} vs {ref}")
    return dict(GNN=dict(gnn, mae_model=point[C.BASE], mae_versus=point[C.REF]), Espley=dict(esp, mae_model=point[C.ESPF], mae_versus=point[C.ESPB_REF]),
                interaction=dict(inter, mae_model=np.nan, mae_versus=np.nan))


# ================================================================ P_H (reference pairs, gnn3 long frame)
def errors(long, model, set_name, target, sub=None):
    f = long[(long.model == model) & (long.target == target)]
    f = f[M.set_mask(f, set_name)]
    if sub is not None:
        col, val = sub
        f = f[f[col] == val]
    return f.sort_values("pair_id", kind="mergesort")


def paired(long, mx, mb, target, sub=None):
    fx, fb = errors(long, mx, "P_main", target, sub), errors(long, mb, "P_main", target, sub)
    if list(fx.pair_id) != list(fb.pair_id):
        raise SystemExit(f"STOP: {mx} / {mb} P_H {target} {sub}: pair lists differ")
    ex, eb = (fx.yhat - fx.y).to_numpy(float), (fb.yhat - fb.y).to_numpy(float)
    return dict(n=int(len(fx)), n_cores=int(fx.core.nunique()), mae_model=float(np.abs(ex).mean()), mae_versus=float(np.abs(eb).mean()),
                **bootstrap_relative(ex, eb, fx.core.to_numpy()))


def mae_ci_long(long, model, target, sub=None):
    f = errors(long, model, "P_main", target, sub)
    e = (f.yhat - f.y).to_numpy(float)
    return dict(n=int(len(f)), n_cores=int(f.core.nunique()), mae_model=float(np.abs(e).mean()), mae_versus=0.0, mae_zero=float(np.abs(f.y).mean()),
                **{k: v for k, v in bootstrap_relative(e, np.zeros(len(e)), f.core.to_numpy()).items() if k in ("d", "ci_lo", "ci_hi", "p")})


# ================================================================ T_fam (every test-pool pair)
def pair_key(fold, a, b):
    return (np.asarray(fold, np.int64) * 10**8 + np.asarray(a, np.int64)) * 10**8 + np.asarray(b, np.int64)


def pair_series(fam_pairs):
    """series of every pool pair from the common family of its two reactions (families.parquet key dipole/skeleton/series/...);
    'mixed' when the common families disagree."""
    F = pd.read_parquet(C.FAMILIES)
    F["series"] = F.family.astype(str).str.split("/").str[2].replace("", "none")
    fa = fam_pairs.merge(F[["rxn_id", "family", "series"]], left_on="a_rxn", right_on="rxn_id")[["key", "family", "series"]]
    fb = fam_pairs.merge(F[["rxn_id", "family"]], left_on="b_rxn", right_on="rxn_id")[["key", "family"]]
    common = fa.merge(fb, on=["key", "family"])
    g = common.groupby("key").series
    out = g.first().where(g.nunique() == 1, "mixed")
    missing = set(fam_pairs.key) - set(out.index)
    if missing:
        raise SystemExit(f"STOP: {len(missing)} pool pairs without a common family")
    return out


def fam_tables():
    """{(model, target): frame sorted by pair key (key, fold, a_rxn, b_rxn, core, series, y, yhat)} for every ESPF and abl3 model."""
    idx = C.read_json(C.RES / "C_fam_index.json")
    if C.sha256(idx["path"]) != idx["sha256"]:
        raise SystemExit("STOP: C_fam_espf.parquet differs from results/C_fam_index.json")
    cols = ["a_rxn", "b_rxn", "fold", "model", "target", "y", "yhat", "core"]
    fe = pd.read_parquet(idx["path"], columns=cols)
    fa = pd.read_parquet(C.AB_C_FAM, columns=cols, filters=[("model", "in", [C.BASE, C.REF])])
    fam = pd.concat([fe, fa], ignore_index=True)
    for c in ("model", "target", "core"):
        fam[c] = fam[c].astype(str).astype("category")
    fam["key"] = pair_key(fam.fold, fam.a_rxn, fam.b_rxn)
    pairs = fam[["key", "fold", "a_rxn", "b_rxn"]].drop_duplicates("key")
    series = pair_series(pairs)
    fam["series"] = series.reindex(fam.key.to_numpy()).to_numpy()
    out = {}
    for (m, t), g in fam.groupby(["model", "target"], observed=True):
        out[(str(m), str(t))] = g.sort_values("key", kind="mergesort").reset_index(drop=True)
    return out, idx


def fam_frame(FAM, model, target, sub=None):
    f = FAM[(model, target)]
    if sub is not None:
        f = f[f.series == sub[1]]
    return f


def paired_fam(FAM, mx, mb, target, sub=None):
    fx, fb = fam_frame(FAM, mx, target, sub), fam_frame(FAM, mb, target, sub)
    if not np.array_equal(fx.key.to_numpy(), fb.key.to_numpy()):
        raise SystemExit(f"STOP: {mx} / {mb} T_fam {target} {sub}: pair lists differ")
    ex, eb = (fx.yhat - fx.y).to_numpy(float), (fb.yhat - fb.y).to_numpy(float)
    return dict(n=int(len(fx)), n_cores=int(fx.core.nunique()), mae_model=float(np.abs(ex).mean()), mae_versus=float(np.abs(eb).mean()),
                **bootstrap_relative(ex, eb, fx.core.astype(str).to_numpy()))


def mae_ci_fam(FAM, model, target, sub=None):
    f = fam_frame(FAM, model, target, sub)
    e = (f.yhat - f.y).to_numpy(float)
    return dict(n=int(len(f)), n_cores=int(f.core.nunique()), mae_model=float(np.abs(e).mean()), mae_versus=0.0, mae_zero=float(np.abs(f.y).mean()),
                **{k: v for k, v in bootstrap_relative(e, np.zeros(len(e)), f.core.astype(str).to_numpy()).items() if k in ("d", "ci_lo", "ci_hi", "p")})


def add_holm(rows, scope):
    ps = [r["p"] for r in rows]
    for r, a in zip(rows, holm(ps)):
        r.update(p_holm=float(a), holm_scope=scope)
    return rows


def reading(d, p_holm):
    if p_holm < 0.05:
        return C.READ_B0_LOWER if d > 0 else C.READ_ESPF_LOWER
    return C.READ_SAME


# ================================================================ transitivity (8-3 (7))
def triplets_of(fold, test_reactions, families):
    """Same-family test triplets x < y < z: all when fewer than X_TRIPLETS, else X_TRIPLETS random ones (seed X_SEED + k). [n, 3]"""
    present = set(int(r) for r in test_reactions)
    out = set()
    for _, members in families.groupby("family", sort=True).rxn_id:
        reactions = sorted(int(r) for r in members if int(r) in present)
        out.update(combinations(reactions, 3))
    all_triplets = np.array(sorted(out), dtype=int).reshape(-1, 3)
    if len(all_triplets) <= C.X_TRIPLETS:
        return all_triplets
    rng = np.random.default_rng(C.X_SEED + fold)
    return all_triplets[np.sort(rng.choice(len(all_triplets), size=C.X_TRIPLETS, replace=False))]


def consistency(FAM, models):
    families = pd.read_parquet(C.FAMILIES)
    base = FAM[(C.BASE, "barrier")]
    trip = {}
    for k in range(C.N_FOLDS):
        f = base[base.fold == k]
        trip[k] = triplets_of(k, np.unique(np.r_[f.a_rxn.to_numpy(int), f.b_rxn.to_numpy(int)]), families)
    rows = []
    for m in models:
        pooled = []
        per_t = {}
        for t in C.CHANNELS:
            f = FAM[(m, t)]
            idx = pd.Index(f.key.to_numpy())
            yhat = f.yhat.to_numpy(float)
            v_all = []
            for k in range(C.N_FOLDS):
                x, y, z = trip[k][:, 0], trip[k][:, 1], trip[k][:, 2]
                pos = [idx.get_indexer(pair_key(np.full(len(x), k), a, b)) for a, b in ((x, z), (x, y), (y, z))]
                if any((p < 0).any() for p in pos):
                    raise SystemExit(f"STOP: {m} {t} fold {k}: a triplet pair is not in the test pool")
                v_all.append(np.abs(yhat[pos[0]] - yhat[pos[1]] - yhat[pos[2]]))
            v = np.concatenate(v_all)
            per_t[t] = v
            pooled.append(v)
        expect_zero = m.startswith("ESPF-EA") or m.startswith("ESPB-EA")
        for t, v in list(per_t.items()) + [("all", np.concatenate(pooled))]:
            rows.append(dict(model=m, target=t, trans_mean=float(v.mean()), trans_p95=float(np.percentile(v, 95)), trans_max=float(v.max()), n_triplets=int(len(v)),
                             expect_zero=expect_zero, zero_ok=bool(v.max() <= 1e-4) if expect_zero else None))
    return pd.DataFrame(rows), {k: int(len(v)) for k, v in trip.items()}


# ================================================================ main
def main() -> int:
    t0 = time.time()
    for name in ("C_report.json", "C_fam_index.json", "C_ref_espf.parquet", "C_selection.csv"):
        if not (C.RES / name).is_file():
            C.write_json(C.RES / "E_report.json", dict(all_pass=False, failed=[f"{name} missing"]))
            print(f"STOP: {C.RES / name} missing")
            return 3
    crep = C.read_json(C.RES / "C_report.json")
    if crep.get("stop") or not crep.get("all_pass"):
        C.write_json(C.RES / "E_report.json", dict(all_pass=False, failed=["Phase C did not pass"], c_failed=crep.get("failed")))
        print(f"STOP: Phase C did not pass: {crep.get('failed')}")
        return 3
    chosen = crep["chosen"]
    truth, attrs = M.channel_truth(C.PAIRS)
    sets = M.pair_sets(C.S_FOLDS)
    cols = ["pair_id", "fold", "target", "yhat", "yhat_seed_sd"]
    ab_ref = pd.read_parquet(C.ABL3_C_REF)
    ef_ref = pd.read_parquet(C.RES / "C_ref_espf.parquet")
    models = {}
    for m in (C.BASE, C.REF):
        d = ab_ref[ab_ref.model == m][cols]
        models[m] = d.assign(pair_id=d.pair_id.astype(str))
    for m in C.FAM_MODELS:
        d = ef_ref[ef_ref.model == m][cols]
        models[m] = d.assign(pair_id=d.pair_id.astype(str))
    long = M.assemble(models, truth, attrs, sets)
    ids = sorted(long.pair_id.unique())
    names = list(models)
    FAM, fam_index = fam_tables()
    # E-0: the same numbers as abl3
    ab_prim = pd.read_csv(C.ABL3_E_PRIMARY)
    ab_sec = pd.read_csv(C.ABL3_E_SECONDARY)
    e0 = dict(tol=E0_TOL, per_target={})
    for t in C.CHANNELS:
        b0 = errors(long, C.BASE, "P_main", t)
        ref = errors(long, C.REF, "P_main", t)
        mae_b0, mae_ref = float(np.abs(b0.yhat - b0.y).mean()), float(np.abs(ref.yhat - ref.y).mean())
        want_b0 = float(ab_prim[ab_prim.target == t].mae_b0.iloc[0])
        want_ref = float(ab_prim[(ab_prim.arm == C.REF) & (ab_prim.target == t)].mae_arm.iloc[0])
        tf = paired_fam(FAM, C.REF, C.BASE, t)
        row = ab_sec[(ab_sec.comparison == f"{C.REF} vs {C.BASE}") & (ab_sec.eval_set == T_FAM) & (ab_sec.target == t)].iloc[0]
        b0row = ab_sec[(ab_sec.comparison == f"{C.BASE} T_fam MAE") & (ab_sec.target == t)].iloc[0]
        b0_tf = mae_ci_fam(FAM, C.BASE, t)
        diffs = dict(P_H_mae_b0=abs(mae_b0 - want_b0), P_H_mae_ref=abs(mae_ref - want_ref), T_fam_mae_b0=abs(tf["mae_versus"] - row.mae_versus),
                     T_fam_mae_ref=abs(tf["mae_model"] - row.mae_model), T_fam_d=abs(tf["d"] - row.d), T_fam_ci_lo=abs(tf["ci_lo"] - row.ci_lo),
                     T_fam_ci_hi=abs(tf["ci_hi"] - row.ci_hi), T_fam_b0_ci_lo=abs(b0_tf["ci_lo"] - b0row.ci_lo), T_fam_b0_ci_hi=abs(b0_tf["ci_hi"] - b0row.ci_hi),
                     n_P_H=int(len(b0)), n_T_fam=tf["n"])
        e0["per_target"][t] = dict(diffs, ok=max(v for k, v in diffs.items() if not k.startswith("n_")) <= E0_TOL and len(b0) == C.P_MAIN_N and tf["n"] == C.N_TEST_POOL)
    e0["max_abs"] = max(max(v for k, v in d.items() if not k.startswith("n_") and k != "ok") for d in e0["per_target"].values())
    e0["ok"] = all(d["ok"] for d in e0["per_target"].values())
    if not e0["ok"]:
        C.write_json(C.RES / "E_report.json", dict(all_pass=False, failed=["E-0"], gates={"E-0": e0}))
        print(json.dumps(dict(E0=e0), indent=1, default=str))
        return 3
    print(f"E-0 ok (max abs {e0['max_abs']:.1e})", flush=True)
    # primary (registered): ESPF vs B0, {P_H, T_fam} x 4 targets, Holm over all 8
    prim = []
    for t in C.CHANNELS:
        prim.append(dict(eval_set=P_H, target=t, **paired(long, C.ESPF, C.BASE, t)))
    for t in C.CHANNELS:
        prim.append(dict(eval_set=T_FAM, target=t, **paired_fam(FAM, C.ESPF, C.BASE, t)))
    add_holm(prim, "ESPF vs B0: 2 sets x 4 targets = 8")
    for r in prim:
        r["mae_b0"], r["mae_espf"] = r.pop("mae_versus"), r.pop("mae_model")
        r["candidate"] = chosen[r["target"]]
        r["reading"] = reading(r["d"], r["p_holm"])
    P_ = pd.DataFrame(prim, columns=["eval_set", "target", "candidate", "n", "n_cores", "mae_b0", "mae_espf", "d", "ci_lo", "ci_hi", "r", "r_lo", "r_hi", "p",
                                     "p_holm", "holm_scope", "reading"])
    C.write_atomic(C.RES / "E_primary.csv", P_.to_csv(index=False))
    # secondary
    sec, eff = [], {}
    for st in (P_H, T_FAM):
        for m in C.TWO_BY_TWO:                                                            # (1) 2x2 MAE with CI
            for t in C.CHANNELS:
                v = mae_ci_long(long, m, t) if st == P_H else mae_ci_fam(FAM, m, t)
                sec.append(dict(comparison="2x2 MAE", eval_set=st, subset="all", target=t, model=m, versus="zero", holm_scope="none", **v))
        for t in C.CHANNELS:                                                              # (2) all-pairs effects, one set of resamples
            if st == P_H:
                fr = {m: errors(long, m, "P_main", t) for m in C.TWO_BY_TWO}
                keys = [list(f.pair_id) for f in fr.values()]
                cores = fr[C.BASE].core.to_numpy()
            else:
                fr = {m: fam_frame(FAM, m, t) for m in C.TWO_BY_TWO}
                keys = [f.key.tolist() for f in fr.values()]
                cores = fr[C.BASE].core.astype(str).to_numpy()
            if any(k != keys[0] for k in keys[1:]):
                raise SystemExit(f"STOP: 2x2 models differ in pairs ({st} {t})")
            ex = effects({m: (f.yhat - f.y).to_numpy(float) for m, f in fr.items()}, cores)
            eff[(st, t)] = ex
            for name, v in ex.items():
                sec.append(dict(comparison="all-pairs effect", eval_set=st, subset="all", target=t, model=name,
                                versus={"GNN": f"{C.BASE} - {C.REF}", "Espley": f"{C.ESPF} - {C.ESPB_REF}", "interaction": "Espley - GNN"}[name],
                                n=int(len(cores)), n_cores=int(len(np.unique(cores))), holm_scope="none", **v))
    groups = [(P_H, ("pos", p), p) for p in POSITIONS] + [(P_H, ("series", s), s) for s in SERIES]      # "para" = position p (DEC-23)
    tf_series = sorted(set(FAM[(C.BASE, "barrier")].series.unique()))
    groups += [(T_FAM, ("series", s), s) for s in tf_series]
    for st, sub, label in groups:                                                         # (3) subsets: ESPF vs B0 + the 2x2 MAEs
        rows = []
        for t in C.CHANNELS:
            v = paired(long, C.ESPF, C.BASE, t, sub) if st == P_H else paired_fam(FAM, C.ESPF, C.BASE, t, sub)
            rows.append(dict(comparison=f"{C.ESPF} vs {C.BASE}", eval_set=st, subset=label, target=t, model=C.ESPF, versus=C.BASE, **v))
        add_holm(rows, f"ESPF vs B0 / {st} / {label}: 4 targets")
        for r in rows:
            r["direction"] = reading(r["d"], r["p_holm"])
        sec += rows
        for m in C.TWO_BY_TWO:
            for t in C.CHANNELS:
                v = mae_ci_long(long, m, t, sub) if st == P_H else mae_ci_fam(FAM, m, t, sub)
                sec.append(dict(comparison="subset MAE", eval_set=st, subset=label, target=t, model=m, versus="zero", holm_scope="none", **v))
    for st in (P_H, T_FAM):                                                                # (4) zero predictor
        for m in C.TWO_BY_TWO + C.ESPF_CAND + C.ESPB_CAND:
            for t in C.CHANNELS:
                f = errors(long, m, "P_main", t) if st == P_H else fam_frame(FAM, m, t)
                mae, mae0 = float(np.abs(f.yhat - f.y).mean()), float(np.abs(f.y).mean())
                sec.append(dict(comparison="zero predictor", eval_set=st, subset="all", target=t, model=m, versus="zero", n=int(len(f)), mae_model=mae,
                                mae_versus=mae0, d=mae - mae0, mae_zero=mae0, improvement_rate=1.0 - mae / mae0, holm_scope="none"))
    C.write_atomic(C.RES / "E_secondary.csv", pd.DataFrame(sec, columns=SEC_COLUMNS).to_csv(index=False))
    # (5) candidates
    sel = pd.read_csv(C.RES / "C_selection.csv").set_index(["target", "candidate"])
    espb_sel = pd.read_csv(C.ESPB_C_SELECTION).set_index(["target", "candidate"])
    cand = []
    for t in C.CHANNELS:
        for fam_name, cands in (("ESPF", C.ESPF_CAND), ("ESPB", C.ESPB_CAND)):
            for m in cands:
                arm, model = m.split("-")[1], m.split("-")[2]
                ph, tfm = mae_ci_long(long, m, t), mae_ci_fam(FAM, m, t)
                row = dict(family=fam_name, candidate=m, arm=arm, model=model, target=t, mae_P_H=ph["mae_model"], ci_lo_P_H=ph["ci_lo"], ci_hi_P_H=ph["ci_hi"],
                           mae_T_fam=tfm["mae_model"], ci_lo_T_fam=tfm["ci_lo"], ci_hi_T_fam=tfm["ci_hi"], n_P_H=ph["n"], n_T_fam=tfm["n"])
                if fam_name == "ESPF":
                    s = sel.loc[(t, m)]
                    row.update(score_vfam=float(s.score), rank_vfam=int(s["rank"]), chosen=bool(s.chosen), espb_inner_score=np.nan, score_note="")
                else:
                    e = espb_sel.loc[(t, f"{arm}-{model}")]
                    same = sel.loc[(t, f"ESPF-{arm}-{model}")] if arm == "EA" else None
                    row.update(score_vfam=float(same.score) if same is not None else np.nan, rank_vfam=np.nan, chosen=bool(e.chosen),
                               espb_inner_score=float(e.score), score_note="same model as ESPF-EA" if arm == "EA" else "no V_fam score (reference-pair fit)")
                cand.append(row)
    C.write_atomic(C.RES / "E_candidates.csv", pd.DataFrame(cand).to_csv(index=False))
    # (6) sensitivity
    sens = []
    for model, variants in (("Ridge", (("whole pool", "ESPF-EB-Ridge"), ("m = N", "S1-Ridge"))), ("KRR", (("m = N", "ESPF-EB-KRR"), ("m = 2N", "S2-KRR"))),
                            ("SVR", (("m = N", "ESPF-EB-SVR"), ("m = 2N", "S2-SVR")))):
        base_name = variants[0][1]
        for st in (P_H, T_FAM):
            for t in C.CHANNELS:
                for rule, nm in variants:
                    v = mae_ci_long(long, nm, t) if st == P_H else mae_ci_fam(FAM, nm, t)
                    row = dict(model=model, variant=nm, m_rule=rule, eval_set=st, target=t, n=v["n"], mae=v["mae_model"], ci_lo=v["ci_lo"], ci_hi=v["ci_hi"],
                               versus=base_name if nm != base_name else "")
                    if nm != base_name:
                        pv = paired(long, nm, base_name, t) if st == P_H else paired_fam(FAM, nm, base_name, t)
                        row.update(d=pv["d"], d_lo=pv["ci_lo"], d_hi=pv["ci_hi"], p=pv["p"], r=pv["r"])
                    sens.append(row)
    C.write_atomic(C.RES / "E_sensitivity.csv", pd.DataFrame(sens).to_csv(index=False))
    # (7) transitivity
    cons, n_trip = consistency(FAM, [C.BASE, C.REF] + C.FAM_MODELS)
    C.write_atomic(C.RES / "E_consistency.csv", cons.to_csv(index=False))
    zero_bad = sorted(cons[(cons.expect_zero) & (cons.zero_ok == False)].model.unique().tolist())   # noqa: E712
    # metrics on P_H
    C.write_atomic(C.RES / "E_metrics.csv", M.error_table(long, ids, names).to_csv(index=False))
    outs = ("E_primary.csv", "E_secondary.csv", "E_candidates.csv", "E_sensitivity.csv", "E_consistency.csv", "E_metrics.csv")
    rep = dict(spec="docs/specs/ESPF.md 8", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), models=names, chosen=chosen, n_P_H=len(ids), n_T_fam=C.N_TEST_POOL, t_fam_series=tf_series,
               gates={"E-0": e0}, primary=P_.to_dict("records"), readings={f"{r['eval_set']}/{r['target']}": r["reading"] for r in prim},
               effects={f"{st}/{t}": v for (st, t), v in eff.items()}, consistency=dict(n_triplets=n_trip, ea_zero_violations=zero_bad),
               inputs={str(p): C.sha256(p) for p in (C.PAIRS, C.S_FOLDS, C.ABL3_C_REF, C.ABL3_E_PRIMARY, C.ABL3_E_SECONDARY, C.RES / "C_ref_espf.parquet",
                                                     C.RES / "C_selection.csv", C.FAMILIES)},
               c_fam_sha256=fam_index["sha256"], abl3_c_fam_sha256=C.read_json(C.ABL3_C_FAM_INDEX)["sha256"],
               outputs={str(C.RES / n): C.sha256(C.RES / n) for n in outs}, all_pass=True, failed=[])
    C.write_json(C.RES / "E_report.json", rep)
    print(json.dumps(dict(E0=e0["ok"], E0_max=e0["max_abs"], chosen=chosen, readings=rep["readings"],
                          primary=[{k: r[k] for k in ("eval_set", "target", "mae_b0", "mae_espf", "d", "r", "p_holm", "reading")} for r in prim],
                          effects={k: {n: round(v["d"], 4) for n, v in e.items()} for k, e in rep["effects"].items()}, ea_zero_violations=zero_bad),
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
