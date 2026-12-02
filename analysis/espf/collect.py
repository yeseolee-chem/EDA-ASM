#!/usr/bin/env python3
"""ESPF Phase C (docs/specs/ESPF.md 7): the test-pool predictions of every model in one table, the representative "ESPF".

    python collect.py           PYENV=espley (jobs/py.slurm, submitted from analysis/espf), CPU

Copy of analysis/espb/collect.py for the pool units. Order (C-4, enforced in code): 1. only the unit json files, the pool
tables and the OOF rows of the E-A unit parquets ($EB/units/EA, pyarrow row filter role == "oof") -> V_fam score of the 10
ESPF candidates -> results/C_selection.csv, its sha256 kept; 2. only then the test predictions ($EF/units parquets,
$EF/R/espb_tfam.parquet).
Models of $EF/C/C_fam_espf.parquet (a_rxn, b_rxn, fold, core, model, target, y, yhat, yhat_seed_sd, ref_pair_id, ref_sign,
in_P_main): ESPF-EA-{Ridge..NN4} (= Phase R's E-A pair differences), ESPF-EB-{Ridge..NN4} (Phase A), ESPF (the chosen
candidate per target), ESPB-EA-{5} + ESPB-EB-{Ridge, KRR, SVR} (Phase R), ESPB-REF, S1-Ridge, S2-KRR, S2-SVR. Too large for
git -> results/C_fam_index.json (path, sha256, counts). results/C_ref_espf.parquet = the rows with a ref_pair_id in abl3's
C_ref.parquet layout (y, yhat times ref_sign). results/C_units.csv = one row per ESPF unit.
V_fam score (7-2): per outer fold k and inner fold j, the MAE over V_fam_j (fam_train rows whose core is in inner fold j);
mean over j, then over k. E-A: OOF reaction predictions differenced (strain = d1 + d2); E-B: the chosen cell's inner fold
MAEs of the unit json (NN: the cv stage). Lowest score wins; ties: EA before EB, then Ridge, KRR, SVR, NN2, NN4.
Gates C-1 .. C-4 -> results/C_report.json. Exit 0 pass, 2 = units / R missing (resubmit), 3 = STOP.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ef_common as C  # noqa: E402

UNIT_GATES = ("gate_A2_finite", "gate_A3_leak", "gate_A4_M1", "gate_A5_seeds", "gate_A6_sample")
FAM_COLUMNS = ["a_rxn", "b_rxn", "fold", "core", "model", "target", "y", "yhat", "yhat_seed_sd", "ref_pair_id", "ref_sign", "in_P_main"]
REF_COLUMNS = ["pair_id", "ref_kind", "pos", "fold", "rung", "arm", "model", "target", "y", "yhat", "base", "beta", "yhat_seed_sd"]
C_FAM = C.C_DIR / "C_fam_espf.parquet"
_STATE = {"test_rows_read": False}
_POOL = {}


def expected_units():
    out = [dict(group="main", model=m, target=t, fold=k) for m in C.MODELS for t in C.CHANNELS for k in range(C.N_FOLDS)]
    out += [dict(group="s1", model="Ridge", target=t, fold=k) for t in C.CHANNELS for k in range(C.N_FOLDS)]
    out += [dict(group="s2", model=m, target=t, fold=k) for m in C.S2_MODELS for t in C.CHANNELS for k in range(C.N_FOLDS)]
    for u in out:
        u["name"] = f"{ {'main': 'EB', 's1': C.S1_PREFIX, 's2': C.S2_PREFIX}[u['group']] }-{u['model']}__{u['target']}__f{u['fold']}"
    return out


def unit_paths(name):
    return C.UNITS / f"{name}.json", C.UNITS / f"{name}.parquet"


def fam_model(u):
    return {"main": f"ESPF-EB-{u['model']}", "s1": f"S1-{u['model']}", "s2": f"S2-{u['model']}"}[u["group"]]


def pool(kind, k):
    if (kind, k) not in _POOL:
        _POOL[(kind, k)] = pd.read_parquet(C.pool_path(kind, k))
    return _POOL[(kind, k)]


def pair_key(fold, a, b):
    return (np.asarray(fold, np.int64) * 10**8 + np.asarray(a, np.int64)) * 10**8 + np.asarray(b, np.int64)


def read_test_rows(path, **kw):
    _STATE["test_rows_read"] = True
    return pd.read_parquet(path, **kw)


# ================================================================ 7-2 selection (json + OOF + pool tables only)
def selection():
    inner = pd.read_csv(C.P_INNER)
    rows = []
    for t in C.CHANNELS:
        for arm in ("EA", "EB"):
            for m in C.MODELS:
                per_fold = []
                for k in range(C.N_FOLDS):
                    if arm == "EB":
                        rec = C.read_json(unit_paths(f"EB-{m}__{t}__f{k}")[0])
                        per_fold.append([float(v) for v in rec["inner_fold_mae"]])
                        continue
                    T = pool("train", k)
                    jmap = inner[inner.outer_fold == k].set_index("core").inner_fold
                    ci = T.core.map(jmap).to_numpy(int)
                    f = None
                    for part in C.EA_PARTS[t]:
                        o = pd.read_parquet(C.UNITS_EA / f"{m}__{part}__f{k}.parquet", filters=[("role", "==", "oof")]).set_index("rxn_id")
                        if f is None:
                            f = o[["yhat", "inner_fold"]].copy()
                        else:
                            if not (o.inner_fold.loc[f.index] == f.inner_fold).all():
                                raise SystemExit(f"STOP: {m} fold {k}: d1 / d2 OOF inner folds differ")
                            f = f.assign(yhat=f.yhat + o.yhat.loc[f.index])
                    fold_mae = []
                    y_all = T[t].to_numpy(float)
                    for j in range(C.N_INNER):
                        _, val = C.fit_rows(ci, j)
                        a, b = T.a_rxn.to_numpy(int)[val], T.b_rxn.to_numpy(int)[val]
                        ja, jb = f.inner_fold.loc[a].to_numpy(int), f.inner_fold.loc[b].to_numpy(int)
                        if not ((ja == j).all() and (jb == j).all()):
                            raise SystemExit(f"STOP: {m} {t} fold {k}: a V_fam_{j} reaction's OOF inner fold is not {j}")
                        dd = f.yhat.loc[a].to_numpy(float) - f.yhat.loc[b].to_numpy(float)
                        fold_mae.append(float(np.mean(np.abs(dd - y_all[val]))))
                    per_fold.append(fold_mae)
                rows.append(dict(target=t, arm=arm, model=m, candidate=f"ESPF-{arm}-{m}", score=float(np.mean([np.mean(x) for x in per_fold])),
                                 per_fold=json.dumps([float(np.mean(x)) for x in per_fold]), per_inner=json.dumps(per_fold)))
    S = pd.DataFrame(rows)
    S["tie"] = [("EA", "EB").index(a) * 10 + C.MODELS.index(m) for a, m in zip(S.arm, S.model)]
    S = S.sort_values(["target", "score", "tie"], kind="mergesort")
    S["rank"] = S.groupby("target").cumcount() + 1
    S["chosen"] = S["rank"] == 1
    order = {t: i for i, t in enumerate(C.CHANNELS)}
    S = S.sort_values(["target", "rank"], key=lambda s: s.map(order) if s.name == "target" else s, kind="mergesort")
    return S.drop(columns="tie").reset_index(drop=True)


# ================================================================ test predictions
def attributes():
    """every test-pool pair with its fold and attributes (core, ref_pair_id, ref_sign, in_P_main, the 4 targets)."""
    E = pd.concat([pool("test", k).assign(fold=k) for k in range(C.N_FOLDS)], ignore_index=True)
    E["ref_pair_id"] = E.ref_pair_id.fillna("").astype(str)
    E["key"] = pair_key(E.fold, E.a_rxn, E.b_rxn)
    return E.set_index("key")


def with_attributes(frame, E):
    """R rows (a_rxn, b_rxn, fold, model, target, y, yhat, yhat_seed_sd) + the pool attributes, y checked against the pool."""
    key = pair_key(frame.fold, frame.a_rxn, frame.b_rxn)
    pos = E.index.get_indexer(key)
    if (pos < 0).any():
        raise SystemExit(f"STOP (C-1): {int((pos < 0).sum())} R rows are not test-pool pairs")
    out = frame.copy()
    for c in ("core", "ref_pair_id", "ref_sign", "in_P_main"):
        out[c] = E[c].to_numpy()[pos]
    return out


def unit_frames(E):
    frames, rows = [], []
    for u in expected_units():
        pj, pq = unit_paths(u["name"])
        rec = C.read_json(pj)
        d = read_test_rows(pq)
        seed_cols = [c for c in d.columns if c.startswith("yhat_s")]
        sd = d[seed_cols].to_numpy(float).std(axis=1) if seed_cols else np.zeros(len(d))
        frames.append(pd.DataFrame(dict(a_rxn=d.a_rxn.to_numpy(int), b_rxn=d.b_rxn.to_numpy(int), fold=d.fold.to_numpy(int), core=d.core.to_numpy(str),
                                        model=fam_model(u), target=d.target.to_numpy(str), y=d.y.to_numpy(float), yhat=d.yhat.to_numpy(float),
                                        yhat_seed_sd=sd, ref_pair_id=d.ref_pair_id.fillna("").to_numpy(str), ref_sign=d.ref_sign.to_numpy(float),
                                        in_P_main=d.in_P_main.to_numpy(bool))))
        a = rec.get("antisym", {})
        rows.append(dict(name=u["name"], group=u["group"], model=u["model"], target=u["target"], fold=u["fold"], fam_model=fam_model(u),
                         best_params=json.dumps(rec.get("best_params")), inner_cv_mae=rec.get("inner_cv_mae"), inner_fold_mae=json.dumps(rec.get("inner_fold_mae")),
                         train_mae=rec.get("train_mae"), m_train_rows=rec.get("m_train_rows"), n_cells=rec.get("n_cells"),
                         edge_hits=json.dumps(rec.get("edge_hits")), test_mae_P_main=rec.get("test_mae_P_main"), test_mae_T_fam=rec.get("test_mae_T_fam"),
                         antisym_max_sum=a.get("max_sum"), antisym_max_zero=a.get("max_zero"), scale_s_y=(rec.get("scale") or {}).get("s_y"),
                         seconds=rec.get("seconds"), host=rec.get("host"), fingerprint=rec.get("fingerprint"), code=rec.get("code"),
                         **{g: rec.get(g) for g in UNIT_GATES}))
    return frames, pd.DataFrame(rows)


def reference_view(frame, pairs):
    """the rows with a ref_pair_id in abl3's C_ref.parquet layout (pair-table direction: y, yhat times ref_sign)."""
    part = frame[frame.ref_pair_id.astype(str) != ""]
    sign = part.ref_sign.to_numpy(float)
    attrs = pairs.loc[part.ref_pair_id.astype(str)]
    return pd.DataFrame(dict(pair_id=part.ref_pair_id.astype(str).to_numpy(), ref_kind=attrs.ref_kind.to_numpy(str), pos=attrs.pos.to_numpy(str),
                             fold=part.fold.to_numpy(int), rung="lf3", arm=part.model.astype(str).str.split("-").str[0].to_numpy(),
                             model=part.model.astype(str).to_numpy(), target=part.target.astype(str).to_numpy(), y=part.y.to_numpy(float) * sign,
                             yhat=part.yhat.to_numpy(float) * sign, base=0.0, beta=0.0, yhat_seed_sd=part.yhat_seed_sd.to_numpy(float)))[REF_COLUMNS]


def main() -> int:
    t0 = time.time()
    units = expected_units()
    missing = [u["name"] for u in units if not all(p.is_file() for p in unit_paths(u["name"]))]
    r_rep = C.read_json(C.RES / "R_report.json") if (C.RES / "R_report.json").is_file() else {}
    if not C.R_PARQUET.is_file() or not r_rep.get("all_pass"):
        missing.append("R: espb_tfam.parquet / R_report all_pass")
    if missing:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["C-3"], n_missing=len(missing), missing=missing[:60],
                                                   note="units or Phase R missing: resubmit (exit 2)"))
        print(f"{len(missing)} units missing (exit 2): {missing[:10]}")
        return 2
    bad_units = []                                                               # C-3: the recorded unit gates
    for u in units:
        rec = C.read_json(unit_paths(u["name"])[0])
        if not all(rec.get(g) is True for g in UNIT_GATES):
            bad_units.append(f"{u['name']}: " + ", ".join(f"{g}={rec.get(g)}" for g in UNIT_GATES))
    if bad_units:
        C.write_json(C.RES / "C_report.json", dict(all_pass=False, failed=["C-3"], bad_units=bad_units[:50], note="a unit records a failed gate A-2 .. A-6"))
        print(f"STOP (C-3): {len(bad_units)} units record a failed gate: {bad_units[:5]}")
        return 3
    # 1. selection from json + OOF + pool tables only
    S = selection()
    score_ok = bool(np.isfinite(S.score.to_numpy(float)).all() and all(np.isfinite(json.loads(x)).all() for x in S.per_fold))
    c4_before = not _STATE["test_rows_read"]
    C.RES.mkdir(parents=True, exist_ok=True)
    C.write_atomic(C.RES / "C_selection.csv", S.to_csv(index=False))
    sel_sha, sel_time = C.sha256(C.RES / "C_selection.csv"), time.strftime("%Y-%m-%d %H:%M:%S")
    chosen = S[S.chosen].set_index("target").candidate.to_dict()
    print(f"selection written ({sel_sha[:12]}): {chosen}", flush=True)
    # 2. test predictions
    E = attributes()
    R = read_test_rows(C.R_PARQUET)
    R = with_attributes(R, E)
    r_names = set(R.model.unique())
    want_r = set(C.R_MODELS) | {C.ESPB_REF}
    if r_names != want_r:
        raise SystemExit(f"STOP (C-3): Phase R models {sorted(r_names)} != {sorted(want_r)}")
    frames = []
    for m in C.MODELS:                                                            # ESPF-EA-* = the E-A pair differences of Phase R
        frames.append(R[R.model == f"EA-{m}"].assign(model=f"ESPF-EA-{m}"))
    uf, U = unit_frames(E)                                                       # ESPF-EB-*, S1-*, S2-*
    frames += uf
    for n in C.R_MODELS:                                                          # ESPB candidates
        frames.append(R[R.model == n].assign(model=f"ESPB-{n}"))
    frames.append(R[R.model == C.ESPB_REF])
    fam = pd.concat([f[FAM_COLUMNS] for f in frames], ignore_index=True)
    espf = pd.concat([fam[(fam.target == t) & (fam.model == chosen[t])] for t in C.CHANNELS], ignore_index=True).assign(model=C.ESPF)
    fam = pd.concat([fam, espf], ignore_index=True)
    fam["model"] = pd.Categorical(fam.model.astype(str), categories=C.FAM_MODELS)
    fam["target"] = pd.Categorical(fam.target.astype(str), categories=C.CHANNELS)
    fam["core"] = fam.core.astype(str).astype("category")
    fam["ref_pair_id"] = fam.ref_pair_id.astype(str).astype("category")
    if fam.model.isna().any():
        raise SystemExit(f"STOP: a model name outside FAM_MODELS: {sorted(set(pd.concat(frames).model.astype(str)) - set(C.FAM_MODELS))}")
    # gates
    key = pair_key(fam.fold, fam.a_rxn, fam.b_rxn)
    pool_keys = np.sort(E.index.to_numpy())
    c1, c2 = {}, {}
    pool_y = {t: E[t] for t in C.CHANNELS}
    for m in C.FAM_MODELS:
        mm = (fam.model == m).to_numpy()
        per_t = {}
        for t in C.CHANNELS:
            sel_ = mm & (fam.target == t).to_numpy()
            kk = key[sel_]
            per_t[t] = dict(n=int(sel_.sum()), equal=bool(len(kk) == len(pool_keys) and np.array_equal(np.sort(kk), pool_keys)))
            c2[f"{m}/{t}"] = float(np.abs(fam.y.to_numpy(float)[sel_] - pool_y[t].to_numpy(float)[E.index.get_indexer(kk)]).max()) if sel_.any() else np.inf
        c1[m] = dict(per_target=per_t, ok=all(v["equal"] for v in per_t.values()))
    b0 = pd.read_parquet(C.AB_C_FAM, columns=["a_rxn", "b_rxn", "fold", "target", "y"], filters=[("model", "==", C.BASE)])
    b0k = pair_key(b0.fold, b0.a_rxn, b0.b_rxn)
    b0_diff = {t: float(np.abs(b0.y.to_numpy(float)[(b0.target == t).to_numpy()]
                               - pool_y[t].to_numpy(float)[E.index.get_indexer(b0k[(b0.target == t).to_numpy()])]).max()) for t in C.CHANNELS}
    finite = bool(np.isfinite(fam[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all())
    pairs = pd.read_csv(C.PAIRS, dtype={"pair_id": str}).set_index("pair_id")
    pairs["ref_kind"], pairs["pos"] = pairs.ref_kind.fillna("").astype(str), pairs.pos.fillna("").astype(str)
    ref = reference_view(fam, pairs)
    n_ref = ref.groupby(["model", "target"], observed=True).size()
    gates = {"C-1": dict(per_model=c1, n_pool_pairs=int(len(pool_keys)), want=C.N_TEST_POOL, ref_rows_per_model_target=sorted(set(n_ref.tolist())),
                         ok=all(v["ok"] for v in c1.values()) and len(pool_keys) == C.N_TEST_POOL),
             "C-2": dict(per_model_target=c2, b0_vs_pool=b0_diff, tol=C.TOL, ok=max(c2.values()) <= C.TOL and max(b0_diff.values()) <= C.TOL),
             "C-3": dict(n_units=len(units), want_units=160, unit_gates_ok=True, inner_scores_finite=score_ok, finite=finite,
                         ok=len(units) == 160 and score_ok and finite),
             "C-4": dict(selection_written_before_test_rows=c4_before, selection_sha256=sel_sha, selection_written=sel_time, ok=c4_before)}
    C.C_DIR.mkdir(parents=True, exist_ok=True)
    C.write_atomic(C_FAM, lambda p: fam.to_parquet(p, index=False))
    index = dict(path=str(C_FAM), sha256=C.sha256(C_FAM), n_rows=int(len(fam)), n_pairs=int(len(pool_keys)), models=C.FAM_MODELS, columns=FAM_COLUMNS,
                 chosen=chosen, note="kept in scratch, too large for git (DECISIONS)")
    C.write_json(C.RES / "C_fam_index.json", index)
    C.write_atomic(C.RES / "C_ref_espf.parquet", lambda p: ref.to_parquet(p, index=False))
    C.write_atomic(C.RES / "C_units.csv", U.to_csv(index=False))
    bad = [g for g, v in gates.items() if not v["ok"]]
    stop = bool(set(bad) & {"C-1", "C-2", "C-4"}) or not finite
    outs = ("C_selection.csv", "C_fam_index.json", "C_ref_espf.parquet", "C_units.csv")
    rep = dict(spec="docs/specs/ESPF.md 7", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), chosen=chosen, selection=S.to_dict("records"), models=C.FAM_MODELS, n_units=len(units),
               unit_seconds=dict(total=float(U.seconds.sum()), per_group=U.groupby("group").seconds.sum().to_dict(),
                                 per_model=U.groupby(["group", "model"]).seconds.sum().reset_index().assign(k=lambda d: d.group + "/" + d.model).set_index("k").seconds.to_dict()),
               hosts=sorted(U.host.dropna().unique().tolist()), r_report=dict(all_pass=r_rep.get("all_pass"), espb_ref=r_rep.get("espb_ref")),
               gates=gates, c_fam=index, outputs={str(C.RES / n): C.sha256(C.RES / n) for n in outs}, all_pass=not bad, failed=bad, stop=stop)
    C.write_json(C.RES / "C_report.json", rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, stop=stop, chosen=chosen, n_fam_rows=int(len(fam)), n_ref_rows=int(len(ref)),
                          **{g: v["ok"] for g, v in gates.items()}), indent=1))
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
