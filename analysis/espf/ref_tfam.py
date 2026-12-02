#!/usr/bin/env python3
"""ESPF Phase R (docs/specs/ESPF.md 5): the T_fam (every test-pool pair) predictions of the existing ESPB candidates.

    python ref_tfam.py run <i> <n>      # slice i of n of the 60 E-B refits (SVR / KRR / Ridge x 4 targets x 5 folds); slice 0
                                        # also writes the E-A pair differences (cheap)                 env_espley, CPU
    python ref_tfam.py merge            # $EF/R/espb_tfam.parquet + results/R_report.json (gates R-1 .. R-4)
    python ref_tfam.py list

Nothing is trained anew. E-A: the stored per-reaction test predictions of $EB/units/EA (role == test; NN per seed) give
f(a) - f(b) on every test-pool pair (strain = d1 + d2). E-B Ridge / KRR / SVR: analysis/espb/eb_train (imported read only;
its module-level code only sets paths) is run again on the same reference training pairs with the chosen cell of
$EB/units/EB/<model>__<target>__f<k>.json: eb_train.fit_final itself gives the reference-pair test predictions, which
must equal the stored ones (R-1, 1e-6 kcal/mol); a replica of the same fit (the original Scale / dist3 / kern / sklearn
calls, model object kept) then predicts the test pool in chunks of 20,000 pairs, after its own reference-pair predictions
were checked against fit_final's (<= 1e-9; DECISIONS). E-B NN: not reproduced (spec 0-4). ESPB-REF = the candidate chosen
per target in analysis/espb/results/C_selection.csv (read, not coded). Gates R-1 .. R-4 (spec 5). Idempotent per unit
($EF/R/<name>.parquet + .json with the input fingerprint). ESPF_SMOKE=1: barrier fold 0 only, into $EF/smoke/R, no gate.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ef_common as C  # noqa: E402

C.path_setup()
import eb_train as EB  # noqa: E402  (analysis/espb, read only)

CODE_VERSION = "espf-r-1"
SMOKE = os.environ.get("ESPF_SMOKE") == "1"
R_DIR = (C.EF / "smoke" / "R") if SMOKE else C.R_DIR
R_PARQUET = (R_DIR / "espb_tfam.parquet") if SMOKE else C.R_PARQUET
R1_TOL, R3_TOL, REPLICA_TOL = 1e-6, 1e-9, 1e-9
_C = {}


def unit_list():
    us = [dict(model=m, target=t, fold=k) for m in ["SVR", "KRR", "Ridge"] for t in C.CHANNELS for k in range(C.N_FOLDS)]
    return [u for u in us if u["target"] == "barrier" and u["fold"] == 0] if SMOKE else us


def uname(u):
    return f"eb_{u['model']}__{u['target']}__f{u['fold']}"


def test_pool(k):
    if ("E", k) not in _C:
        _C[("E", k)] = pd.read_parquet(C.pool_path("test", k))
    return _C[("E", k)]


def versions():
    from importlib.metadata import version
    return {k: version(k) for k in ("scikit-learn", "numpy", "pandas")}


def fingerprint(u, rec):
    return hashlib.sha256(json.dumps(dict(u=u, espb_fingerprint=rec["fingerprint"], best=rec["best_params"], code=CODE_VERSION,
                                          pool=C.sha256(C.pool_path("test", u["fold"])), x46=C.sha256(C.X46), versions=versions()),
                                     sort_keys=True).encode()).hexdigest()


def chunks(g, a, b):
    return np.concatenate([np.asarray(g(a[i:i + C.CHUNK], b[i:i + C.CHUNK]), float) for i in range(0, len(a), C.CHUNK)]) if len(a) else np.zeros(0)


# ================================================================ E-B: the original fit_final + a replica that keeps the model
def refit_pool(u, best):
    """(fit_final's reference-pair test predictions, the replica's, pool predictions, M-1 on 200 pool pairs, te index)."""
    eu = dict(arm="EB", model=u["model"], target=u["target"], fold=u["fold"])
    tr, te = EB.masks(eu)
    gte_orig, _, anti_orig, _ = EB.fit_final(eu, tr, te, best)                 # the original function, unchanged
    sc, (zd, zm, ys, ytr), (td, tm) = EB.prep(tr, te, eu)                       # replica: same calls as fit_final
    X = EB.data()[1]
    E = test_pool(u["fold"])
    pd_, pm_ = sc.z(X.loc[E.a_rxn].to_numpy(float), X.loc[E.b_rxn].to_numpy(float))
    if u["model"] == "Ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=best["alpha"], fit_intercept=False).fit(zd, ys)
        g = lambda a, b: m.predict(a)                                # noqa: E731
    else:
        Dtr = EB.dist3(zd, zm, zd, zm)
        K = EB.kern(Dtr, best["gamma_delta"], best["gamma_xbar"])
        if u["model"] == "KRR":
            from sklearn.kernel_ridge import KernelRidge
            m = KernelRidge(alpha=best["alpha"], kernel="precomputed").fit(K, ys)
            g = lambda a, b: m.predict(EB.kern(EB.dist3(a, b, zd, zm), best["gamma_delta"], best["gamma_xbar"]))   # noqa: E731
        else:
            from sklearn.svm import SVR
            m = SVR(kernel="precomputed", C=best["C"], epsilon=best["epsilon"], cache_size=2000).fit(
                np.block([[K, -K], [-K, K]]), np.r_[ys, -ys])

            def g(a, b):
                Ka = EB.kern(EB.dist3(a, b, zd, zm), best["gamma_delta"], best["gamma_xbar"])
                return 0.5 * (m.predict(np.c_[Ka, -Ka]) - m.predict(np.c_[-Ka, Ka]))
    gte = chunks(g, td, tm) * sc.sy
    gpool = chunks(g, pd_, pm_) * sc.sy
    rng = np.random.default_rng(C.SEED + int(hashlib.sha256(uname(u).encode()).hexdigest()[:8], 16) % 10**6)
    kk = rng.choice(len(pd_), size=min(C.ANTISYM_N, len(pd_)), replace=False)
    anti = np.abs(g(pd_[kk], pm_[kk]) + g(-pd_[kk], pm_[kk])) * sc.sy
    zero = np.abs(g(np.zeros_like(pd_[kk]), pm_[kk])) * sc.sy
    return gte_orig, gte, gpool, dict(max_sum=float(anti.max()), max_zero=float(zero.max()), n=int(len(kk)), fit_final_te=anti_orig), te


def run_eb_unit(u):
    rec = C.read_json(C.UNITS_EB / f"{u['model']}__{u['target']}__f{u['fold']}.json")
    fp = fingerprint(u, rec)
    out_json = R_DIR / f"{uname(u)}.json"
    if out_json.is_file() and out_json.with_suffix(".parquet").is_file():
        old = C.read_json(out_json)
        if old.get("fingerprint") == fp:
            if not (old.get("r1_ok", False) and old.get("replica_ok", False)):
                raise SystemExit(f"STOP (R-1): {out_json.name} records a failed reproduction (cached failure)")
            return "cached"
        raise SystemExit(f"STOP: {out_json.name} was made from other inputs; move it away")
    t0 = time.time()
    gte_orig, gte, gpool, anti, te = refit_pool(u, rec["best_params"])
    stored = pd.read_parquet(C.UNITS_EB / f"{u['model']}__{u['target']}__f{u['fold']}.parquet")
    S = EB.data()[0]
    if list(stored.pair_id.astype(str)) != list(S.loc[te, "pair_id"].astype(str)):
        raise SystemExit(f"STOP (R-1): {uname(u)}: stored pair order differs from the split test list")
    r1 = float(np.abs(stored.yhat.to_numpy(float) - gte_orig).max())
    replica = float(np.abs(gte - gte_orig).max())
    E = test_pool(u["fold"])
    pred = pd.DataFrame(dict(a_rxn=E.a_rxn.to_numpy(int), b_rxn=E.b_rxn.to_numpy(int), fold=u["fold"], model=C.model_name("EB", u["model"]),
                             target=u["target"], y=E[u["target"]].to_numpy(float), yhat=gpool, yhat_seed_sd=0.0))
    C.write_atomic(out_json.with_suffix(".parquet"), lambda p: pred.to_parquet(p, index=False))
    C.write_json(out_json, dict(u, name=uname(u), fingerprint=fp, best_params=rec["best_params"], r1_max_abs=r1, r1_ok=r1 <= R1_TOL,
                                replica_max_abs=replica, replica_ok=replica <= REPLICA_TOL, antisym=anti, n_pool=int(len(E)),
                                finite=bool(np.isfinite(gpool).all()), seconds=time.time() - t0, host=os.uname().nodename,
                                versions=versions(), code=CODE_VERSION, smoke=SMOKE))
    if r1 > R1_TOL:
        raise SystemExit(f"STOP (R-1): {uname(u)}: max |fit_final - stored| = {r1:.3e} > {R1_TOL}")
    if replica > REPLICA_TOL:
        raise SystemExit(f"STOP (R-1): {uname(u)}: replica differs from fit_final by {replica:.3e} > {REPLICA_TOL}")
    return f"done R-1 {r1:.1e} replica {replica:.1e}"


# ================================================================ E-A pair differences from the stored per-reaction predictions
def ea_predictions(k):
    """Every E-A candidate's pool-pair ΔΔ of fold k (per seed for NN) -> one frame (a_rxn, b_rxn, fold, model, target, y, yhat, yhat_seed_sd)."""
    E = test_pool(k)
    out = []
    for m in C.MODELS:
        parts = {t: pd.read_parquet(C.UNITS_EA / f"{m}__{t}__f{k}.parquet", filters=[("role", "==", "test")]).set_index("rxn_id") for t in C.TARGETS_EA}
        cols = [f"yhat_s{s}" for s in C.NN_FINAL_SEEDS] if m.startswith("NN") else ["yhat"]
        for c in C.CHANNELS:
            f = sum(parts[p][cols] for p in C.EA_PARTS[c])
            dd = f.loc[E.a_rxn].to_numpy(float) - f.loc[E.b_rxn].to_numpy(float)
            out.append(pd.DataFrame(dict(a_rxn=E.a_rxn.to_numpy(int), b_rxn=E.b_rxn.to_numpy(int), fold=k, model=C.model_name("EA", m), target=c,
                                         y=E[c].to_numpy(float), yhat=dd.mean(axis=1), yhat_seed_sd=dd.std(axis=1) if dd.shape[1] > 1 else 0.0)))
    return pd.concat(out, ignore_index=True)


def run_ea():
    path = R_DIR / "ea_pairs.parquet"
    folds = [0] if SMOKE else list(range(C.N_FOLDS))
    fp = hashlib.sha256(json.dumps(dict(code=CODE_VERSION, folds=folds, pools={k: C.sha256(C.pool_path("test", k)) for k in folds},
                                        ea_units={f"{m}__{t}__f{k}": C.sha256(C.UNITS_EA / f"{m}__{t}__f{k}.parquet")
                                                  for m in C.MODELS for t in C.TARGETS_EA for k in folds}), sort_keys=True).encode()).hexdigest()
    meta = path.with_suffix(".json")
    if path.is_file() and meta.is_file() and C.read_json(meta).get("fingerprint") == fp:
        if not C.read_json(meta).get("r3", {}).get("ok"):
            raise SystemExit("STOP (R-3): ea_pairs.json records a failed check (cached failure)")
        return "cached"
    t0 = time.time()
    frame = pd.concat([ea_predictions(k) for k in folds], ignore_index=True)
    # R-3: narrowed to the reference pairs and turned to the pair-table direction = ESPB's C_predictions E-A rows
    cp = pd.read_parquet(C.ESPB_C_PREDICTIONS)
    cp = cp[(cp.arm == "EA") & cp.fold.isin(folds)].copy()
    cp["model"] = ["EA-" + m for m in cp.model]
    cp["pair_id"] = cp.pair_id.astype(str)
    E = pd.concat([test_pool(k).assign(fold=k) for k in folds], ignore_index=True)
    ref = E[E.ref_pair_id.fillna("") != ""][["a_rxn", "b_rxn", "fold", "ref_pair_id", "ref_sign"]]
    narrowed = frame.merge(ref, on=["a_rxn", "b_rxn", "fold"], how="inner")
    narrowed["pair_id"] = narrowed.ref_pair_id.astype(str)
    merged = narrowed.merge(cp[["pair_id", "model", "target", "yhat", "yhat_seed_sd"]], on=["pair_id", "model", "target"], suffixes=("", "_espb"), validate="1:1")
    r3 = dict(n=int(len(merged)), want=int(len(cp)), yhat_max_abs=float(np.abs(merged.yhat * merged.ref_sign - merged.yhat_espb).max()),
              sd_max_abs=float(np.abs(merged.yhat_seed_sd - merged.yhat_seed_sd_espb).max()))
    r3["ok"] = bool(r3["n"] == r3["want"] and r3["yhat_max_abs"] <= R3_TOL and r3["sd_max_abs"] <= R3_TOL)
    C.write_atomic(path, lambda p: frame.to_parquet(p, index=False))
    C.write_json(meta, dict(fingerprint=fp, n_rows=int(len(frame)), r3=r3, finite=bool(np.isfinite(frame[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all()),
                            seconds=time.time() - t0, code=CODE_VERSION, smoke=SMOKE))
    if not r3["ok"]:
        raise SystemExit(f"STOP (R-3): E-A pair predictions differ from ESPB C_predictions: {r3}")
    return f"done R-3 {r3['yhat_max_abs']:.1e} ({time.time() - t0:.0f} s)"


def _worker(u):
    t0 = time.time()
    try:
        return uname(u), run_eb_unit(u), time.time() - t0
    except SystemExit as e:
        return uname(u), f"STOP {e.code}", time.time() - t0


def cmd_run(i, n):
    if not SMOKE:
        prereg = C.espf_module("prereg")                                         # analysis/espf/prereg.py, not analysis/espb's
        prereg.gate()
        print(f"  pre-registration gate ok ({prereg.__file__})", flush=True)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    R_DIR.mkdir(parents=True, exist_ok=True)
    us = unit_list()[i::n]
    workers = int(os.environ.get("ESPF_WORKERS", "1"))
    print(f"[R {i}/{n}] {len(us)} E-B refits, {workers} workers, smoke {SMOKE}; {versions()}", flush=True)
    stop = []
    if i == 0:
        try:
            print(f"  ea_pairs: {run_ea()}", flush=True)
        except SystemExit as e:
            print(f"  ea_pairs: STOP {e.code}", flush=True)
            stop.append("ea")
    if workers == 1:
        for u in us:
            nm, st, dt = _worker(u)
            print(f"  {nm}: {st} ({dt:.0f} s)", flush=True)
            if st.startswith("STOP"):
                stop.append(nm)
                break
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_worker, u) for u in us]
            for fu in as_completed(futs):
                nm, st, dt = fu.result()
                print(f"  {nm}: {st} ({dt:.0f} s)", flush=True)
                if st.startswith("STOP"):
                    stop.append(nm)
                    ex.shutdown(wait=True, cancel_futures=True)
                    break
    return 3 if stop else 0


def cmd_merge():
    """espb_tfam.parquet = E-A pairs + E-B refits + ESPB-REF rows; gates R-1 .. R-4 -> results/R_report.json."""
    t0 = time.time()
    missing = [uname(u) for u in unit_list() if not (R_DIR / f"{uname(u)}.parquet").is_file()]
    if not (R_DIR / "ea_pairs.parquet").is_file():
        missing.append("ea_pairs")
    if missing:
        C.write_json(C.RES / "R_report.json", dict(all_pass=False, failed=["units missing"], missing=missing[:30]))
        print(f"{len(missing)} R units missing (exit 2): {missing[:10]}")
        return 2
    ea_meta = C.read_json(R_DIR / "ea_pairs.json")
    frames = [pd.read_parquet(R_DIR / "ea_pairs.parquet")]
    r1, r4, secs = {}, {}, 0.0
    for u in unit_list():
        rec = C.read_json(R_DIR / f"{uname(u)}.json")
        r1[uname(u)] = dict(max_abs=rec["r1_max_abs"], ok=rec["r1_ok"], replica_max_abs=rec["replica_max_abs"], replica_ok=rec["replica_ok"])
        r4[uname(u)] = dict({k: v for k, v in rec["antisym"].items() if k != "fit_final_te"}, finite=rec["finite"],
                            ok=rec["finite"] and rec["antisym"]["max_sum"] <= C.ANTISYM_TOL and rec["antisym"]["max_zero"] <= C.ANTISYM_TOL)
        secs += rec["seconds"]
        frames.append(pd.read_parquet(R_DIR / f"{uname(u)}.parquet"))
    all_ = pd.concat(frames, ignore_index=True)
    sel = pd.read_csv(C.ESPB_C_SELECTION)
    chosen = sel[sel.chosen].set_index("target").candidate.to_dict()           # e.g. {"strain": "EB-SVR", ...}
    produced = sorted(all_.model.unique())
    r2 = dict(chosen=chosen, produced=produced, ok=all(c in produced for c in chosen.values()))
    if not r2["ok"]:
        C.write_json(C.RES / "R_report.json", dict(all_pass=False, failed=["R-2"], gates={"R-2": r2}))
        print(f"STOP (R-2): a chosen ESPB candidate has no T_fam predictions: {r2}")
        return 3
    ref_rows = pd.concat([all_[(all_.target == t) & (all_.model == chosen[t])] for t in C.CHANNELS], ignore_index=True).assign(model=C.ESPB_REF)
    out = pd.concat([all_, ref_rows], ignore_index=True)
    finite = bool(np.isfinite(out[["y", "yhat", "yhat_seed_sd"]].to_numpy(float)).all())
    gates = {"R-1": dict(per_unit=r1, tol=R1_TOL, max_abs=max(v["max_abs"] for v in r1.values()), replica_max_abs=max(v["replica_max_abs"] for v in r1.values()),
                         ok=all(v["ok"] and v["replica_ok"] for v in r1.values())),
             "R-2": r2, "R-3": dict(ea_meta["r3"], tol=R3_TOL),
             "R-4": dict(per_unit=r4, ea_antisymmetric_by_construction=True, finite=finite, ok=all(v["ok"] for v in r4.values()) and finite)}
    R_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    C.write_atomic(R_PARQUET, lambda p: out.to_parquet(p, index=False))
    bad = [g for g, v in gates.items() if not v["ok"]]
    rep = dict(spec="docs/specs/ESPF.md 5", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), n_rows=int(len(out)), models=sorted(out.model.unique().tolist()), espb_ref=chosen,
               refit_seconds_total=secs, ea_seconds=ea_meta.get("seconds"), n_units=len(unit_list()), smoke=SMOKE,
               output=dict(path=str(R_PARQUET), sha256=C.sha256(R_PARQUET)), gates=gates, all_pass=not bad, failed=bad)
    C.write_json(C.RES / "R_report.json", rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, espb_ref=chosen, R1_max=gates["R-1"]["max_abs"], R3=ea_meta["r3"]), indent=1))
    return 0 if not bad else 3


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "run":
        sys.exit(cmd_run(int(a[1]), int(a[2])))
    if cmd == "merge":
        sys.exit(cmd_merge())
    if cmd == "list":
        for u in unit_list():
            print(uname(u))
        sys.exit(0)
    raise SystemExit(__doc__)
