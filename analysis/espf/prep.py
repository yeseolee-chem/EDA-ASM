#!/usr/bin/env python3
"""ESPF Phase P (docs/specs/ESPF.md 3): the data tables are abl3's pools and ESPB's features; this checks them and fixes the
fit table.

    python prep.py            PYENV=espley (jobs/py.slurm, submitted from analysis/espf), CPU

Gates P-1 .. P-7 -> results/P_report.json; results/P_fits.csv (P-6: per fold k and fit j = 0-3 inner, 4 final, 5 S-2: N_fit,
pool rows, kernel sample size m and the sha256 of the sample positions, V_fam rows; the NN tune validation sample too).
The sample rules are ef_common.kernel_sample / fit_rows, shared with ef_train.py (A-6 compares against this table).
An existing report with unchanged inputs and outputs is not rebuilt. Exit 0 pass, 3 = STOP (P-1 .. P-5, P-7).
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

C.path_setup()
from gnn3 import metrics as M  # noqa: E402

STOP_GATES = ("P-1", "P-2", "P-3", "P-4", "P-5", "P-7")


def current() -> bool:
    if not C.P_REPORT.is_file():
        return False
    rep = C.read_json(C.P_REPORT)
    unchanged = all(Path(p).is_file() and C.sha256(p) == s for d in ("inputs", "outputs") for p, s in rep.get(d, {}).items())
    return all(rep.get("gates", {}).get(g, {}).get("ok") for g in STOP_GATES) and bool(rep.get("outputs")) and unchanged


def _version(name: str):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    if current():
        print(f"Phase P done ({C.P_REPORT}); not rebuilt")
        return 0
    t0 = time.time()
    R = pd.read_csv(C.P_REACTIONS).set_index("rxn_id")
    inner = pd.read_csv(C.P_INNER)
    truth, _ = M.channel_truth(C.PAIRS)
    pairs = pd.read_csv(C.PAIRS, usecols=["pair_id", "a_rxn", "b_rxn"], dtype={"pair_id": str}).set_index("pair_id")
    gates, fits, p1, p2, p3, p4, p5 = {}, [], {}, {}, {}, {}, {}
    totals = dict(test_pool=0, in_P_main=0)
    cfam = pd.read_parquet(C.AB_C_FAM, columns=["a_rxn", "b_rxn", "fold", "model", "target", "y"],
                           filters=[("model", "in", [C.BASE, C.REF])])
    for k in range(C.N_FOLDS):
        T, E = pd.read_parquet(C.pool_path("train", k)), pd.read_parquet(C.pool_path("test", k))
        rtr = set(T.a_rxn.astype(int)) | set(T.b_rxn.astype(int))
        rte = set(E.a_rxn.astype(int)) | set(E.b_rxn.astype(int))
        p1[k] = dict(n_train_rxn=len(rtr), want_train_rxn=C.EXPECT_TRAIN_RXN[k], n_test_rxn=len(rte), want_test_rxn=C.EXPECT_TEST_RXN[k],
                     n_train_pool=int(len(T)), want_train_pool=C.EXPECT_TRAIN_POOL[k], n_test_pool=int(len(E)), want_test_pool=C.EXPECT_TEST_POOL[k],
                     disjoint=not (rtr & rte))
        p1[k]["ok"] = (p1[k]["n_train_rxn"] == p1[k]["want_train_rxn"] and p1[k]["n_test_rxn"] == p1[k]["want_test_rxn"]
                       and p1[k]["n_train_pool"] == p1[k]["want_train_pool"] and p1[k]["n_test_pool"] == p1[k]["want_test_pool"] and p1[k]["disjoint"])
        # P-2 targets = P_reactions a - b
        diff = 0.0
        for table in (T, E):
            a, b = table.a_rxn.to_numpy(int), table.b_rxn.to_numpy(int)
            rebuilt = R.loc[a, C.CHANNELS].to_numpy(float) - R.loc[b, C.CHANNELS].to_numpy(float)
            diff = max(diff, float(np.abs(rebuilt - table[C.CHANNELS].to_numpy(float)).max()))
        p2[k] = dict(max_abs=diff, ok=diff <= C.TOL)
        # P-3 inner folds (core -> j) and P-6 fit table
        jmap = inner[inner.outer_fold == k].set_index("core").inner_fold
        ci = T.core.map(jmap)
        if ci.isna().any():
            raise SystemExit(f"STOP (P-3): fold {k}: {int(ci.isna().sum())} pool rows whose core has no inner fold")
        ci = ci.to_numpy(int)
        rxn_j = {}
        for r, j in zip(np.r_[T.a_rxn.to_numpy(int), T.b_rxn.to_numpy(int)], np.r_[ci, ci]):
            rxn_j.setdefault(int(r), set()).add(int(j))
        multi = sum(len(v) > 1 for v in rxn_j.values())
        unit = C.split_unit(k)
        # the first inner split of ESPB / B0 = the T1 json's inner_val pairs: their reactions' cores must be inner fold 0
        val0_rxn = {int(r) for q in unit["inner_val"] for r in pairs.loc[q, ["a_rxn", "b_rxn"]]}
        val0_cores = set(R.loc[sorted(val0_rxn), "core"].astype(str))
        fold0_cores = set(jmap[jmap == 0].index.astype(str))
        per_j = {}
        for j in range(C.N_INNER):
            rows, val = C.fit_rows(ci, j)
            r_in = set(T.a_rxn.to_numpy()[rows].astype(int)) | set(T.b_rxn.to_numpy()[rows].astype(int))
            r_val = set(T.a_rxn.to_numpy()[val].astype(int)) | set(T.b_rxn.to_numpy()[val].astype(int))
            per_j[j] = dict(n_inner_train_rxn=len(r_in), n_val_rxn=len(r_val), overlap=len(r_in & r_val), n_pool=int(len(rows)), n_vfam=int(len(val)))
            if j == 0:
                per_j[j].update(first_val_cores_equal_T1=fold0_cores == val0_cores, n_T1_inner_val_rxn=len(val0_rxn),
                                n_T1_inner_val_rxn_in_V_fam=len(val0_rxn & r_val), n_V_fam_rxn_not_in_T1=len(r_val - val0_rxn))
        crossing = multi                                                  # a reaction in two inner folds = a row across them
        p3[k] = dict(per_j=per_j, reactions_in_two_inner_folds=crossing,
                     ok=all(v["overlap"] == 0 for v in per_j.values()) and crossing == 0 and per_j[0]["first_val_cores_equal_T1"])
        for j in range(C.S2_J + 1):
            rows, val = C.fit_rows(ci, j)
            n_fit = C.n_reactions(T.a_rxn.to_numpy()[rows], T.b_rxn.to_numpy()[rows])
            size = 2 * n_fit if j == C.S2_J else n_fit
            sample = C.kernel_sample(k, j, len(rows), size)
            row = dict(fold=k, j=j, kind={C.FINAL_J: "final", C.S2_J: "s2"}.get(j, "inner"), n_fit=n_fit, m_pool=int(len(rows)),
                       m_sample=int(len(sample)), sample_sha256=C.sample_sha(sample), n_vfam=0 if val is None else int(len(val)),
                       tune_val_sha256="")
            if j == 0:
                rv = C.sample_rng(k, 0, C.TUNE_VAL_TAG).choice(len(val), size=min(C.TUNE_VAL_N, len(val)), replace=False)
                row["tune_val_sha256"] = C.sample_sha(np.sort(rv))
                row["n_tune_val"] = int(len(rv))
            fits.append(row)
        # P-4 reference rows of the test pool
        ref = E[E.ref_pair_id.fillna("") != ""]
        rebuilt = ref[C.CHANNELS].to_numpy(float) * ref.ref_sign.to_numpy(float)[:, None]
        d4 = float(np.abs(rebuilt - truth.loc[ref.ref_pair_id.astype(str), C.CHANNELS].to_numpy(float)).max()) if len(ref) else 0.0
        p4[k] = dict(n_ref=int(len(ref)), n_in_P_main=int(E.in_P_main.sum()), max_abs=d4, ok=d4 <= C.TOL)
        totals["test_pool"] += int(len(E))
        totals["in_P_main"] += int(E.in_P_main.sum())
        # P-5 abl3 C_fam rows of B0 / REF
        per_model = {}
        for m in (C.BASE, C.REF):
            d = cfam[(cfam.model == m) & (cfam.fold == k)]
            merged = d.merge(E[["a_rxn", "b_rxn"] + C.CHANNELS], on=["a_rxn", "b_rxn"], how="left", validate="m:1")
            tcol = merged.target.map({t: i for i, t in enumerate(C.CHANNELS)}).to_numpy(int)
            ypool = merged[C.CHANNELS].to_numpy(float)[np.arange(len(merged)), tcol] if len(merged) else np.zeros(0)
            per_model[m] = dict(n_rows=int(len(d)), want=int(len(E)) * len(C.CHANNELS),
                                y_max_abs=float(np.abs(merged.y.to_numpy(float) - ypool).max()) if len(merged) else float("inf"))
        p5[k] = dict(per_model=per_model, ok=all(v["n_rows"] == v["want"] and v["y_max_abs"] <= C.TOL for v in per_model.values()))
        print(f"fold {k}: P-1 {p1[k]['ok']} P-2 {p2[k]['ok']} P-3 {p3[k]['ok']} P-4 {p4[k]['ok']} P-5 {p5[k]['ok']}", flush=True)
    # P-7 E-A per-reaction test predictions cover every test reaction x 5 models x 5 targets
    rx = pd.read_parquet(C.ESPB_C_REACTIONS, columns=["rxn_id", "fold", "model", "target"])
    test_rxn = {k: (set(pd.read_parquet(C.pool_path("test", k), columns=["a_rxn"]).a_rxn.astype(int))
                    | set(pd.read_parquet(C.pool_path("test", k), columns=["b_rxn"]).b_rxn.astype(int))) for k in range(C.N_FOLDS)}
    p7 = {}
    for m in C.MODELS:
        for t in C.TARGETS_EA:
            d = rx[(rx.model == m) & (rx.target == t)]
            have = {k: set(d.loc[d.fold == k, "rxn_id"].astype(int)) for k in range(C.N_FOLDS)}
            p7[f"{m}/{t}"] = dict(n=int(len(d)), covers=all(test_rxn[k] <= have[k] for k in range(C.N_FOLDS)))
    n_test_rxn = sum(len(v) for v in test_rxn.values())
    gates["P-1"] = dict(per_fold=p1, total_test_pool=totals["test_pool"], want_total=C.N_TEST_POOL,
                        ok=all(v["ok"] for v in p1.values()) and totals["test_pool"] == C.N_TEST_POOL)
    gates["P-2"] = dict(per_fold=p2, tol=C.TOL, ok=all(v["ok"] for v in p2.values()))
    gates["P-3"] = dict(per_fold=p3, ok=all(v["ok"] for v in p3.values()))
    gates["P-4"] = dict(per_fold=p4, in_P_main_total=totals["in_P_main"], want=C.P_MAIN_N, tol=C.TOL,
                        ok=all(v["ok"] for v in p4.values()) and totals["in_P_main"] == C.P_MAIN_N)
    gates["P-5"] = dict(per_fold=p5, ok=all(v["ok"] for v in p5.values()))
    gates["P-6"] = dict(n_fits=len(fits), ok=True, note="reported: results/P_fits.csv")
    gates["P-7"] = dict(per_unit=p7, n_test_reactions=n_test_rxn, want=C.N_TEST_RXN, ok=all(v["covers"] for v in p7.values()) and n_test_rxn == C.N_TEST_RXN)
    F = pd.DataFrame(fits)
    C.write_atomic(C.P_FITS, F.to_csv(index=False))
    bad = [g for g, v in gates.items() if not v["ok"]]
    rep = dict(spec="docs/specs/ESPF.md 3", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), versions={k: _version(k) for k in ("numpy", "pandas", "pyarrow", "scikit-learn")},
               rules=dict(sample_seed=C.SAMPLE_SEED, final_j=C.FINAL_J, s2_j=C.S2_J, tune_val=[C.TUNE_VAL_N, C.TUNE_VAL_TAG]),
               inputs={str(p): C.sha256(p) for p in [C.pool_path(kind, k) for k in range(C.N_FOLDS) for kind in ("train", "test")]
                       + [C.P_REACTIONS, C.P_INNER, C.PAIRS, C.ESPB_C_REACTIONS, C.AB_C_FAM]},
               fits_summary={f"f{r['fold']}_j{r['j']}": dict(n_fit=r["n_fit"], m_pool=r["m_pool"], m_sample=r["m_sample"], n_vfam=r["n_vfam"]) for r in fits},
               gates=gates, outputs={str(C.P_FITS): C.sha256(C.P_FITS)}, all_pass=not bad, failed=bad, stop=bool(set(bad) & set(STOP_GATES)))
    C.write_json(C.P_REPORT, rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, stop=rep["stop"], **{g: v["ok"] for g, v in gates.items()},
                          P2={k: v["max_abs"] for k, v in p2.items()}, P4={k: (v["n_ref"], v["n_in_P_main"]) for k, v in p4.items()},
                          fits={f"f{r['fold']}_j{r['j']}": (r["n_fit"], r["m_pool"], r["m_sample"], r["n_vfam"]) for r in fits}), indent=1, default=str))
    return 3 if rep["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
