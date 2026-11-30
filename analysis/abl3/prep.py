#!/usr/bin/env python3
"""ABL3 Phase P (docs/specs/ABL3.md 5): the within-family pair pools of every fold.

    python prep.py            PYENV=espley (jobs/py.slurm, submitted from analysis/abl3), CPU

5-1  family key = (dipole, skeleton, series, cfg, orient, face, c3) of F_pairs_r.csv; each row's a_rxn and b_rxn join the
     row's family (the pair table is used only as the membership list) -> $AB/P/families.parquet (family, rxn_id).
5-2  fold k: training reactions = reactions of the T1__f<k>.json train pairs, test reactions = those of the test pairs.
     Per family, its reactions in the set sorted by rxn_id, every combination (a, b) with a < b; families merged, duplicates
     removed; targets = P_reactions.csv value(a) - value(b) for strain, inter, solv, barrier.
     -> $AB/P/fam_train_f<k>.parquet, fam_test_f<k>.parquet (a_rxn, b_rxn, core, strain, inter, solv, barrier, ref_pair_id,
     ref_sign, in_P_main), rows sorted by (a_rxn, b_rxn). ref_pair_id = the pair of F_pairs_r.csv with the same two reactions
     ("" if none), ref_sign = +1 when the pair table's direction (a = substituted, b = reference) is the pool's, -1 otherwise;
     in_P_main from S_folds_r.csv.
Gates P-1 .. P-5 (5-4) -> results/P_report.json; the sha256 and counts of the tables -> results/P_pools.json (registered in
Phase G). P-2 is reported (a different count is written to DECISIONS.md, not a STOP). Exit 0 = P-1, P-3, P-4, P-5 passed,
3 = STOP. An existing report with unchanged inputs and outputs is not rebuilt.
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
import ab_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import metrics as M  # noqa: E402

POOL_COLUMNS = ["a_rxn", "b_rxn", "core", "strain", "inter", "solv", "barrier", "ref_pair_id", "ref_sign", "in_P_main"]
STOP_GATES = ("P-1", "P-3", "P-4", "P-5")


def current() -> bool:
    """A finished Phase P (stop gates passed) whose recorded inputs and outputs are unchanged is not rebuilt."""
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


def family_key(frame: pd.DataFrame) -> pd.Series:
    """The 7-column family key as one string 'dipole/skeleton/series/cfg/orient/face/c3' (empty parts kept)."""
    parts = [frame[c].fillna("").astype(str) for c in C.FAMILY_KEY]
    key = parts[0]
    for p in parts[1:]:
        key = key + "/" + p
    return key


def families_of(pairs: pd.DataFrame) -> pd.DataFrame:
    """(family, rxn_id) membership table (5-1), sorted."""
    key = family_key(pairs)
    rows = pd.concat([pd.DataFrame(dict(family=key.to_numpy(), rxn_id=pairs.a_rxn.to_numpy(int))),
                      pd.DataFrame(dict(family=key.to_numpy(), rxn_id=pairs.b_rxn.to_numpy(int)))], ignore_index=True)
    return rows.drop_duplicates().sort_values(["family", "rxn_id"], kind="mergesort").reset_index(drop=True)


def all_pairs(families: pd.DataFrame, reactions: set) -> np.ndarray:
    """Every (a, b), a < b, of two reactions of ``reactions`` in a common family; duplicates removed; sorted. [n, 2]"""
    out = set()
    for _, members in families.groupby("family", sort=True).rxn_id:
        present = sorted(int(r) for r in members if int(r) in reactions)
        out.update(combinations(present, 2))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def pool_table(combos: np.ndarray, R: pd.DataFrame, ref_of: dict, in_main: dict) -> pd.DataFrame:
    a, b = combos[:, 0], combos[:, 1]
    values = R.loc[a, C.CHANNELS].to_numpy(float) - R.loc[b, C.CHANNELS].to_numpy(float)
    ref = [ref_of.get((x, y)) for x, y in zip(a.tolist(), b.tolist())]
    frame = pd.DataFrame(dict(a_rxn=a, b_rxn=b, core=R.loc[a, "core"].to_numpy(str)))
    for i, c in enumerate(C.CHANNELS):
        frame[c] = values[:, i]
    frame["ref_pair_id"] = [r[0] if r else "" for r in ref]
    frame["ref_sign"] = np.array([r[1] if r else 0.0 for r in ref], dtype=float)
    frame["in_P_main"] = np.array([bool(in_main.get(r[0], False)) if r else False for r in ref], dtype=bool)
    return frame[POOL_COLUMNS]


def main() -> int:
    if current():
        print(f"Phase P done ({C.P_REPORT}); not rebuilt")
        return 0
    t0 = time.time()
    P = pd.read_csv(C.PAIRS, dtype={"pair_id": str})
    S = pd.read_csv(C.S_FOLDS, dtype={"pair_id": str}, usecols=["pair_id", "fold_T1", "in_P_main"])
    pairs = P.merge(S, on="pair_id", how="left", validate="1:1").set_index("pair_id")
    R = pd.read_csv(C.P_REACTIONS).set_index("rxn_id")
    truth, _ = M.channel_truth(C.PAIRS)
    reactions_all = set(pairs.a_rxn.astype(int)) | set(pairs.b_rxn.astype(int))
    missing_r = sorted(reactions_all - set(R.index.astype(int)))
    if missing_r:
        raise SystemExit(f"STOP: {len(missing_r)} reactions without a P_reactions.csv row: {missing_r[:5]}")
    # 5-1 families
    fam = families_of(pairs)
    C.P_DIR.mkdir(parents=True, exist_ok=True)
    C.write_atomic(C.FAMILIES, lambda t, f=fam: f.to_parquet(t, index=False))
    sizes = fam.groupby("family").size()
    multi = fam.groupby("rxn_id").size()
    n_all_pairs = int(len(all_pairs(fam, reactions_all)))
    # reference pairs by reaction combination (ref_pair_id / ref_sign), duplicates reported
    ref_of, dup = {}, 0
    for q, a, b in zip(pairs.index, pairs.a_rxn.astype(int), pairs.b_rxn.astype(int)):
        key, sign = ((a, b), 1.0) if a < b else ((b, a), -1.0)
        if key in ref_of:
            dup += 1
            continue
        ref_of[key] = (q, sign)
    in_main = pairs.in_P_main.astype(bool).to_dict()
    units = {k: C.split_unit(k) for k in range(C.N_FOLDS)}
    ends = {q: (int(a), int(b)) for q, a, b in zip(pairs.index, pairs.a_rxn, pairs.b_rxn)}
    core_of_rxn = R.core.to_dict()
    p1, p2, p3, p4, p5, tables = {}, {}, {}, {}, {}, {}
    for k in range(C.N_FOLDS):
        u = units[k]
        train_rxn = {r for q in u["train"] for r in ends[q]}
        test_rxn = {r for q in u["test"] for r in ends[q]}
        p1[k] = dict(n_train=len(train_rxn), want_train=C.EXPECT_TRAIN_RXN[k], n_test=len(test_rxn), want_test=C.EXPECT_TEST_RXN[k],
                     disjoint=not (train_rxn & test_rxn), union=len(train_rxn | test_rxn),
                     ok=len(train_rxn) == C.EXPECT_TRAIN_RXN[k] and len(test_rxn) == C.EXPECT_TEST_RXN[k] and not (train_rxn & test_rxn)
                     and len(train_rxn | test_rxn) == C.N_REACTIONS)
        frames = {}
        for kind, rxns in (("train", train_rxn), ("test", test_rxn)):
            table = pool_table(all_pairs(fam, rxns), R, ref_of, in_main)
            path = C.pool_path(kind, k)
            C.write_atomic(path, lambda t, f=table: f.to_parquet(t, index=False))
            frames[kind] = table
            tables[path.name] = dict(path=str(path), sha256=C.sha256(path), n_rows=int(len(table)), n_with_ref=int((table.ref_pair_id != "").sum()),
                                     n_in_P_main=int(table.in_P_main.sum()), n_reactions=int(len(set(table.a_rxn) | set(table.b_rxn))))
        p2[k] = dict(n_train_pool=int(len(frames["train"])), want_train=C.EXPECT_TRAIN_POOL[k], n_test_pool=int(len(frames["test"])),
                     want_test=C.EXPECT_TEST_POOL[k])
        test = frames["test"]
        n_ref, n_main = int((test.ref_pair_id != "").sum()), int(test.in_P_main.sum())
        p3[k] = dict(n_test_pairs_with_ref=n_ref, want_ref=C.EXPECT_TEST_PAIRS[k], n_fold_test_pairs=len(u["test"]), n_in_P_main=n_main,
                     want_main=C.EXPECT_TEST_PMAIN[k], ok=n_ref == C.EXPECT_TEST_PAIRS[k] == len(u["test"]) and n_main == C.EXPECT_TEST_PMAIN[k])
        diffs = []
        for kind in ("train", "test"):
            with_ref = frames[kind][frames[kind].ref_pair_id != ""]
            rebuilt = with_ref[C.CHANNELS].to_numpy(float) * with_ref.ref_sign.to_numpy(float)[:, None]
            diffs.append(float(np.abs(rebuilt - truth.loc[with_ref.ref_pair_id, C.CHANNELS].to_numpy(float)).max()) if len(with_ref) else 0.0)
        p4[k] = dict(max_abs_train=diffs[0], max_abs_test=diffs[1], ok=max(diffs) <= C.POOL_TOL)
        train = frames["train"]
        same_core = bool((train.a_rxn.map(core_of_rxn) == train.b_rxn.map(core_of_rxn)).all())
        inner_train_rxn = {r for q in u["inner_train"] for r in ends[q]}
        inner_val_rxn = {r for q in u["inner_val"] for r in ends[q]}
        a_in_tr, b_in_tr = train.a_rxn.isin(inner_train_rxn), train.b_rxn.isin(inner_train_rxn)
        a_in_va, b_in_va = train.a_rxn.isin(inner_val_rxn), train.b_rxn.isin(inner_val_rxn)
        crossing = int(((a_in_tr & b_in_va) | (a_in_va & b_in_tr)).sum())
        n_pool_inner_train = int((a_in_tr & b_in_tr).sum())
        n_v_fam = int((a_in_va & b_in_va).sum())
        p5[k] = dict(same_core=same_core, crossing_rows=crossing, a_equals_b=int((train.a_rxn == train.b_rxn).sum()),
                     duplicates=int(train.duplicated(["a_rxn", "b_rxn"]).sum()), a_less_than_b=bool((train.a_rxn < train.b_rxn).all()),
                     n_inner_train_rxn=len(inner_train_rxn), n_inner_val_rxn=len(inner_val_rxn), inner_rxn_disjoint=not (inner_train_rxn & inner_val_rxn),
                     n_pool_inner_train=n_pool_inner_train, n_v_fam=n_v_fam,
                     test_same_core=bool((test.a_rxn.map(core_of_rxn) == test.b_rxn.map(core_of_rxn)).all()),
                     test_duplicates=int(test.duplicated(["a_rxn", "b_rxn"]).sum()),
                     ok=same_core and crossing == 0 and int((train.a_rxn == train.b_rxn).sum()) == 0 and int(train.duplicated(["a_rxn", "b_rxn"]).sum()) == 0
                     and bool((train.a_rxn < train.b_rxn).all()) and not (inner_train_rxn & inner_val_rxn))
    gates = {"P-1": dict(per_fold=p1, n_reactions=len(reactions_all), ok=all(v["ok"] for v in p1.values()) and len(reactions_all) == C.N_REACTIONS),
             "P-2": dict(per_fold=p2, matches_expected=bool(all(v["n_train_pool"] == v["want_train"] and v["n_test_pool"] == v["want_test"] for v in p2.values())),
                         ok=True, note="reported; a different count is recorded in DECISIONS.md (spec 5-4)"),
             "P-3": dict(per_fold=p3, ok=all(v["ok"] for v in p3.values())),
             "P-4": dict(per_fold=p4, tol=C.POOL_TOL, ok=all(v["ok"] for v in p4.values())),
             "P-5": dict(per_fold=p5, ok=all(v["ok"] for v in p5.values()))}
    families = dict(n_families=int(len(sizes)), want=C.EXPECT_FAMILIES, size_median=float(sizes.median()), size_max=int(sizes.max()),
                    n_reactions=int(fam.rxn_id.nunique()), n_reactions_in_two_families=int((multi >= 2).sum()),
                    n_all_pairs=n_all_pairs, want_all_pairs=C.EXPECT_ALL_PAIRS, duplicate_reaction_combinations_in_pair_table=dup,
                    matches_expected=bool(len(sizes) == C.EXPECT_FAMILIES and n_all_pairs == C.EXPECT_ALL_PAIRS))
    C.write_json(C.P_POOLS, dict(spec="docs/specs/ABL3.md 5", key=C.FAMILY_KEY, rule="per family, reactions of the set sorted by rxn_id, all "
                                 "(a, b) with a < b; families merged, duplicates removed; targets = P_reactions value(a) - value(b)",
                                 families=dict(path=str(C.FAMILIES), sha256=C.sha256(C.FAMILIES), **families), tables=tables))
    bad = [g for g, v in gates.items() if not v["ok"]]
    outputs = {str(p): C.sha256(p) for p in C.p_outputs()}
    rep = dict(spec="docs/specs/ABL3.md 5", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), versions={k: _version(k) for k in ("numpy", "pandas", "pyarrow", "fastparquet")},
               inputs={str(p): C.sha256(p) for p in (C.PAIRS, C.S_FOLDS, C.P_REACTIONS) + tuple(C.SPLIT_DIR / f"T1__f{k}.json" for k in range(C.N_FOLDS))},
               families=families, tables=tables, gates=gates, outputs=outputs, all_pass=not bad, failed=bad,
               stop=bool(set(bad) & set(STOP_GATES)), note="P-1, P-3, P-4, P-5 stop everything; P-2 is reported")
    C.write_json(C.P_REPORT, rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, stop=rep["stop"], **{g: v["ok"] for g, v in gates.items()},
                          families={k: families[k] for k in ("n_families", "size_median", "size_max", "n_reactions_in_two_families", "n_all_pairs", "matches_expected")},
                          P2={k: (v["n_train_pool"], v["n_test_pool"]) for k, v in p2.items()}, P2_matches=gates["P-2"]["matches_expected"],
                          P3={k: (v["n_test_pairs_with_ref"], v["n_in_P_main"]) for k, v in p3.items()},
                          P4={k: max(v["max_abs_train"], v["max_abs_test"]) for k, v in p4.items()},
                          P5={k: (v["crossing_rows"], v["n_pool_inner_train"], v["n_v_fam"]) for k, v in p5.items()}), indent=1, default=str))
    return 3 if rep["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
