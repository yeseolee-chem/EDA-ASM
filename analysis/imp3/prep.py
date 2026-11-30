#!/usr/bin/env python3
"""IMP3 Phase P (docs/specs/IMP3.md 4): the AP extra-pair tables and the LC splits.

    python prep.py            PYENV=espley (jobs/py.slurm, submitted from analysis/imp3), CPU

4-1  $IM/P/ap_pairs_f<k>.parquet: the training pairs of fold k (T1__f<k>.json train list) grouped by (fam, b_rxn); for
     every two pairs p < q (pair_id order) of a group one extra pair a = a_rxn(p), b = a_rxn(q) with the 4 targets
     target(p) - target(q) (targets = gnn3.channels.labels_to_channels of the dd_ labels, as PairDataset).
     Columns p_pair_id, q_pair_id, a_rxn, b_rxn, fam, core, strain, inter, solv, barrier; rows sorted by (p, q).
4-2  results/lc_splits/LC<pp>_r<r>__f<k>.json: C_k = the training cores of fold k sorted by name; permutation with
     np.random.default_rng(20261130 + 100 k + r); the first n_f = floor(f |C_k| + 0.5) cores; train = their pairs
     (pair_id order), test = the T1 test list, inner = first GroupKFold(4, core) split of train.
Gates P-1 .. P-7 -> results/P_report.json (P-2 is reported; a different count is written down, not a STOP).
An existing report with unchanged inputs and outputs is not rebuilt. Exit 0 = P-1 passed (all_pass tells whether every
gate passed; a failed arm gate only lists that arm in arms_stopped: P-3 / P-4 -> AP, P-5 .. P-7 -> LC, and train_unit.py
refuses that arm, spec 11), 3 = STOP (P-1).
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
import im_common as C  # noqa: E402

C.import_gnn3()
from gnn3 import constants as GK  # noqa: E402
from gnn3.channels import labels_to_channels  # noqa: E402

AP_COLUMNS = ["p_pair_id", "q_pair_id", "a_rxn", "b_rxn", "fam", "core", "strain", "inter", "solv", "barrier"]


def current() -> bool:
    """A finished Phase P (P-1 passed) whose recorded inputs and outputs are unchanged is not rebuilt."""
    if not C.P_REPORT.is_file():
        return False
    rep = C.read_json(C.P_REPORT)
    unchanged = all(Path(p).is_file() and C.sha256(p) == s for d in ("inputs", "outputs") for p, s in rep.get(d, {}).items())
    return bool(rep.get("gates", {}).get("P-1", {}).get("ok")) and bool(rep.get("outputs")) and unchanged


def _version(name: str):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def ap_table(pairs: pd.DataFrame, train_ids: list[str], targets: pd.DataFrame) -> pd.DataFrame:
    """The extra pairs of one fold (4-1)."""
    train = pairs.loc[train_ids].sort_index()
    rows = []
    for (fam, b_rxn), group in train.groupby(["fam", "b_rxn"], sort=True):
        ids = group.index.to_numpy()                     # sorted pair_id (train is sorted by index)
        if len(ids) < 2:
            continue
        a_of = group.a_rxn.to_dict()
        core_of = group.core.to_dict()
        for p, q in combinations(ids, 2):
            rows.append((p, q, int(a_of[p]), int(a_of[q]), fam, core_of[p]))
    frame = pd.DataFrame(rows, columns=AP_COLUMNS[:6])
    diff = targets.loc[frame.p_pair_id].to_numpy(float) - targets.loc[frame.q_pair_id].to_numpy(float)
    for i, c in enumerate(C.CHANNELS):
        frame[c] = diff[:, i]
    return frame.sort_values(["p_pair_id", "q_pair_id"], kind="mergesort").reset_index(drop=True)[AP_COLUMNS]


def main() -> int:
    if current():
        print(f"Phase P done ({C.P_REPORT}); not rebuilt")
        return 0
    from sklearn.model_selection import GroupKFold
    t0 = time.time()
    P = pd.read_csv(C.PAIRS, dtype={"pair_id": str})
    S = pd.read_csv(C.S_FOLDS, dtype={"pair_id": str}, usecols=["pair_id", "fold_T1", "in_P_main"])
    pairs = P.merge(S, on="pair_id", how="left", validate="1:1").set_index("pair_id")
    targets = pd.DataFrame(labels_to_channels(pairs[[f"dd_{t}" for t in GK.LABEL_CHANNELS]].to_numpy(float)),
                           index=pairs.index, columns=C.CHANNELS)
    gates = {}
    # P-1 pairs and test sizes per fold
    sizes = {int(k): int(v) for k, v in pairs.groupby("fold_T1").size().items()}
    gates["P-1"] = dict(n_pairs=int(len(pairs)), sizes=sizes, want=C.TEST_SIZES, n_test=int((pairs.fold_T1 >= 0).sum()),
                        ok=len(pairs) == C.N_PAIRS and sizes == C.TEST_SIZES and int((pairs.fold_T1 >= 0).sum()) == C.N_TEST
                        and not pairs.fold_T1.isna().any())
    if not gates["P-1"]["ok"]:
        C.write_json(C.P_REPORT, dict(all_pass=False, failed=["P-1"], gates=gates))
        print(json.dumps(gates, indent=1, default=str))
        return 3
    units = {k: C.split_unit(k) for k in range(C.N_FOLDS)}
    ends = {q: (int(a), int(b)) for q, a, b in zip(pairs.index, pairs.a_rxn, pairs.b_rxn)}
    # 4-1 AP tables, P-2 counts, P-3 values against P_reactions.csv, P-4 no test reaction, a != b
    R = pd.read_csv(C.P_REACTIONS).set_index("rxn_id")
    n_groups_all = int(pairs.groupby(["fam", "b_rxn"]).ngroups)
    p2, p3, p4, ap_info = {}, {}, {}, {}
    for k in range(C.N_FOLDS):
        train = units[k]["train"]
        table = ap_table(pairs, train, targets)
        C.write_atomic(C.ap_pairs_path(k), lambda t, f=table: f.to_parquet(t, index=False))
        p2[k] = dict(n_extra=int(len(table)), want=C.EXPECT_AP[k], n_groups=int(table.groupby(["fam", "b_rxn"]).ngroups),
                     ratio_to_train=float(len(table) / len(train)))
        rng = np.random.default_rng(C.AP_SAMPLE_SEED)
        sample = table.iloc[np.sort(rng.choice(len(table), size=min(C.AP_SAMPLE_N, len(table)), replace=False))]
        rebuilt = R.loc[sample.a_rxn, C.CHANNELS].to_numpy(float) - R.loc[sample.b_rxn, C.CHANNELS].to_numpy(float)
        p3[k] = dict(n=int(len(sample)), max_abs=float(np.abs(rebuilt - sample[C.CHANNELS].to_numpy(float)).max()))
        test_reactions = {r for q in units[k]["test"] for r in ends[q]}
        extra_reactions = set(table.a_rxn.astype(int)) | set(table.b_rxn.astype(int))
        train_set = set(train)
        existing = {(int(a), int(b)) for q, (a, b) in ends.items() if q in train_set}      # reported only (DECISIONS)
        dup = int(sum(((a, b) in existing) or ((b, a) in existing) for a, b in zip(table.a_rxn.astype(int), table.b_rxn.astype(int))))
        p4[k] = dict(n_extra_reactions=len(extra_reactions), n_test_reactions=len(test_reactions),
                     overlap=len(extra_reactions & test_reactions), a_equals_b=int((table.a_rxn == table.b_rxn).sum()),
                     extra_equal_to_a_training_pair=dup)
        ap_info[k] = dict(path=str(C.ap_pairs_path(k)), sha256=C.sha256(C.ap_pairs_path(k)), n_rows=int(len(table)),
                          n_train_pairs=len(train))
    gates["P-2"] = dict(n_groups_all=n_groups_all, want_groups=C.EXPECT_GROUPS, per_fold=p2,
                        matches_expected=bool(n_groups_all == C.EXPECT_GROUPS and all(v["n_extra"] == v["want"] for v in p2.values())),
                        ok=True, note="reported; a different count is recorded in DECISIONS.md (spec 4-3)")
    gates["P-3"] = dict(per_fold=p3, seed=C.AP_SAMPLE_SEED, tol=C.AP_TOL, arm="AP",
                        ok=all(v["max_abs"] <= C.AP_TOL for v in p3.values()))
    gates["P-4"] = dict(per_fold=p4, arm="AP", ok=all(v["overlap"] == 0 and v["a_equals_b"] == 0 for v in p4.values()))
    # 4-2 LC splits
    core_of = pairs.core.to_dict()
    lc_files, p5, p6, p7 = {}, {}, {}, {}
    for k in range(C.N_FOLDS):
        train_all = units[k]["train"]
        cores = sorted({core_of[q] for q in train_all})
        n_f = {pp: int(np.floor(pp / 100 * len(cores) + 0.5)) for pp in C.LC_FRACS}
        p5[k] = dict(n_cores=len(cores), want_cores=C.EXPECT_LC_CORES[k], n_f=n_f, want_n_f=dict(zip(C.LC_FRACS, C.EXPECT_LC_NF[k])),
                     ok=len(cores) == C.EXPECT_LC_CORES[k] and tuple(n_f[pp] for pp in C.LC_FRACS) == tuple(C.EXPECT_LC_NF[k]))
        test = list(units[k]["test"])
        test_reactions = {r for q in test for r in ends[q]}
        test_cores = {core_of[q] for q in test}
        for rep in C.LC_REPS:
            order = np.random.default_rng(C.LC_SEED_BASE + 100 * k + rep).permutation(np.array(cores, dtype=object))
            nested_ok, previous = True, set()
            for pp in C.LC_FRACS:
                chosen = [str(c) for c in order[:n_f[pp]]]
                nested_ok &= previous <= set(chosen) <= set(cores)
                previous = set(chosen)
                chosen_set = set(chosen)
                train = sorted(q for q in train_all if core_of[q] in chosen_set)
                tr = np.array(train)
                a, b = next(GroupKFold(C.N_INNER).split(tr, groups=np.array([core_of[q] for q in train])))
                inner_train, inner_val = tr[a].tolist(), tr[b].tolist()
                rec = dict(split=C.lc_model(pp, rep), fold=k, frac=pp / 100, rep=rep, cores=chosen, train=train, test=test,
                           inner_train=inner_train, inner_val=inner_val)
                path = C.lc_split_path(pp, rep, k)
                C.write_atomic(path, json.dumps(rec) + "\n")
                train_reactions = {r for q in train for r in ends[q]}
                it, iv = set(inner_train), set(inner_val)
                checks = dict(pairs_disjoint=not (set(train) & set(test)), reactions_disjoint=not (train_reactions & test_reactions),
                              cores_disjoint=not (chosen_set & test_cores), inner_union=(it | iv) == set(train),
                              inner_disjoint=not (it & iv),
                              val_cores_not_in_inner_train=not ({core_of[q] for q in iv} & {core_of[q] for q in it}),
                              inner_val_nonempty=len(iv) > 0, n_train_cores=len(chosen))
                p6[path.name] = dict(checks, ok=all(v for v in checks.values() if isinstance(v, bool)))
                lc_files[path.name] = dict(sha256=C.sha256(path), n_cores=len(chosen), n_train=len(train), n_test=len(test),
                                           n_inner_train=len(inner_train), n_inner_val=len(inner_val),
                                           n_train_reactions=len(train_reactions))
            p7[f"f{k}_r{rep}"] = dict(nested=bool(nested_ok), ok=bool(nested_ok))
    gates["P-5"] = dict(per_fold=p5, arm="LC", ok=all(v["ok"] for v in p5.values()))
    gates["P-6"] = dict(per_split=p6, arm="LC", ok=all(v["ok"] for v in p6.values()))
    gates["P-7"] = dict(per_fold_rep=p7, arm="LC", ok=all(v["ok"] for v in p7.values()))
    C.write_json(C.P_LC_SPLITS, dict(spec="docs/specs/IMP3.md 4-2", rule="C_k = training cores of fold k sorted by name; "
                                     "rng = default_rng(20261130 + 100 k + r); n_f = floor(f |C_k| + 0.5); inner = first "
                                     "GroupKFold(4, core) split", seed_base=C.LC_SEED_BASE, sklearn=_version("scikit-learn"),
                                     n_files=len(lc_files), train_cores={k: v["n_cores"] for k, v in p5.items()}, files=lc_files))
    bad = [g for g, v in gates.items() if not v["ok"]]
    stopped = sorted({gates[g].get("arm") for g in bad if gates[g].get("arm")})
    outputs = {str(p): C.sha256(p) for p in [C.ap_pairs_path(k) for k in range(C.N_FOLDS)] + C.lc_split_paths() + [C.P_LC_SPLITS]}
    rep = dict(spec="docs/specs/IMP3.md 4", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), versions={k: _version(k) for k in ("scikit-learn", "numpy", "pandas", "pyarrow",
                                                                                   "fastparquet")},
               inputs={str(p): C.sha256(p) for p in (C.PAIRS, C.S_FOLDS, C.P_REACTIONS)
                       + tuple(C.SPLIT_DIR / f"T1__f{k}.json" for k in range(C.N_FOLDS))},
               ap_tables=ap_info, gates=gates, outputs=outputs, all_pass=not bad, failed=bad, arms_stopped=stopped,
               note="all_pass = every gate; arms_stopped = arms whose gates failed (spec 4-3 / 11); P-1 alone stops everything")
    C.write_json(C.P_REPORT, rep)
    print(json.dumps(dict(all_pass=not bad, failed=bad, arms_stopped=stopped, **{g: v["ok"] for g, v in gates.items()},
                          P2=dict(groups=n_groups_all, per_fold={k: v["n_extra"] for k, v in p2.items()},
                                  matches=gates["P-2"]["matches_expected"]),
                          P3={k: v["max_abs"] for k, v in p3.items()}, P5={k: (v["n_cores"], v["n_f"]) for k, v in p5.items()}),
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
