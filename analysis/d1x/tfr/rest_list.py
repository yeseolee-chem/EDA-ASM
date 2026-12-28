#!/usr/bin/env python3
"""rest_list.py - D1XREST: the cells that D1XALL leaves without a structure, so that one model fills the whole table.

    python rest_list.py          # -> results/rows_rest.csv.gz, count_rest.csv (needs tfa/results of the D1XALL prep job)

One near and one far transition state per cell, as in D1XALL.
  layer 4  two-aryl cells of the ten checked combinations with only one of the two references (X,H) and (H,Y)
  layer 5  the cells that D1XALL filled with the sum of the D1 effects (a ring-free substituent bound directly): the very two
           transition states whose sum is in tfa/results/sums_all.csv.gz, so sum and model can be compared cell by cell
  layer 6  other cells with only one reference, a ring in both substituents
  layer 7  the same with a ring-free direct substituent
A cell with one reference has the same kind in both directions: (X,H) where it can, else (H,Y). refs = XH+HY, XH or HY.
Left out: no reference of one kind in both directions; references on different approach sides; an E/Z form that no reference
gives ((H,Y) alone with a nitrone or an ylide, whose form is that of the substituted dipole). No label is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfr
sys.path.insert(0, str(HERE.parent / "tfa"))
import all_list as A  # noqa: E402                           the registered list of D1XALL, unchanged
import tf_list as L  # noqa: E402

RES, RULES = HERE / "results", HERE / "rules_rest.json"


def table():
    """all 473,600 transition states of the table with their references"""
    I = pd.read_csv(L.D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    P = pd.concat([A.read("pool.csv.gz"), A.read("pool_rest.csv.gz")], ignore_index=True)
    if len(P) != len(I) or set(P.job_id) != set(I.index):
        L.stop("pool.csv.gz and pool_rest.csv.gz are not the whole table")
    for c in ("R1", "R2", "attach_R1", "attach_R2"):
        P[c] = I[c].loc[P.job_id].to_numpy()
    ring = [P[f"attach_{r}"].isin(L.ARYL) | P[r].isin(A.RING) for r in ("R1", "R2")]
    aryl = P.attach_R1.isin(L.ARYL) & P.attach_R2.isin(L.ARYL)
    return P.assign(rings=ring[0] & ring[1], ten=aryl & P.core.isin(L.CORES), bent=P.core.str.split("/").str[0].isin(L.BENT))


def with_one(P, kind):
    """transition states that can be predicted from this kind of reference alone"""
    side = P.sides.str.replace("-", "").str.split("/").map(lambda v: len(set(v) - {""})) <= 1
    ok = (P[f"rxn_{kind}"] != "") & (P.approach != "unknown") & side
    return ok & ~P.bent if kind == "HY" else ok


def main():
    rule = json.loads(RULES.read_text())
    P, S, D = table(), A.read("sums_all.csv.gz"), A.read("rows_all.csv.gz")
    d = S[S.layer == "direct"].reset_index(drop=True)
    W = d.rename(columns=dict(job_near="job_id_near", job_far="job_id_far"))
    W["rank"] = W.groupby("core").cumcount() + 1           # the random order of the draw, kept by all_list.py
    sums = A.rows_of(W, P).assign(refs="XH+HY", layer=5)
    free = P[~P.cell_id.isin(set(S.cell_id))]
    both = free[(free.rxn_XH != "") & (free.rxn_HY != "")]
    free = free[~free.cell_id.isin(set(both.cell_id[both.groupby("cell_id").side.transform("nunique") == 2]))]      # two references that do not fit
    n0, got = free.cell_id.nunique(), []
    for kind in ("XH", "HY"):
        K = free.assign(clean=with_one(free, kind).astype(int))
        w = L.pairs(K, rule["seed"] + (5 if kind == "XH" else 6))
        got.append(A.rows_of(w, K).assign(refs=kind))
        free = free[~free.cell_id.isin(set(w.cell_id))]
    one = pd.concat(got, ignore_index=True)
    q = P.set_index("job_id").loc[one.job_id]
    one["layer"] = np.where(q.ten, 4, np.where(q.rings, 6, 7))
    part = [one[one.layer == 4], sums, one[one.layer == 6], one[one.layer == 7]]
    R, b = [], 0
    for T in part:
        T = T.sort_values(["rank", "core", "cell_id"], kind="stable")
        R.append(T.assign(block=b + np.arange(len(T)) // rule["block_rows"]))
        b = int(R[-1].block.max()) + 1
    R = pd.concat(R, ignore_index=True)
    i = R.groupby("block").cumcount() // rule["chunk_rows"]
    R["chunk"] = (R.block.astype(str) + "-" + i.astype(str)).factorize()[0]
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or set(R.job_id) & set(D.job_id) or (g.size() != 2).any() or (g.side.nunique() != 2).any() or (g[["form", "refs", "chunk"]].nunique() != 1).any().any():
        L.stop("a row twice or already in D1XALL, a cell without both directions, in two forms, with two kinds of reference or in two chunks")
    for k in ("XH", "HY"):
        if (R[f"rxn_{k}"][R.refs.str.contains(k)] == "").any():
            L.stop("a missing reference")
    RES.mkdir(exist_ok=True)
    A.write_gz(RES / "rows_rest.csv.gz", R)
    C = R.groupby(["layer", "core"]).cell_id.nunique().unstack(0, fill_value=0)
    C.to_csv(RES / "count_rest.csv", lineterminator="\n")
    print(C.to_string())
    print("refs", R.drop_duplicates("cell_id").groupby(["layer", "refs"]).size().to_dict(), "| cells without two references that stay empty", n0 - one.cell_id.nunique())
    print("cells", g.ngroups, "| transition states", len(R), "| by layer", R.layer.value_counts().sort_index().to_dict(), "| blocks", R.block.max() + 1, "| chunks", R.chunk.max() + 1)


if __name__ == "__main__":
    main()
