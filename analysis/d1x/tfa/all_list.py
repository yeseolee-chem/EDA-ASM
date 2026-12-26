#!/usr/bin/env python3
"""all_list.py - D1XALL: every cell that can be filled, in the order in which it is calculated. Run after tf_list.py pool, check, pick.

    python all_list.py pool    # all cells outside the ten checked combinations of tf_list.py -> results/pool_rest.csv.gz, side check
    python all_list.py order   # layers 0-3, blocks, chunks -> results/rows_all.csv.gz, count_all.csv
    python all_list.py sums    # what adding the D1 effects gives, for every cell with references -> results/sums_all.csv.gz

One near and one far transition state per cell, drawn by tf_list.pairs (same E/Z form, clean references, same face where there is one).
  layer 0  the 7,846 rows of D1XTF: the random sample of 360 cells per checked combination and the candidates of the experiment
  layer 1  the other two-aryl cells of the ten checked combinations, in the random order of the same draw
  layer 2  two-aryl cells of the other ten combinations, where next to no DFT label checks the model, and the cells of the ten that
           lack only the (H,H) row
  layer 3  cells with a phenyl, benzyl or tosyl bound directly on one or both reactants (the ring is there, the sum is not enough)
  direct   all other cells with a direct substituent: no structure, the D1 sum is their value
near = the first atoms of the two substituents are 3 bonds apart in the product (D: 4), far = one more; for two aryls this is the
shortest path between the rings, as in D1XV2.
clean (layers 2, 3, direct) = as in tf_list.py, but a missing (H,H) row is allowed: it cancels in near minus far, because the
unsubstituted reactants give one and the same reaction both ways (same face and approach side). Without it there is a sum for the
difference, none for the barrier.
(H,Y) of an azide, nitrile oxide or nitrone = the D1 row of the same direction. The substructure test of tf_list.py asks for the
direction only when two rows fit; on alkynes and cyclooctynes the two products with H on the azide are aromatic triazoles that fit each
other, so a lone row of the other direction would be taken. The ylides with H have two equal ends: one row serves both directions.
A block (4,000 rows) is finished, turned into tokens and packed before the next ones fill the disk; a chunk (200 rows) is what one job
takes at a time. No label is read by pool and order; sums reads D1 labels only.
"""
from __future__ import annotations

import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfa
sys.path.insert(0, str(HERE))
import tf_list as L  # noqa: E402                            the registered list of D1XTF, unchanged

RES, RULES = HERE / "results", HERE / "rules_all.json"
RING = ("Ph", "Bn", "Ts")
COLS = ["job_id", "cell_id", "core", "r", "face", "product_smiles", "mapped_smiles", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH"]
OUT = ["job_id", "cell_id", "core", "R1", "R2", "side", "face", "form", "approach", "rxn_XH", "rxn_HY", "rxn_HH"]


def write_gz(path, df):
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(df.to_csv(index=False, lineterminator="\n").encode())


def read(name):
    return pd.read_csv(RES / name, dtype=str, keep_default_na=False)


def sub_path(mapped):
    """bonds in the product between the first atom of X (on an end of the dipole) and the first atom of Y (on the skeleton)"""
    left, right = mapped.split(">>")
    dip, enp = (Chem.MolFromSmiles(x) for x in left.split("."))
    n = [{a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()} for m in (dip, enp)]
    m = Chem.MolFromSmiles(right)
    at = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}
    new = [(b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()) for b in m.GetBonds()
           if (b.GetBeginAtom().GetAtomMapNum() in n[0]) != (b.GetEndAtom().GetAtomMapNum() in n[0])]
    u, v = zip(*((a, b) if a in n[0] else (b, a) for a, b in new))
    out = lambda q, i, S: [x.GetIdx() for x in q.GetAtomWithIdx(i).GetNeighbors() if x.GetIdx() not in S and x.GetAtomicNum() > 1]  # noqa: E731
    ends = [n[0][i] for i in u]
    mid = {x.GetIdx() for x in dip.GetAtomWithIdx(ends[0]).GetNeighbors()} & {x.GetIdx() for x in dip.GetAtomWithIdx(ends[1]).GetNeighbors()}
    X = [j for i in ends for j in out(dip, i, {*ends, *mid})]
    S, grow = {n[1][i] for i in v}, True
    while grow:                                           # the ring system of the skeleton
        more = {i for r in enp.GetRingInfo().AtomRings() if S & set(r) for i in r} - S
        S, grow = S | more, bool(more)
    Y = [j for i in S for j in out(enp, i, S)]
    if len(X) != 1 or len(Y) != 1 or len(mid) != 1:
        L.stop(f"substituents of {mapped}: {X} {Y}")
    d = Chem.GetDistanceMatrix(m)
    return int(d[at[dip.GetAtomWithIdx(X[0]).GetAtomMapNum()]][at[enp.GetAtomWithIdx(Y[0]).GetAtomMapNum()]])


def rest():
    """all rows but the two-aryl rows of the ten checked combinations"""
    M = pd.read_csv(L.D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    M["core"] = M.dipole + "/" + M.skeleton
    ar = [M[c].isin(L.ARYL) for c in ("attach_R1", "attach_R2")]
    ring = [a | M[c].isin(RING) for a, c in zip(ar, ("R1", "R2"))]
    M["layer"] = np.where(ar[0] & ar[1], np.where(M.core.isin(L.CORES), "", "2"), np.where(ring[0] & ring[1], "3", "direct"))
    M = M[M.layer != ""].copy()
    t = M.ts_id.str.extract(L.TS_ID.pattern)
    M["r"], M["face"] = t.r, t.face.fillna("")
    return M


def clean(P):
    """references of (X,H) and (H,Y) there, approach known, one side among all that have one"""
    q = P.sides.str.replace("-", "").str.split("/")
    return ((P.rxn_XH != "") & (P.rxn_HY != "") & (P.approach != "unknown") & (q.map(lambda v: len(set(v) - {""})) <= 1)).astype(int)


def same_direction(P, cells):
    """rxn_HY, emptied where the row belongs to the other direction of a dipole with two different ends"""
    r_of = {rid: r for v in cells.values() for rid, r, _ in v}
    other = (P.rxn_HY != "") & ~P.core.str.contains("ylide") & (P.rxn_HY.map(r_of) != P.r)
    print("(H,Y) rows of the other direction taken out:", P[other].groupby("core").size().to_dict())
    return P.rxn_HY.mask(other, "")


def cmd_pool(n_proc=4):
    M = rest()
    key, path = M.core + "|" + M.R2 + "|" + M.r, {}
    for k, s in zip(key, M.mapped_smiles):
        if k not in path:
            path[k] = sub_path(s) - L.NEAR[k.split("|")[0][-1]]
    if set(path.values()) != {0, 1}:
        L.stop(f"paths {sorted(set(path.values()))}")
    side = dict(zip(M.job_id, key.map({k: "far" if v else "near" for k, v in path.items()})))
    S = M.sample(6000, random_state=1)
    wrong = sum(sub_path(s) - L.NEAR[c[-1]] != (side[j] == "far") for j, c, s in zip(S.job_id, S.core, S.mapped_smiles))
    I = L.interior().sample(3000, random_state=1)         # the same rule on rows that tf_list.py has already judged by the rings
    old = read("pool.csv.gz").set_index("job_id").side
    differ = sum(("far" if sub_path(s) > L.NEAR[c[-1]] else "near") != old[j] for j, c, s in zip(I.job_id, I.core, I.mapped_smiles))
    print(f"near / far row by row: {len(S)} rows, {wrong} differ | against the ring rule: {len(I)} rows, {differ} differ")
    if wrong or differ:
        L.stop("near / far")
    cells, form, d1side = L.d1_rows()
    recs, k = list(M[COLS].itertuples(index=False, name=None)), 500
    with Pool(n_proc) as p:
        out = [x for part in p.imap(L.work, ((recs[i:i + k], cells, form, d1side) for i in range(0, len(recs), k))) for x in part]
    P = pd.DataFrame(out, columns=["job_id", "cell_id", "core", "r", "face", "rxn_XH", "rxn_HY", "rxn_HH", "form", "approach", "sides", "clean"])
    P["side"], P["layer"], P["R1"], P["R2"] = P.job_id.map(side), M.layer.to_numpy(), M.R1.to_numpy(), M.R2.to_numpy()
    P["rxn_HY"] = same_direction(P, cells)
    P["clean"] = clean(P)
    write_gz(RES / "pool_rest.csv.gz", P)
    print(P.groupby(["layer", "core"]).agg(cells=("cell_id", "nunique"), ts=("job_id", "size"), clean=("clean", "sum")).unstack(0).to_string())


def rows_of(W, P):
    """pairs() has one line per cell; one line per transition state, near first, in the order of the pairs"""
    P = P.set_index("job_id")
    ids = W[["job_id_near", "job_id_far"]].to_numpy().ravel()
    return P.loc[ids].reset_index()[OUT].assign(rank=np.repeat(W["rank"].to_numpy(), 2))


def cmd_order():
    rule = json.loads(RULES.read_text())
    first = read("rows_tf.csv")
    old = read("pool.csv.gz")
    I = L.interior().set_index("job_id")
    old["clean"], old["R1"], old["R2"] = old.clean.astype(int), I.R1.loc[old.job_id].to_numpy(), I.R2.loc[old.job_id].to_numpy()
    new = read("pool_rest.csv.gz")
    new["clean"] = new.clean.astype(int)
    part = []
    A = rows_of(L.pairs(old, rule["seed"]), old)          # the draw of D1XTF, all ranks
    A = A.sort_values(["rank", "core", "cell_id"], kind="stable")
    done = A.job_id.isin(set(first.job_id))
    if done.sum() != len(first):
        L.stop(f"{len(first) - done.sum()} rows of D1XTF are not in the draw")
    part += [A[done].assign(layer=0), A[~done].assign(layer=1)]
    if (old.rxn_HY != same_direction(old, L.d1_rows()[0])).any():
        L.stop("a reference of the ten combinations belongs to the other direction")
    old["clean"] = clean(old)                             # the rule for a missing (H,H) row, on the cells that the draw left out
    late = old[~old.cell_id.isin(set(A.cell_id))]
    for n in (2, 3):
        P = pd.concat([new[new.layer == str(n)], late]) if n == 2 else new[new.layer == str(n)]
        part.append(rows_of(L.pairs(P, rule["seed"] + n), P).sort_values(["rank", "core", "cell_id"], kind="stable").assign(layer=n))
    R, b = [], 0
    for T in part:
        i = np.arange(len(T))
        R.append(T.assign(block=b + i // rule["block_rows"]))
        b = int(R[-1].block.max()) + 1
    R = pd.concat(R, ignore_index=True)
    i = R.groupby("block").cumcount() // rule["chunk_rows"]
    R["chunk"] = (R.block.astype(str) + "-" + i.astype(str)).factorize()[0]
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or (g.size() != 2).any() or (g.side.nunique() != 2).any() or (g.form.nunique() != 1).any() or (g.chunk.nunique() != 1).any() or (R[["rxn_XH", "rxn_HY"]] == "").any().any():
        L.stop("a row twice, a cell without both directions, in two forms or in two chunks, or a missing reference")
    write_gz(RES / "rows_all.csv.gz", R)
    C = R.groupby(["layer", "core"]).agg(cells=("cell_id", "nunique")).cells.unstack(0, fill_value=0)
    C.to_csv(RES / "count_all.csv", lineterminator="\n")
    print(C.to_string())
    print("cells", g.ngroups, "| transition states", len(R), "| by layer", R.layer.value_counts().sort_index().to_dict(), "| blocks", R.block.max() + 1, "| chunks", R.chunk.max() + 1)


def cmd_sums():
    """D1 sum of the near and the far row of every cell with references, and near minus far; empty where a reference is missing"""
    sys.path.insert(0, str(L.EZ))
    import ez_run as R                                    # labels with the corrected zero of the azomethine ylides
    rule, D, CH = json.loads(RULES.read_text()), R.d1_table(), R.CH
    new = read("pool_rest.csv.gz")
    new["clean"] = new.clean.astype(int)
    P = new[new.layer == "direct"]
    T = pd.concat([read("rows_all.csv.gz"), rows_of(L.pairs(P, rule["seed"] + 4), P).assign(layer="direct")], ignore_index=True)
    ref = {k: pd.to_numeric(T[k], errors="coerce") for k in ("rxn_XH", "rxn_HY", "rxn_HH")}
    miss = {int(x) for v in ref.values() for x in v.dropna()} - set(D.index)
    if miss:
        L.stop(f"references without a label {sorted(miss)[:5]}")
    e = {k: D.reindex(v).to_numpy() for k, v in ref.items()}
    j = [D.columns.get_loc(c) for c in CH]
    two, one = (e["rxn_XH"] + e["rxn_HY"])[:, j], e["rxn_HH"][:, j]
    n, f = np.arange(0, len(T), 2), np.arange(1, len(T), 2)
    if (T.side.to_numpy()[n] != "near").any() or (T.side.to_numpy()[f] != "far").any() or (T.cell_id.to_numpy()[n] != T.cell_id.to_numpy()[f]).any():
        L.stop("near and far rows of a cell are not next to each other")
    same = ((T.face.to_numpy()[n] == T.face.to_numpy()[f]) & (T.approach.to_numpy()[n] == T.approach.to_numpy()[f])) | ~T.core.str.endswith("B").to_numpy()[n]
    hh = np.where(np.isnan(one[n]) & np.isnan(one[f]) & same[:, None], 0.0, one[n] - one[f])
    C = T.iloc[n][["cell_id", "core", "R1", "R2", "layer", "form"]].reset_index(drop=True)
    C["job_near"], C["job_far"] = T.job_id.to_numpy()[n], T.job_id.to_numpy()[f]
    for i, c in enumerate(CH):
        C[f"near_{c}"], C[f"far_{c}"], C[f"gap_{c}"] = (two - one)[n, i], (two - one)[f, i], (two[n] - two[f] - hh)[:, i]
    write_gz(RES / "sums_all.csv.gz", C.round(4))
    d = C[C.layer == "direct"]
    print("cells:", len(C), "| with a sum of the difference:", int(C.gap_barrier.notna().sum()), "| direct", len(d), "| with a sum of the barrier too:", int(C.near_barrier.notna().sum()))
    print(d.groupby("core").size().to_string())


if __name__ == "__main__":
    dict(pool=cmd_pool, order=cmd_order, sums=cmd_sums)[sys.argv[1]]()
