#!/usr/bin/env python3
"""grid.py - WETLAB_SELECT Phase A: the nitrone interior grid, its G2 inputs and its axis anchors.

    python grid.py build     # reactot env (rdkit, pandas): results/A_grid.csv, results/A_anchors.csv, results/A_report.json,
                             #   $WG/inputs/{d1x_g2_manifest.csv, smoke_ids.csv, all_ids.csv}, $WG/prof_empty, $WG/g2ref links
    python grid.py check     # the same numbers again from the written files (exit 3 = STOP)

Grid = rows of analysis/d1x/results/interior_manifest.csv.gz (D1X enumeration, unchanged) with core 8A or 8B,
R1 in the 10 experimental nitrones (p-X-phenyl, X = NMe2 OMe Me H F Cl CO2Me CF3 CN NO2; Ph = X = H) and R2 in the
21 alkene aryls (20 p-Y + Ph). Expected: 8A 840 TS rows, 8B 1680, 420 cells (210 per core).

G2 manifest = the grid rows, every column verbatim except kind D1X -> D1 (as D1XG2 l_x.py; g2_deploy.check_manifest
accepts kind D1 only). File name d1x_g2_manifest.csv because analysis/d1x/g2/m_x.py reads that name under DEP_SCRATCH.
smoke_ids = the first job of each core in job_id order.

Anchors (D1X rule, analysis/d1x/surrogate/anchor_map.py, re-implemented line by line for all grid rows because that
script is locked to the pre-registered D1X rows): for interior row i = (X, Y) the anchors are D1 reactions of the cells
(X, H), (H, Y), (H, H) of the same core whose product is a chirality-aware substructure of i's product (mirror image
allowed); one hit = unique, several = the one with i's regio index if exactly one, else ambiguous; only reactions of
the model data set count. Check A-4: for the grid rows that are also D1X pre-registered rows, the result equals
analysis/d1x/surrogate/results/anchors_d1x.csv (status and rxn columns).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

IM = W.REPO / "analysis" / "d1x" / "results" / "interior_manifest.csv.gz"
D1X_ANCHORS = W.REPO / "analysis" / "d1x" / "surrogate" / "results" / "anchors_d1x.csv"
G2R = Path(os.environ.get("WL_G2R", "/gpfs/tmp_cpu2/yeseo1ee/g2r"))
ANCHORS = ("XH", "HY", "HH")


def mirror(m):
    from rdkit import Chem
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return m


def grid_rows(im: pd.DataFrame) -> pd.DataFrame:
    g = im[im.core.isin(list(W.CORES)) & im.R1.isin(W.X_LABELS) & im.R2.isin(W.Y_LABELS)].copy()
    g["label"] = [W.label_of(t) for t in g.ts_id]
    return g.sort_values("job_id").reset_index(drop=True)


def anchor_table(g: pd.DataFrame, d1: pd.DataFrame, dataset_ids: set) -> pd.DataFrame:
    """= anchor_map.py main(), the 'anchor' rule, on the given rows."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    d1 = d1.copy()
    d1["cell"] = [W.TS_ID.match(t)["cell"] for t in d1.ts_id]
    d1["r"] = [W.TS_ID.match(t)["r"] for t in d1.ts_id]
    d1["in_dataset"] = d1.rxn_id.isin(dataset_ids)
    by_cell = {c: x for c, x in d1.groupby("cell")}
    mols = {}

    def mol(s):
        if s not in mols:
            mols[s] = Chem.MolFromSmiles(s)
        return mols[s]

    def anchor(target, cell, regio):
        x = by_cell.get(cell)
        if x is None:
            return "no D1 row", None
        x = x[x.in_dataset]
        if not len(x):
            return "not in dataset", None
        t = mol(target)
        hits = [(int(rid), r) for rid, r, ps in zip(x.rxn_id, x.r, x.product_smiles)
                if t.HasSubstructMatch(mol(ps), useChirality=True)
                or t.HasSubstructMatch(mirror(mol(ps)), useChirality=True)]
        if len(hits) == 1:
            return "unique", hits[0][0]
        if not hits:
            return "no stereo match", None
        same = [rid for rid, r in hits if r == regio]
        return ("regio tie-break", same[0]) if len(same) == 1 else ("ambiguous", None)

    out = []
    for r in g.itertuples():
        regio = W.TS_ID.match(r.ts_id)["r"]
        rec = dict(job_id=r.job_id, meta_rxn_id=int(r.meta_rxn_id), core=r.core, R1=r.R1, R2=r.R2, label=r.label,
                   ts_id=r.ts_id)
        for v in ANCHORS:
            st, rid = anchor(r.product_smiles, getattr(r, f"d1_cell_{v}"), regio)
            rec[f"status_{v}"], rec[f"rxn_{v}"] = st, rid
        out.append(rec)
    res = pd.DataFrame(out)
    for v in ANCHORS:
        res[f"rxn_{v}"] = res[f"rxn_{v}"].astype("Int64")
    res["n_axis_anchors"] = res[["rxn_XH", "rxn_HY"]].notna().sum(axis=1)
    return res


def cmd_build() -> int:
    t0 = time.time()
    im = pd.read_csv(IM, keep_default_na=False, dtype=str)
    g = grid_rows(im)
    stop = []
    n = g.core.value_counts().to_dict()
    cells = g.cell_id.nunique()
    if n.get("8A") != W.EXPECTED["8A"] or n.get("8B") != W.EXPECTED["8B"] or cells != W.EXPECTED["cells"]:
        stop.append(f"A-1 grid rows {n} cells {cells} != expected {W.EXPECTED}")
    full = g.groupby(["core", "R2", "label"]).R1.nunique()
    if (full != len(W.X_LABELS)).any():
        stop.append(f"A-1 rows (core, Y, label) without all 10 X: {int((full != 10).sum())}")
    if (g.kind != "D1X").any():
        stop.append("A-1 kind != D1X in the grid rows")
    W.write_csv(W.RES / "A_grid.csv", g)

    # ---- G2 inputs (route X-1, as D1XG2 l_x.py)
    m2 = g.drop(columns=["label"]).copy()
    m2["kind"] = "D1"
    inp = W.WG / "inputs"
    W.write_csv(inp / "d1x_g2_manifest.csv", m2)
    smoke = g.groupby("core").job_id.min().sort_values()
    W.write_csv(inp / "smoke_ids.csv", pd.DataFrame({"job_id": smoke.tolist()}))
    W.write_csv(inp / "all_ids.csv", pd.DataFrame({"job_id": g.job_id.tolist()}))
    W.guard(W.WG / "prof_empty").mkdir(parents=True, exist_ok=True)
    if any((W.WG / "prof_empty").iterdir()):
        stop.append("A-2 $WG/prof_empty is not empty")
    ref = W.guard(W.WG / "g2ref")
    ref.mkdir(parents=True, exist_ok=True)
    links = {ref / "ts_templates": G2R / "ts_templates", ref / "X182_d1_g2.parquet": G2R / "lf" / "X182_lf.parquet"}
    for link, target in links.items():
        if not target.exists():
            stop.append(f"A-2 link target missing: {target}")
        elif not link.is_symlink():
            link.symlink_to(target)
        elif os.readlink(link) != str(target):
            stop.append(f"A-2 {link} points to {os.readlink(link)}, not {target}")

    # ---- anchors
    d1 = pd.read_csv(W.PGS / "upstream_data" / "references" / "X_targets.csv")
    ds = set(pd.read_csv(W.PGS / "pipeline" / "model" / "data" / "reactions.csv", usecols=["rxn_id"]).rxn_id)
    anc = anchor_table(g, d1, ds)
    W.write_csv(W.RES / "A_anchors.csv", anc)
    # A-4 identical to the D1X anchor map on the shared rows
    ref_a = pd.read_csv(D1X_ANCHORS, skiprows=1)                 # line 1 is the provenance note
    both = anc.merge(ref_a, on="job_id", suffixes=("", "_d1x"))
    diff = []
    for v in ANCHORS:
        a = pd.Series([str(int(x)) if pd.notna(x) else "NA" for x in both[f"rxn_{v}"]], index=both.index)
        b = pd.Series([str(int(x)) if pd.notna(x) else "NA" for x in both[f"rxn_{v}_d1x"]], index=both.index)
        diff += both.loc[(a != b) | (both[f"status_{v}"] != both[f"status_{v}_d1x"]), "job_id"].tolist()
    if diff:
        stop.append(f"A-4 anchors differ from anchors_d1x.csv on {sorted(set(diff))[:10]}")
    st = {v: anc[f"status_{v}"].value_counts().to_dict() for v in ANCHORS}
    rep = dict(spec="WETLAB_SELECT Phase A", grid_rows=n, cells=cells, labels=g.groupby("core").label.nunique().to_dict(),
               smoke_ids=smoke.tolist(), anchors_status=st,
               n_axis_anchors=anc.n_axis_anchors.value_counts().sort_index().to_dict(),
               shared_with_d1x_anchor_map=len(both), a4_differences=sorted(set(diff)),
               inputs={str(p): W.sha256(p) for p in (IM, W.PGS / "upstream_data" / "references" / "X_targets.csv",
                                                      W.PGS / "pipeline" / "model" / "data" / "reactions.csv", D1X_ANCHORS)},
               outputs={str(p): W.sha256(p) for p in (W.RES / "A_grid.csv", W.RES / "A_anchors.csv",
                                                       inp / "d1x_g2_manifest.csv", inp / "smoke_ids.csv", inp / "all_ids.csv")},
               stop=stop, seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "A_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("grid_rows", "cells", "labels", "smoke_ids", "n_axis_anchors",
                                          "shared_with_d1x_anchor_map", "stop")}, default=str))
    return 3 if stop else 0


def cmd_check() -> int:
    rep = W.read_json(W.RES / "A_report.json")
    bad = [p for p, s in rep["outputs"].items() if W.sha256(p) != s]
    g = pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)
    ok = not bad and not rep["stop"] and len(g) == W.EXPECTED["8A"] + W.EXPECTED["8B"]
    print(f"A check: outputs unchanged {not bad}, rows {len(g)}, stop {rep['stop']}")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit({"build": cmd_build, "check": cmd_check}[sys.argv[1]]())
