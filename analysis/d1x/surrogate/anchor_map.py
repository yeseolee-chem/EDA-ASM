#!/usr/bin/env python3
"""anchor_map.py - same-stereo axis anchors (XH, HY, HH) for the D1X interior rows.

    python anchor_map.py --manifest interior_manifest.csv.gz --plan S_plan.json \
        --d1 X_targets.csv --dataset reactions.csv --out anchors_d1x.csv

Rows: per dipole the first cap_d rows of the pre-registered order pi_d (PREREG_D1X 1: interior rows of the dipole in
job_id order, numpy.random.default_rng([seed, d_index]).permutation). The first n_d of them are the first submission.

Rule. Interior row i = (X, Y) of a core. Its anchors are D1 reactions of the cells (X, H), (H, Y) and (H, H) of the same
core whose product is the interior product with Y (resp. X, both) replaced by H and every remaining stereocentre kept:
  - candidate j matches i if the interior product contains j's product as a substructure with chirality
    (RDKit HasSubstructMatch(useChirality=True)); the mirror image of j's product is allowed, because D1 and D1X rows
    are mirror-folded (enumerate_interior.py: key = min(SMILES, mirror SMILES));
  - one match: that is the anchor ("unique");
  - several matches: keep the candidate with i's regio index if exactly one has it ("regio tie-break"), else "ambiguous";
  - no match although the cell has D1 rows: "no stereo match"; cell absent: "no D1 row";
  - only D1 reactions of the model dataset count (pairgnn-share pipeline/model/data/reactions.csv), otherwise
    "not in dataset" (the label exists but the reaction has no training row / token in the model data).
No D1X label is read. The map depends only on structures and the pre-registered order, so it can be fixed (sha256)
before any label value is looked at.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")
DIPOLE_INDEX = {"nitrile oxide": 0, "azide": 1, "azomethine ylide": 2, "nitrone": 3, "carbonyl ylide": 4}
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")
ANCHORS = ("XH", "HY", "HH")


def mirror(m: Chem.Mol) -> Chem.Mol:
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return m


def preregistered_rows(manifest: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """Rows 1..cap_d of pi_d for every dipole, with order_rank and first_submit."""
    seed, keep = int(plan["seed"]), []
    for d, di in DIPOLE_INDEX.items():
        ids = sorted(manifest.loc[manifest.dipole == d, "job_id"])
        perm = np.random.default_rng([seed, di]).permutation(len(ids))
        for k, p in enumerate(perm[: int(plan["cap_d"][d])]):
            keep.append((ids[p], k + 1, k < int(plan["n_d"][d])))
    order = pd.DataFrame(keep, columns=["job_id", "order_rank", "first_submit"])
    return manifest.merge(order, on="job_id")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="analysis/d1x/results/interior_manifest.csv.gz")
    ap.add_argument("--plan", type=Path, required=True, help="analysis/d1x/results/S_plan.json (seed, n_d, cap_d)")
    ap.add_argument("--d1", type=Path, required=True, help="D1 cr2 X_targets.csv (job_id, rxn_id, ts_id, product_smiles)")
    ap.add_argument("--dataset", type=Path, required=True, help="pairgnn-share pipeline/model/data/reactions.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    plan = json.loads(a.plan.read_text())
    manifest = pd.read_csv(a.manifest, low_memory=False)
    rows = preregistered_rows(manifest, plan)
    d1 = pd.read_csv(a.d1)
    d1["cell"] = [TS_ID.match(t)["cell"] for t in d1.ts_id]
    d1["r"] = [TS_ID.match(t)["r"] for t in d1.ts_id]
    d1["in_dataset"] = d1.rxn_id.isin(set(pd.read_csv(a.dataset, usecols=["rxn_id"]).rxn_id))
    by_cell = {c: g for c, g in d1.groupby("cell")}
    mols: dict[str, Chem.Mol] = {}

    def mol(s: str) -> Chem.Mol:
        if s not in mols:
            mols[s] = Chem.MolFromSmiles(s)
        return mols[s]

    def anchor(target: str, cell: str, regio: str):
        g = by_cell.get(cell)
        if g is None:
            return "no D1 row", None
        g = g[g.in_dataset]
        if not len(g):
            return "not in dataset", None
        t = mol(target)
        hits = [(int(rid), r) for rid, r, ps in zip(g.rxn_id, g.r, g.product_smiles)
                if t.HasSubstructMatch(mol(ps), useChirality=True)
                or t.HasSubstructMatch(mirror(mol(ps)), useChirality=True)]
        if len(hits) == 1:
            return "unique", hits[0][0]
        if not hits:
            return "no stereo match", None
        same = [rid for rid, r in hits if r == regio]
        return ("regio tie-break", same[0]) if len(same) == 1 else ("ambiguous", None)

    out = []
    for r in rows.itertuples():
        regio = TS_ID.match(r.ts_id)["r"]
        rec = dict(job_id=r.job_id, meta_rxn_id=int(r.meta_rxn_id), dipole=r.dipole, core=f"{r.dipole}/{r.skeleton}",
                   order_rank=int(r.order_rank), first_submit=bool(r.first_submit), ts_id=r.ts_id)
        for v in ANCHORS:
            status, rid = anchor(r.product_smiles, getattr(r, f"d1_cell_{v}"), regio)
            rec[f"status_{v}"], rec[f"rxn_{v}"] = status, rid
        out.append(rec)
    res = pd.DataFrame(out).sort_values(["dipole", "order_rank"])
    for v in ANCHORS:
        res[f"rxn_{v}"] = res[f"rxn_{v}"].astype("Int64")
    usable = res[[f"rxn_{v}" for v in ANCHORS]].notna()
    res["n_axis_anchors"] = usable[["rxn_XH", "rxn_HY"]].sum(axis=1)
    res["additive_ok"] = usable.all(axis=1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    note = (f"# anchor_map.py, rdkit {rdBase.rdkitVersion}; rule in the script docstring; no D1X label read; "
            f"inputs sha256: manifest {hashlib.sha256(a.manifest.read_bytes()).hexdigest()[:16]}, "
            f"d1 {hashlib.sha256(a.d1.read_bytes()).hexdigest()[:16]}, "
            f"dataset {hashlib.sha256(a.dataset.read_bytes()).hexdigest()[:16]}\n")
    a.out.write_text(note + res.to_csv(index=False))
    first = res[res.first_submit]
    summary = first.groupby("dipole").agg(rows=("job_id", "size"), two_anchors=("n_axis_anchors", lambda s: int((s == 2).sum())),
                                          one_or_more=("n_axis_anchors", lambda s: int((s >= 1).sum())),
                                          additive_ok=("additive_ok", "sum"))
    print(summary.to_string())
    print("first submit:", summary.sum().to_dict(), "| all", len(res), "rows:",
          dict(two_anchors=int((res.n_axis_anchors == 2).sum()), one_or_more=int((res.n_axis_anchors >= 1).sum()),
               additive_ok=int(res.additive_ok.sum())))
    print("sha256", hashlib.sha256(a.out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
