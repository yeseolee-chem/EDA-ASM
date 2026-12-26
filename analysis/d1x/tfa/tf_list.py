#!/usr/bin/env python3
"""tf_list.py - D1XTF: the two-aryl cells that are filled with the model: a random sample and the candidates of the experiment.

    python tf_list.py pool   # rows with an o/m/p aryl on both reactants, 10 skeleton combinations -> results/pool.csv.gz, pool_counts.csv
    python tf_list.py check  # the side rule against the DFT structures, near / far row by row, references against the earlier table
    python tf_list.py pick   # the cells to fill -> results/rows_tf.csv

Uses committed files only; no label value is read (forms and sides of the references say which reaction a reference is).
  near / far   = shortest path between the two aryl rings in the product, as in D1XV2 (A, B, C: 3 / 4 bonds; D: 4 / 5)
  references   = rule of surrogate/anchor_map.py: the D1 row of (X,H), (H,Y), (H,H) whose product is contained in the row's
                 product with its stereochemistry (mirror image allowed); same regio breaks a tie; failed D1 rows do not count
  form         = E/Z form of the (X,H) reference: the form in which the row is built
  approach     = over / away, fixed by form and product: s = (+1 if X stands on the same face of the new ring as the alkene
                 substituent (A) or ring (B), else -1); ylides: over if (form t) == (s = +1), nitrones the other way round
  clean        = all three references exist, and all sides that exist among (X,Y), (X,H), (H,Y), (H,H) are the same
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tf
D1X = HERE.parent if (HERE.parent / "ez").is_dir() else Path(sys.argv.pop())      # analysis/d1x
RES, EZ = HERE / "results", D1X / "ez"
RULES = HERE / "rules_tf.json"
CW, CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
ARYL = ("o", "m", "p")
CORES = ("azide/A", "azide/B", "carbonyl ylide/B", "nitrile oxide/A", "nitrile oxide/B", "nitrile oxide/C", "nitrile oxide/D",
         "nitrone/A", "nitrone/C", "nitrone/D")           # the combinations with clean two-aryl DFT labels
BENT = ("nitrone", "azomethine ylide", "carbonyl ylide")
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")
NEAR = {"A": 3, "B": 3, "C": 3, "D": 4}


def stop(msg):
    print("STOP:", msg)
    raise SystemExit(3)


@lru_cache(20000)
def mol(s):
    return Chem.MolFromSmiles(s)


def mirror(m):
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t in (CW, CCW):
            a.SetChiralTag(CCW if t == CW else CW)
    return m


@lru_cache(20000)
def mirrored(s):
    return mirror(mol(s))


# ------------------------------------------------------------------ approach side from form and product
def parity(a, b):
    p, s = [a.index(x) for x in b], 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            s = -s if p[i] > p[j] else s
    return s


def face(m, ring, i, sub):
    """+1 / -1: the face of the ring on which neighbour sub of ring atom i stands; None if i is no stereocentre"""
    a = m.GetAtomWithIdx(i)
    if a.GetChiralTag() not in (CW, CCW):
        return None
    nb, k = [b.GetOtherAtomIdx(i) for b in a.GetBonds()], ring.index(i)
    p, n = ring[k - 1], ring[(k + 1) % len(ring)]
    if len(nb) == 3:
        order, want = nb + ["H"], [p, n, sub, "H"]
    else:
        order, want = nb, [p, n, sub, next(x for x in nb if x not in (p, n, sub))]
    return (1 if a.GetChiralTag() == CW else -1) * parity(order, want)


def relative(mapped, skeleton):
    """+1 if X and the alkene substituent (A) or ring (B) stand on the same face of the new ring, -1 if not, None if undefined"""
    left, right = mapped.split(">>")
    m = Chem.MolFromSmiles(right)
    frag = [{a.GetAtomMapNum() for a in Chem.MolFromSmiles(x).GetAtoms()} for x in left.split(".")]
    new = [(b.GetBeginAtom(), b.GetEndAtom()) for b in m.GetBonds() if (b.GetBeginAtom().GetAtomMapNum() in frag[0]) != (b.GetEndAtom().GetAtomMapNum() in frag[0])]
    ends = [(u, v) if u.GetAtomMapNum() in frag[0] else (v, u) for u, v in new]                # (dipole atom, alkene atom)
    both = {a.GetIdx() for e in ends for a in e}
    rings = [list(r) for r in m.GetRingInfo().AtomRings()]
    ring = next(r for r in rings if len(r) == 5 and both <= set(r))
    alk = [v.GetIdx() for _, v in ends]
    out = lambda i: [b.GetIdx() for b in m.GetAtomWithIdx(i).GetNeighbors() if b.GetIdx() not in ring]  # noqa: E731
    fx = next((face(m, ring, u.GetIdx(), out(u.GetIdx())[0]) for u, _ in ends if u.GetChiralTag() in (CW, CCW) and len(out(u.GetIdx())) == 1), None)
    fy = None
    for i in alk:
        q = out(i)
        if skeleton == "B":
            q = [j for j in q if any(j in r and set(alk) <= set(r) for r in rings)]
        if q and m.GetAtomWithIdx(i).GetChiralTag() in (CW, CCW):
            fy = face(m, ring, i, q[0])
            break
    return None if fx is None or fy is None else fx * fy


def approach(dipole, skeleton, form, mapped):
    if dipole not in BENT or skeleton not in ("A", "B"):
        return ""
    s = relative(mapped, skeleton)
    if s is None or form not in ("c", "t"):
        return "unknown"
    return "over" if ((form == "t") == (s > 0)) != (dipole == "nitrone") else "away"


# ------------------------------------------------------------------ tables
def interior():
    """rows of the ten combinations with a substituted aryl (o, m, p) on both reactants"""
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    M = M[(M.dipole + "/" + M.skeleton).isin(CORES) & M.attach_R1.isin(ARYL) & M.attach_R2.isin(ARYL)].copy()
    M["core"] = M.dipole + "/" + M.skeleton
    t = M.ts_id.str.extract(TS_ID.pattern)
    M["r"], M["face"] = t.r, t.face.fillna("")
    return M


def d1_rows():
    """cell -> list of (rxn_id, regio, product); usable rows only: structure not failed, zero known"""
    F = pd.read_csv(EZ / "results" / "forms.csv", keep_default_na=False, dtype=str)
    F = F[(F.set == "D1") & (F.result != "failed")]
    X = pd.read_csv(EZ / "d1_fix.csv", keep_default_na=False, dtype=str).set_index("rxn_id")
    F = F[~F.rxn_id.isin(X.index[X.zero_shift == "drop"])]
    T = pd.read_csv(D1X.parent / "d1_g2" / "results" / "X_targets.csv", dtype=str, usecols=["rxn_id", "ts_id", "product_smiles"]).set_index("rxn_id")
    T = T.loc[F.rxn_id]
    t = T.ts_id.str.extract(TS_ID.pattern)
    cells = {}
    for rid, c, r, p in zip(T.index, t.cell, t.r, T.product_smiles):
        cells.setdefault(c, []).append((rid, r, p))
    form = dict(zip(F.rxn_id, F.want.where(F.want.isin(["c", "t"]), "")))
    return cells, form, X.side.to_dict()


def reference(product, cell, r, cells):
    t = mol(product)
    hit = [(rid, rr) for rid, rr, p in cells.get(cell, []) if t.HasSubstructMatch(mol(p), useChirality=True) or t.HasSubstructMatch(mirrored(p), useChirality=True)]
    if len(hit) > 1:
        hit = [h for h in hit if h[1] == r]
    return hit[0][0] if len(hit) == 1 else ""


def ring_path(rec):
    """bonds between the aryl ring of the dipole and the aryl ring of the alkene or alkyne, in the product"""
    left, right = rec.mapped_smiles.split(">>")
    m = Chem.MolFromSmiles(right)
    dip = {a.GetAtomMapNum() for a in Chem.MolFromSmiles(left.split(".")[0]).GetAtoms()}
    D = Chem.GetDistanceMatrix(m)
    six = [r for r in m.GetRingInfo().AtomRings() if len(r) == 6 and all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    side = [{m.GetAtomWithIdx(i).GetAtomMapNum() in dip for i in r} for r in six]
    X, Y = ([r for r, q in zip(six, side) if q == {v}] for v in (True, False))
    return int(min(D[i][j] for x in X for y in Y for i in x for j in y))


def work(args):
    recs, cells, form, side = args
    out = []
    for job, cell_id, core, r, fc, product, mapped, cx, cy, ch in recs:
        xh, hy, hh = (reference(product, c, r, cells) for c in (cx, cy, ch))
        dipole, sk = core.split("/")
        f = form.get(xh, "")
        s = approach(dipole, sk, f, mapped) if xh else ""
        q = [s] + [side.get(k, "") for k in (xh, hy, hh) if k]
        ok = bool(xh and hy and hh) and s != "unknown" and len({v for v in q if v}) <= 1
        out.append((job, cell_id, core, r, fc, xh, hy, hh, f, s, "/".join(v or "-" for v in q), int(ok)))
    return out


def cmd_pool(n_proc=3):
    M, _seen = interior(), set()
    key = M.core + "|" + M.R2 + "|" + M.r                     # the label r1 / r2 changes its meaning with Y, so the path is measured
    path = {k: NEAR[k.split("|")[0][-1]] - ring_path(x) for k, x in zip(key, M.itertuples()) if k not in _seen and not _seen.add(k)}
    if any(v not in (0, -1) for v in path.values()):
        stop(f"ring paths {path}")
    side_of = dict(zip(M.job_id, key.map({k: "near" if v == 0 else "far" for k, v in path.items()})))
    cells, form, side = d1_rows()
    cols = ["job_id", "cell_id", "core", "r", "face", "product_smiles", "mapped_smiles", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH"]
    recs = list(M[cols].itertuples(index=False, name=None))
    k = 500
    with Pool(n_proc) as p:
        out = [x for part in p.imap(work, ((recs[i:i + k], cells, form, side) for i in range(0, len(recs), k))) for x in part]
    P = pd.DataFrame(out, columns=["job_id", "cell_id", "core", "r", "face", "rxn_XH", "rxn_HY", "rxn_HH", "form", "approach", "sides", "clean"])
    P["side"] = P.job_id.map(side_of)
    RES.mkdir(exist_ok=True)
    with open(RES / "pool.csv.gz", "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(P.to_csv(index=False).encode())
    P["all_refs"] = (P.rxn_XH != "") & (P.rxn_HY != "") & (P.rxn_HH != "")
    C = P.groupby("core").agg(cells=("cell_id", "nunique"), ts=("job_id", "size"), all_refs=("all_refs", "sum"), clean=("clean", "sum")).reset_index()
    C.to_csv(RES / "pool_counts.csv", index=False)
    print(C.to_string())


def pairs(P, seed):
    """one near and one far transition state per cell, drawn as D1X v1 and v2 were: one clean TS of the cell at random, then a
    clean TS on the other side, of the same face where there is one; both TS in the same E/Z form (one reactant zero)"""
    K = P[P.clean == 1].sort_values("job_id")
    out = []
    for k, (core, g) in enumerate(sorted(K.groupby("core"), key=lambda q: q[0])):
        rng = np.random.default_rng([seed, k])
        cells = [list(c.itertuples(index=False)) for _, c in g.groupby("cell_id") if c.side.nunique() == 2]
        for i in rng.permutation(len(cells)):
            c = cells[i]
            for j in rng.permutation(len(c)):
                q = [x for x in c if x.side != c[j].side and x.form == c[j].form]
                q = [x for x in q if x.face == c[j].face] or q
                if q:
                    n, f = sorted((c[j], q[rng.integers(len(q))]), key=lambda x: x.side, reverse=True)
                    out.append((core, c[j].cell_id, n.job_id, f.job_id, n.face, f.face, n.form, n.approach, n.rxn_XH, f.rxn_XH, n.rxn_HY, f.rxn_HY, n.rxn_HH, f.rxn_HH))
                    break
    W = pd.DataFrame(out, columns=["core", "cell_id", "job_id_near", "job_id_far", "face_near", "face_far", "form", "approach", "rxn_XH_near", "rxn_XH_far", "rxn_HY_near", "rxn_HY_far", "rxn_HH_near", "rxn_HH_far"])
    W.insert(1, "rank", W.groupby("core").cumcount() + 1)      # random order of the cells of a core
    return W


def check():
    """approach against ez_side.py on the DFT transition states of the interior; references against anchors_d1x_p4.csv"""
    sys.path.insert(0, str(EZ))
    import ez_side
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    n = bad = 0
    for d in (D1X / "results", D1X / "v2" / "results"):
        lab = {r["job_id"]: r for r in json.loads((d / "labels_d1x.json").read_text())}
        with tarfile.open(d / "geometries_d1x.tar.gz") as t:
            for x in t:
                j, name = x.name.split("/")[-2:]
                if name != "ts.xyz" or j not in lab or lab[j]["dipole"] not in BENT or lab[j]["skeleton"] not in ("A", "B"):
                    continue
                r = lab[j]
                got = ez_side.side(*ez_side.read_xyz(t.extractfile(x).read().decode()), r["formed_pairs_ts"], r["dipole"], r["skeleton"])
                want = approach(r["dipole"], r["skeleton"], r.get("ts_dipole_config") or "", M.at[j, "mapped_smiles"])
                if want != "unknown":
                    n, bad = n + 1, bad + (want != got)
    A = pd.read_csv(D1X / "surrogate" / "results" / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    P = pd.read_csv(RES / "pool.csv.gz", dtype=str, keep_default_na=False).set_index("job_id")
    j = A.index.intersection(P.index)
    usable = {rid for v in d1_rows()[0].values() for rid, _, _ in v}
    diff = {k: int(sum(a != b for a, b in zip(A.loc[j, k], P.loc[j, k]) if a in usable or b)) for k in ("rxn_XH", "rxn_HY", "rxn_HH")}
    S = interior().sample(6000, random_state=1)
    wrong = sum(("near" if ring_path(x) == NEAR[x.skeleton] else "far") != P.at[x.job_id, "side"] for x in S.itertuples())
    print(f"near / far row by row: {len(S)} rows, {wrong} differ")
    print(f"approach side: {n} transition states, {bad} differ | references of {len(j)} earlier rows, different: {diff}")
    if bad or wrong:
        stop("approach side or near / far")


def candidates(P, rule):
    """nitrone + alkene, a few alkenes with many nitrones each: the D1 sum gives one near minus far gap per alkene, whatever the
    nitrone, so the order of the nitrones tests what lies beyond the sum. Chosen on purpose: not part of the random sample"""
    q = rule["candidates"]
    K = P[(P.core == q["core"]) & (P.clean == 1) & P.R2.isin(q["alkenes"]) & P.R1.str[0].isin(q["positions"]) & ~P.R1.str[2:].isin(q["groups_out"])]
    g = K.groupby("cell_id")
    if g.ngroups != q["n_cells"] or (g.size() != 2).any() or (g.side.nunique() != 2).any() or set(K.approach) != {"away"}:
        stop("candidate cells")
    return set(K.job_id)


def cmd_pick():
    """n_cells cells per combination, drawn at random from the cells with a clean transition state in both directions; candidates"""
    P = pd.read_csv(RES / "pool.csv.gz", dtype=str, keep_default_na=False).assign(clean=lambda d: d.clean.astype(int))
    rule = json.loads(RULES.read_text())
    W = pairs(P, rule["seed"])
    C = pd.read_csv(RES / "pool_counts.csv").set_index("core")
    C["eligible"] = W.groupby("core").size()
    W = W[W["rank"] <= rule["n_cells"]]
    C["drawn"] = W.groupby("core").size()
    if len(C) != len(CORES) or (C.drawn != rule["n_cells"]).any():
        stop(f"cells drawn {C.drawn.to_dict()}")
    M = interior().set_index("job_id")
    P["R1"], P["R2"] = M.R1.loc[P.job_id].to_numpy(), M.R2.loc[P.job_id].to_numpy()
    P["sample"], P["candidate"] = (P.job_id.isin(x).astype(int) for x in (set(W.job_id_near) | set(W.job_id_far), candidates(P, rule)))
    R = P.loc[P["sample"] + P.candidate > 0, ["job_id", "cell_id", "core", "R1", "R2", "side", "form", "approach", "rxn_XH", "rxn_HY", "rxn_HH", "sample", "candidate"]]
    R = R.sort_values(["core", "cell_id", "side"]).reset_index(drop=True)
    g = R.groupby("cell_id")
    if R.job_id.duplicated().any() or (g.side.nunique() != 2).any() or (g.size() != 2).any() or (g[["sample", "candidate"]].nunique() != 1).any().any() or (R[["rxn_XH", "rxn_HY", "rxn_HH"]] == "").any().any():
        stop("a row twice, a cell without both directions, or a missing reference")
    R.to_csv(RES / "rows_tf.csv", index=False)
    C.reset_index().to_csv(RES / "pool_counts.csv", index=False)
    print(C.to_string(), "\ntransition states", len(R), "| sample", R["sample"].sum(), "| candidates", R.candidate.sum(), "| both", (R["sample"] * R.candidate).sum())


if __name__ == "__main__":
    dict(pool=cmd_pool, pick=cmd_pick, check=check)[sys.argv[1]]()
