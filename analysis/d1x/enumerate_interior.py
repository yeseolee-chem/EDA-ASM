#!/usr/bin/env python3
"""enumerate_interior.py — D1X Phase N (docs/specs/D1X.md 3): interior reactions (R1 = X and R2 = Y) of the 20 cores.

    python enumerate_interior.py explore [--workers N] [--out DIR]   # gate N-1 (D1 reproduction) + rule diagnostics
    python enumerate_interior.py build   [--workers N] [--out DIR]   # interior manifest + gates N-2 .. N-4

The code that wrote d1_manifest.csv is not in $D1RUN or in any repository (DECISIONS), so the rules of
SPEC_D1_RUN appendix B are implemented here; N-1 must reproduce every D1 row of the 20 cores before `build` is used:
- reactants: the D1 dipole_smiles / dipolarophile_smiles strings as written; mapped reactants = dipole atoms then
  dipolarophile atoms, map = position + 1 (checked against every D1 row in `explore`);
- dipole backbone (t_other, c, t_anion) by one SMARTS per dipole type; the reacting bond of the dipolarophile is its only
  non-aromatic C=C / C#C; orientation 0 (= r1) bonds t_anion to the reacting atom written first in dipolarophile_smiles;
- product: charges of t_anion and c to 0, bond order c-t_other and of the reacting bond minus 1, two new single bonds;
- stereo (appendix B): every carbon stereocentre of the ring system that contains the new ring is flipped on its own,
  except norbornene: its frame (2 bridgeheads + 2 ring-junction carbons) is read from one ETKDG geometry, bridgeheads are
  never flipped and the junction pair is flipped together (exo <-> endo); mirror images are one row
  (key = min(SMILES, mirror SMILES)); two orientations with equal mirror-folded sets are one regio;
- face (norbornene): exo when the C7 bridge and the dipole atoms lie on the same side of the junction (3D dot product);
- stereo_index within (cell, regio): exo rows first, then by the stored product SMILES (byte order).
Runs in the D1 venv (rdkit 2024.03.2), the interpreter of the D1 run.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdCIPLabeler
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

RDLogger.DisableLog("rdApp.*")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

CW, CCW, UNSPEC = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_UNSPECIFIED
SINGLE, DOUBLE, TRIPLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE
# dipole backbone: SMARTS and the positions of (t_other, c, t_anion) in the match
DIPOLE_PAT = {3: ("[#6]#[N+]-[O-]", (0, 1, 2)), 5: ("[N-]-[N+]#[N]", (2, 1, 0)), 6: ("[#6]=[N+]-[CH2-]", (0, 1, 2)),
              8: ("[#6]=[N+]-[O-]", (0, 1, 2)), 11: ("[#6]=[O+]-[CH2-]", (0, 1, 2))}
_PATS = {k: (Chem.MolFromSmarts(s), r) for k, (s, r) in DIPOLE_PAT.items()}
_DPL = Chem.MolFromSmarts("[#6;!a]=,#[#6;!a]")
FACE_SIGN = float(os.environ.get("D1X_FACE_SIGN", "1"))   # exo when sign * dot > 0 (checked on D1 in `explore`)
REP_RULE = os.environ.get("D1X_REP", "min")               # representative of a mirror pair in `build`
EMBED_SEEDS = (0xD1A, 11, 42, 7, 2026)


# ================================================================ chemistry
def dipole_roles(dmol, dipole_no):
    patt, (io, ic, ia) = _PATS[dipole_no]
    hits = dmol.GetSubstructMatches(patt, uniquify=True)
    if len(hits) != 1:
        raise ValueError(f"dipole pattern {DIPOLE_PAT[dipole_no][0]}: {len(hits)} hits")
    h = hits[0]
    return h[io], h[ic], h[ia]


def dpl_atoms(pmol):
    hits = pmol.GetSubstructMatches(_DPL, uniquify=True)
    if len(hits) != 1:
        raise ValueError(f"dipolarophile reacting bond: {len(hits)} hits")
    return tuple(sorted(hits[0]))


def lower(bt):
    return DOUBLE if bt == TRIPLE else SINGLE


def build_product(dmol, pmol, roles, pa, orient):
    """Product mol (atoms: dipole then dipolarophile, input order), new-ring atoms, formed bonds (product indices)."""
    nd = dmol.GetNumAtoms()
    t_other, c, t_anion = roles
    p1, p2 = pa
    a, b = (p1, p2) if orient == 0 else (p2, p1)
    rw = Chem.RWMol(Chem.CombineMols(dmol, pmol))
    for i in (t_anion, c):
        rw.GetAtomWithIdx(i).SetFormalCharge(0)
    for u, v in ((c, t_other), (p1 + nd, p2 + nd)):
        bd = rw.GetBondBetweenAtoms(u, v)
        bd.SetBondType(lower(bd.GetBondType()))
        bd.SetStereo(Chem.BondStereo.STEREONONE)
    rw.AddBond(t_anion, a + nd, SINGLE)
    rw.AddBond(t_other, b + nd, SINGLE)
    m = rw.GetMol()
    for at in m.GetAtoms():
        at.SetChiralTag(UNSPEC)
    Chem.SanitizeMol(m)
    ring = (t_other, c, t_anion, a + nd, b + nd)
    return m, ring, ((t_anion, a + nd), (t_other, b + nd))


def ring_system(m, ring):
    S = set(ring)
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]
    changed = True
    while changed:
        changed = False
        for r in rings:
            if len(r & S) >= 2 and not r <= S:
                S |= r
                changed = True
    return S


def candidate_centers(m, system):
    si = Chem.FindPotentialStereo(Chem.Mol(m), cleanIt=True, flagPossible=True)
    return sorted(x.centeredOn for x in si if x.type == Chem.StereoType.Atom_Tetrahedral
                  and m.GetAtomWithIdx(x.centeredOn).GetAtomicNum() == 6 and x.centeredOn in system)


def canon(mm):
    m2 = Chem.Mol(mm)
    Chem.AssignStereochemistry(m2, cleanIt=True, force=True)
    return Chem.MolToSmiles(m2)


def mirror(mm):
    m2 = Chem.Mol(mm)
    for a in m2.GetAtoms():
        t = a.GetChiralTag()
        if t == CW:
            a.SetChiralTag(CCW)
        elif t == CCW:
            a.SetChiralTag(CW)
    return m2


def flip(atom):
    t = atom.GetChiralTag()
    atom.SetChiralTag(CCW if t == CW else CW)


def mirror_key(smiles):
    m = Chem.MolFromSmiles(smiles)
    s = Chem.MolToSmiles(m)
    return min(s, canon(mirror(m))), s


def norbornane(pmol, nd):
    """(C7, (bridgehead, bridgehead)) product indices of a norbornene dipolarophile, else None."""
    ri = pmol.GetRingInfo()
    two = [a.GetIdx() for a in pmol.GetAtoms() if ri.NumAtomRings(a.GetIdx()) == 2]
    if len(two) != 3:
        return None
    c7 = [i for i in two if all(pmol.GetBondBetweenAtoms(i, j) for j in two if j != i)]
    if len(c7) != 1:
        return None
    return c7[0] + nd, tuple(i + nd for i in two if i != c7[0])


def frame_from_3d(prod, frame, ring, nb, pa, nd):
    """Product with chiral tags on the norbornane frame atoms only (from one ETKDG geometry), and the exo/endo dot."""
    for seed in EMBED_SEEDS:
        mh = Chem.AddHs(prod)
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, p) != 0:
            continue
        Chem.AssignStereochemistryFrom3D(mh)
        m3 = Chem.RemoveHs(mh)
        if any(m3.GetAtomWithIdx(i).GetChiralTag() not in (CW, CCW) for i in frame):
            continue
        base = frame_only(m3, frame, prod)
        # the frame read from this geometry must be a real norbornane: it embeds again with the tags enforced and the
        # new geometry has the same frame (a distorted first geometry can give an impossible bridgehead/junction set)
        bh = Chem.AddHs(base)
        q = AllChem.ETKDGv3()
        q.randomSeed = seed
        q.useRandomCoords = True
        q.enforceChirality = True
        if AllChem.EmbedMolecule(bh, q) != 0:
            continue
        chk = Chem.Mol(bh)
        Chem.AssignStereochemistryFrom3D(chk)
        if canon(frame_only(Chem.RemoveHs(chk), frame, prod)) != canon(base):
            continue
        X = bh.GetConformer().GetPositions()
        # exo: the dipole atoms bonded to the junction lie on the same side of the plane (bridgeheads + junction) as C7
        P = X[list(frame)]
        cen = P.mean(axis=0)
        nrm = np.linalg.svd(P - cen)[2][-1]
        side_c7 = float(np.dot(X[nb[0]] - cen, nrm))
        s_a, s_b = (float(np.dot(X[i] - cen, nrm)) for i in (ring[2], ring[0]))
        if s_a * s_b <= 0:
            continue                    # trans-fused junction: embeddable, but not a suprafacial [3+2] product
        return base, side_c7 * (s_a + s_b) / 2, seed
    raise ValueError("norbornane frame: no valid embedding")


def frame_only(m, frame, prod):
    """copy of m with chiral tags on the frame atoms only and the bond stereo of prod."""
    base = Chem.Mol(m)
    for a in base.GetAtoms():
        if a.GetIdx() not in frame:
            a.SetChiralTag(UNSPEC)
    for b in base.GetBonds():
        b.SetStereo(prod.GetBondWithIdx(b.GetIdx()).GetStereo())
        b.SetBondDir(Chem.BondDir.NONE)
    return base


def face_name(dot):
    return "exo" if FACE_SIGN * dot > 0 else "endo"


def cip_labels(mm):
    m2 = Chem.Mol(mm)
    rdCIPLabeler.AssignCIPLabels(m2)
    return {a.GetIdx(): a.GetProp("_CIPCode") for a in m2.GetAtoms() if a.HasProp("_CIPCode")}


def enum_order(flat):
    """canonical SMILES of the stereoisomers of `flat` in RDKit EnumerateStereoisomers order (representative rules)."""
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True, tryEmbedding=False)
    return [canon(iso) for iso in EnumerateStereoisomers(Chem.Mol(flat), options=opts)]


# ================================================================ one orientation, one cell
def orientation(dmol, pmol, dipole_no, orient, skeleton):
    nd = dmol.GetNumAtoms()
    roles = dipole_roles(dmol, dipole_no)
    pa = dpl_atoms(pmol)
    prod, ring, formed = build_product(dmol, pmol, roles, pa, orient)
    system = ring_system(prod, ring)
    cands = candidate_centers(prod, system)
    nb = norbornane(pmol, nd) if skeleton == "B" else None
    bridged = nb is not None
    iso = {}                                              # SMILES -> (mol, frame index)
    dot0 = 0.0
    if bridged:
        junction = (pa[0] + nd, pa[1] + nd)
        frame = (*nb[1], *junction)
        if not all(i in cands for i in frame):
            raise ValueError(f"norbornane frame {frame} not all stereocentres {cands}")
        base, dot0, _ = frame_from_3d(prod, frame, ring, nb, pa, nd)
        others = [i for i in cands if i not in frame]
        for fr in (0, 1):
            for bits in itertools.product((0, 1), repeat=len(others)):
                mm = Chem.Mol(base)
                if fr:
                    for j in junction:
                        flip(mm.GetAtomWithIdx(j))
                for i, bt in zip(others, bits):
                    mm.GetAtomWithIdx(i).SetChiralTag(CW if bt else CCW)
                Chem.AssignStereochemistry(mm, cleanIt=True, force=True)
                iso.setdefault(Chem.MolToSmiles(mm), (mm, fr))
    else:
        for bits in itertools.product((0, 1), repeat=len(cands)):
            mm = Chem.Mol(prod)
            for i, bt in zip(cands, bits):
                mm.GetAtomWithIdx(i).SetChiralTag(CW if bt else CCW)
            Chem.AssignStereochemistry(mm, cleanIt=True, force=True)
            iso.setdefault(Chem.MolToSmiles(mm), (mm, 0))
    classes = {}
    for s, (mm, fr) in iso.items():
        mi = mirror(mm)
        Chem.AssignStereochemistry(mi, cleanIt=True, force=True)
        ms = Chem.MolToSmiles(mi)
        cl = classes.setdefault(min(s, ms), {})
        cl.setdefault(s, dict(smiles=s, mol=mm, fr=fr))
        cl.setdefault(ms, dict(smiles=ms, mol=mi, fr=fr))     # norbornene: the mirror frame is never enumerated itself
    classes = {k: list(v.values()) for k, v in classes.items()}
    e = len(cands) - (2 if bridged else 0)
    return dict(prod=prod, ring=ring, formed=formed, cands=cands, classes=classes, e=e,
                expect=(2 ** (e - 1) if e >= 1 else 1), nb=nb, pa=pa, nd=nd, bridged=bridged, dot0=dot0)


def class_face(o, cls):
    if not o["bridged"]:
        return "", 0.0
    frs = {x["fr"] for x in cls}
    if len(frs) != 1:
        raise ValueError("mirror class mixes exo and endo frames")
    fr = frs.pop()
    dot = o["dot0"] if fr == 0 else -o["dot0"]
    return face_name(dot), dot


def mapped_reaction(dmol, pmol, rep_mol):
    nd = dmol.GetNumAtoms()
    dm, pm = Chem.Mol(dmol), Chem.Mol(pmol)
    for i, a in enumerate(dm.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    for i, a in enumerate(pm.GetAtoms()):
        a.SetAtomMapNum(nd + i + 1)
    pr = Chem.Mol(rep_mol)
    for i, a in enumerate(pr.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    return (Chem.MolToSmiles(dm, canonical=False) + "." + Chem.MolToSmiles(pm, canonical=False) + ">>"
            + Chem.MolToSmiles(pr))


def representatives(cls, cands, fco, fmo, nb):
    """Candidate representative rules for one mirror class (explore only)."""
    sm = sorted(x["smiles"] for x in cls)
    out = dict(min=sm[0], max=sm[-1])
    if len(cls) == 1:
        for k in ("enum_canon", "enum_built", "low_ccw", "high_ccw", "low_R", "bh_ccw", "bh_R"):
            out[k] = cls[0]["smiles"]
        return out
    sset = {x["smiles"] for x in cls}
    out["enum_canon"] = next((s for s in fco if s in sset), None)
    out["enum_built"] = next((s for s in fmo if s in sset), None)

    def pick(pred):
        hits = [x["smiles"] for x in cls if pred(x["mol"])]
        return hits[0] if len(hits) == 1 else None
    lo, hi = cands[0], cands[-1]
    out["low_ccw"] = pick(lambda m: m.GetAtomWithIdx(lo).GetChiralTag() == CCW)
    out["high_ccw"] = pick(lambda m: m.GetAtomWithIdx(hi).GetChiralTag() == CCW)
    out["low_R"] = pick(lambda m: cip_labels(m).get(lo) == "R")
    if nb is not None:
        bh = min(nb[1])
        out["bh_ccw"] = pick(lambda m: m.GetAtomWithIdx(bh).GetChiralTag() == CCW)
        out["bh_R"] = pick(lambda m: cip_labels(m).get(bh) == "R")
    else:
        out["bh_ccw"] = out["bh_R"] = None
    return out


RULES = ("min", "max", "enum_canon", "enum_built", "low_ccw", "high_ccw", "low_R", "bh_ccw", "bh_R")


def enumerate_cell(dip_smiles, dpl_smiles, dipole_no, skeleton, explore=False, rep_rule=REP_RULE):
    """Rows of one reactant combination (cell): dicts with k, nk, key, face, rep, ...; stereo_index and n_siblings set."""
    dmol, pmol = Chem.MolFromSmiles(dip_smiles), Chem.MolFromSmiles(dpl_smiles)
    o0 = orientation(dmol, pmol, dipole_no, 0, skeleton)
    o1 = orientation(dmol, pmol, dipole_no, 1, skeleton)
    regios = [o0] if set(o0["classes"]) == set(o1["classes"]) else [o0, o1]
    rows = []
    for k, o in enumerate(regios, start=1):
        fco = enum_order(Chem.MolFromSmiles(Chem.MolToSmiles(o["prod"]))) if explore else []
        fmo = enum_order(o["prod"]) if explore else []
        r3 = rule3d_orientation(o, rep_rule) if rep_rule.startswith("rule3d") else None
        krows = []
        for key, cls in o["classes"].items():
            face, dot = class_face(o, cls)
            reps = representatives(cls, o["cands"], fco, fmo, o["nb"]) if explore else {}
            if r3 is not None and r3.get(key) in {x["smiles"] for x in cls}:
                rep, how = r3[key], "rule3d"
            elif rep_rule == "max":
                rep, how = max(x["smiles"] for x in cls), "max"
            else:
                rep, how = key, ("min" if rep_rule == "min" else "rule3d_fallback_min")
            rep_mol = next(x["mol"] for x in cls if x["smiles"] == rep)
            krows.append(dict(k=k, nk=len(regios), key=key, face=face, dot=dot, rep=rep, rep_how=how, rep_mol=rep_mol, reps=reps,
                              n_members=len(cls), n_class=len(o["classes"]), e=o["e"], expect=o["expect"],
                              formed=o["formed"]))
        krows.sort(key=lambda r: (0 if r["face"] in ("exo", "") else 1, r["rep"]))
        for i, r in enumerate(krows, start=1):
            r["stereo_index"], r["n_siblings"] = i, len(krows)
        rows += krows
    return rows, (dmol, pmol)


# ================================================================ D1 comparison (gate N-1)
def formed_from_mapped(mapped):
    r_str, p_str = mapped.split(">>")
    rmols = [Chem.MolFromSmiles(s) for s in r_str.split(".")]
    pmol = Chem.MolFromSmiles(p_str)

    def bonds(m):
        return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))) for b in m.GetBonds()}
    return rmols, bonds(pmol) - set().union(*[bonds(m) for m in rmols])


def autos(mol):
    return mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=20000)


def same_mapping(f_us, f_d1, dmol, pmol):
    """formed bonds (map-number pairs) equal up to automorphisms of the two reactants."""
    if f_us == f_d1:
        return True
    nd = dmol.GetNumAtoms()
    for ad in autos(dmol):
        for ap in autos(pmol):
            def mp(m):
                return ad[m - 1] + 1 if m <= nd else ap[m - nd - 1] + nd + 1
            if {tuple(sorted((mp(x), mp(y)))) for x, y in f_us} == f_d1:
                return True
    return False


def rank_order(lst, key):
    """{job: 1-based rank} of lst sorted by (face rank, key)."""
    srt = sorted(lst, key=lambda x: (0 if x["face_d1"] in ("exo", "") else 1, key(x)))
    return {x["job_id"]: i for i, x in enumerate(srt, start=1)}


def compare_cell(args):
    """One D1 cell: our enumeration against the D1 rows."""
    cell_id, rows = args
    r0 = rows[0]
    out = dict(cell_id=cell_id, core=r0["core"], series=r0["series"], n_d1=len(rows), problems=[])
    try:
        ours, (dmol, pmol) = enumerate_cell(r0["dipole_smiles"], r0["dipolarophile_smiles"], int(r0["dipole_no"]),
                                            r0["skeleton"], explore=True)
    except Exception as e:  # noqa: BLE001
        out["problems"].append(f"enumerate: {type(e).__name__}: {e}")
        return out
    rm, _ = formed_from_mapped(r0["mapped_smiles"])
    seq_d1 = [a.GetSymbol() for m in rm for a in sorted(m.GetAtoms(), key=lambda a: a.GetAtomMapNum())]
    seq_us = [a.GetSymbol() for a in dmol.GetAtoms()] + [a.GetSymbol() for a in pmol.GetAtoms()]
    maps_d1 = sorted(a.GetAtomMapNum() for m in rm for a in m.GetAtoms())
    out["order_ok"] = bool(seq_d1 == seq_us and maps_d1 == list(range(1, len(seq_us) + 1)))
    if not out["order_ok"]:
        out["problems"].append("reactant atom order differs from dipole_smiles+dipolarophile_smiles")
    nk = {int(r["regio"].split("/")[1]) for r in rows}
    out["nk_d1"], out["nk_us"] = sorted(nk), ours[0]["nk"]
    if nk != {ours[0]["nk"]}:
        out["problems"].append(f"regio count d1 {sorted(nk)} us {ours[0]['nk']}")
    out["rows_us"] = len(ours)
    if len(ours) != len(rows):
        out["problems"].append(f"rows d1 {len(rows)} us {len(ours)}")
    by_key = {(o["k"], o["key"]): o for o in ours}
    recs = []
    for r in rows:
        k = int(r["regio"].split("/")[0][1:])
        key, d1s = mirror_key(r["product_smiles"])
        o = by_key.get((k, key))
        rec = dict(job_id=r["job_id"], k=k, face_d1=r["face"], si_d1=int(r["stereo_index"]), ns_d1=int(r["n_siblings"]),
                   found=o is not None, d1_stored=d1s, key=key)
        if o is None:
            out["problems"].append(f"{r['job_id']}: product not among ours (k={k})")
            recs.append(rec)
            continue
        _, f_d1 = formed_from_mapped(r["mapped_smiles"])
        f_us = {tuple(sorted((x + 1, y + 1))) for x, y in o["formed"]}
        rec.update(face_us=o["face"], dot=o["dot"], n_members=o["n_members"], e=o["e"],
                   expect=o["expect"], n_class=o["n_class"], ns_us=o["n_siblings"], si_us=o["stereo_index"],
                   face_ok=o["face"] == r["face"], ns_ok=o["n_siblings"] == int(r["n_siblings"]),
                   rep_ok=o["rep"] == d1s, rep_how=o["rep_how"],
                   map_ok=same_mapping(f_us, f_d1, dmol, pmol),
                   rxn_ok=(".".join(sorted([r["dipole_smiles"], r["dipolarophile_smiles"]])) + ">>" + r["product_smiles"]
                           == r["rxn_smiles"]),
                   heavy_ok=int(r["n_heavy"]) == dmol.GetNumAtoms() + pmol.GetNumAtoms(),
                   rules={rule: (o["reps"].get(rule) == d1s) for rule in RULES})
        for f in ("face_ok", "ns_ok", "map_ok"):
            if not rec[f]:
                out["problems"].append(f"{r['job_id']}: {f} false")
        recs.append(rec)
    # stereo_index: D1's order vs (face, stored SMILES) / (face, mirror key)
    by_k = collections.defaultdict(list)
    for rec in recs:
        by_k[rec["k"]].append(rec)
    ord_stored = ord_key = True
    for lst in by_k.values():
        a = rank_order(lst, lambda x: x["d1_stored"])
        b = rank_order(lst, lambda x: x["key"])
        ord_stored &= all(a[x["job_id"]] == x["si_d1"] for x in lst)
        ord_key &= all(b[x["job_id"]] == x["si_d1"] for x in lst)
    si_rule = {}
    for rule in RULES:
        ok = True
        for lst in by_k.values():
            if not all(x.get("found") for x in lst):
                ok = False
                break
            reps = {x["job_id"]: by_key[(x["k"], x["key"])]["reps"].get(rule) for x in lst}
            if any(v is None for v in reps.values()):
                ok = False
                break
            a = rank_order(lst, lambda x: reps[x["job_id"]])
            ok &= all(a[x["job_id"]] == x["si_d1"] for x in lst)
        si_rule[rule] = ok
    out.update(recs=recs, d1_order_stored=ord_stored, d1_order_key=ord_key, si_rule=si_rule,
               si_us_ok=all(x.get("si_us") == x["si_d1"] for x in recs))
    # N-1 verdict: all fields; product compared mirror-folded; stereo_index by D1's ordering rule on its stored SMILES
    out["n1_ok"] = bool(not out["problems"] and ord_stored and all(x.get("found") for x in recs))
    if out["problems"] or not out["n1_ok"]:
        out["detail"] = dict(dipole=r0["dipole_smiles"], dipolarophile=r0["dipolarophile_smiles"],
                             ours=[(o["k"], o["face"], round(o["dot"], 3), o["stereo_index"], o["key"]) for o in ours],
                             d1=[(r["job_id"], r["regio"], r["face"], r["stereo_index"], mirror_key(r["product_smiles"])[0])
                                 for r in rows])
    return out


def load_d1():
    return pd.read_csv(C.D1_MANIFEST, keep_default_na=False, dtype=str)


def cmd_explore(a):
    t0 = time.time()
    M = load_d1()
    M20 = M[M.core.isin(C.CORES)]
    cells = [(cid, g.to_dict("records")) for cid, g in M20.groupby("cell_id", sort=True)]
    print(f"rdkit {rdBase.rdkitVersion}; D1 20-core rows {len(M20)} cells {len(cells)} (spec {C.D1_20})", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(compare_cell, cells, chunksize=4))
    res.sort(key=lambda r: r["cell_id"])
    recs = [x for r in res for x in r.get("recs", [])]
    found = [x for x in recs if x.get("found")]
    face_rows = [x for x in found if x["face_d1"]]
    dex = [x["dot"] for x in face_rows if x["face_d1"] == "exo"]
    den = [x["dot"] for x in face_rows if x["face_d1"] == "endo"]
    pairs = [x for x in found if x.get("n_members") == 2]
    summ = dict(
        rdkit=rdBase.rdkitVersion, face_sign=FACE_SIGN, n_cells=len(res), n_rows_d1=len(M20),
        by_series={s: int((M20.series == s).sum()) for s in ("R1", "R2")},
        n1_cells_ok=sum(1 for r in res if r.get("n1_ok")), n1_rows_ok=sum(r["n_d1"] for r in res if r.get("n1_ok")),
        cells_with_problems=sum(1 for r in res if r["problems"]), rows_found=len(found),
        order_ok_cells=sum(1 for r in res if r.get("order_ok")), map_ok=sum(1 for x in found if x.get("map_ok")),
        rxn_ok=sum(1 for x in found if x.get("rxn_ok")), heavy_ok=sum(1 for x in found if x.get("heavy_ok")),
        face_rows=len(face_rows), face_ok=sum(1 for x in face_rows if x.get("face_ok")),
        dot_exo=[min(dex, default=None), max(dex, default=None)], dot_endo=[min(den, default=None), max(den, default=None)],
        ns_ok=sum(1 for x in found if x.get("ns_ok")), si_us_ok_cells=sum(1 for r in res if r.get("si_us_ok")),
        rep_rule=REP_RULE, rep_ok_rows=sum(1 for x in found if x.get("rep_ok")),
        rep_how=dict(collections.Counter(x.get("rep_how") for x in found)),
        rep_ok_cells=sum(1 for r in res if r.get("recs") and all(x.get("rep_ok") for x in r["recs"])),
        d1_order_stored_cells=sum(1 for r in res if r.get("d1_order_stored")),
        d1_order_key_cells=sum(1 for r in res if r.get("d1_order_key")),
        count_rule_ok=sum(1 for x in found if x.get("n_class") == x.get("expect")),
        pair_rows=len(pairs), rule_rows_match={rule: sum(x["rules"][rule] for x in pairs) for rule in RULES},
        rule_cells_si={rule: sum(1 for r in res if r.get("si_rule", {}).get(rule)) for rule in RULES},
        problems=[dict(cell=r["cell_id"], p=r["problems"][:4]) for r in res if r["problems"]][:200],
        wall_s=round(time.time() - t0, 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / "explore_summary.json", summ)
    C.write_json(out / "explore_problems.json", [dict(cell=r["cell_id"], problems=r["problems"], detail=r.get("detail"))
                                                  for r in res if r.get("detail")])
    flat = []
    for r in res:
        for x in r.get("recs", []):
            y = {k: v for k, v in x.items() if k != "rules"}
            y.update({f"rule_{k}": v for k, v in x.get("rules", {}).items()})
            y.update(cell_id=r["cell_id"], core=r["core"], series=r["series"])
            flat.append(y)
    pd.DataFrame(flat).to_csv(out / "explore_rows.csv", index=False)
    pd.DataFrame([dict(cell_id=r["cell_id"], core=r["core"], series=r["series"], n_d1=r["n_d1"], rows_us=r.get("rows_us"),
                       order_ok=r.get("order_ok"), n1_ok=r.get("n1_ok"), d1_order_stored=r.get("d1_order_stored"),
                       problems=" | ".join(r["problems"]), **{f"si_{k}": v for k, v in r.get("si_rule", {}).items()})
                  for r in res]).to_csv(out / "explore_cells.csv", index=False)
    print(json.dumps({k: v for k, v in summ.items() if k != "problems"}, indent=1), flush=True)
    for p in summ["problems"][:30]:
        print("  ", p)
    return 0


# ================================================================ representative probe (explore only)
PROBE_SEEDS = (20261003, 42, 0, 1, 7, 11, 2026, 61453, 12345)


def _embed_base(m, seed, how):
    mh = Chem.AddHs(m)
    if how == "plain":
        rc = AllChem.EmbedMolecule(mh, randomSeed=seed)
    else:
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.useRandomCoords = how == "v3rc"
        rc = AllChem.EmbedMolecule(mh, p)
    if rc != 0:
        return None
    Chem.AssignStereochemistryFrom3D(mh)
    m3 = Chem.RemoveHs(mh)
    si = Chem.FindPotentialStereo(Chem.Mol(m), cleanIt=True, flagPossible=True)
    keep = {x.centeredOn for x in si if x.type == Chem.StereoType.Atom_Tetrahedral and m.GetAtomWithIdx(x.centeredOn).GetAtomicNum() == 6}
    for a in m3.GetAtoms():
        if a.GetIdx() not in keep:
            a.SetChiralTag(UNSPEC)
    for b in m3.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    return canon(m3)


def probe_cell(args):
    """does a 3D embedding of the flat product (seed, method, atom order) give D1's stored enantiomer of its class?"""
    cell_id, rows = args
    r0 = rows[0]
    if r0["skeleton"] == "B":
        return None
    stored = {mirror_key(r["product_smiles"])[0]: mirror_key(r["product_smiles"])[1] for r in rows if int(r["regio"][1]) == 1}
    if not any("@" in s for s in stored.values()):
        return None
    dmol, pmol = Chem.MolFromSmiles(r0["dipole_smiles"]), Chem.MolFromSmiles(r0["dipolarophile_smiles"])
    o0 = orientation(dmol, pmol, int(r0["dipole_no"]), 0, r0["skeleton"])
    r1 = next(r for r in rows if int(r["regio"][1]) == 1)
    pm = Chem.MolFromSmiles(r1["mapped_smiles"].split(">>")[1])
    for a in pm.GetAtoms():
        a.SetAtomMapNum(0)
        a.SetChiralTag(UNSPEC)
    flat_canon = Chem.MolFromSmiles(Chem.MolToSmiles(o0["prod"]))
    orders = {"built": o0["prod"], "d1mapped": Chem.MolFromSmiles(Chem.MolToSmiles(pm, canonical=False)), "canon": flat_canon}
    out = {}
    for oname, m in orders.items():
        for how in ("plain", "v3", "v3rc"):
            for s in PROBE_SEEDS:
                b = _embed_base(m, s, how)
                if b is None:
                    out[f"{oname}|{how}|{s}"] = None
                    continue
                k, bs = mirror_key(b)
                out[f"{oname}|{how}|{s}"] = (stored.get(k) == bs) if k in stored else None
    return out


def d1_order_mol(prod_mapped_flat):
    """the product in the atom order of its canonical atom-mapped SMILES without stereo (maps kept -> {new idx: map})."""
    s = Chem.MolToSmiles(prod_mapped_flat)
    m = Chem.MolFromSmiles(s)
    maps = {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms()}
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return m, maps


def rule3d_reps(m, cand_idx, junction=None, seed=7, how="plain", fastest="last", jpos="first"):
    """{mirror key: representative SMILES} by the 3D rule: embed m (its own atom order), stereo from 3D = base; flip
    elements (each candidate centre; norbornene: the junction pair as one element, bridgeheads never) in
    itertools.product order; the first configuration met in each mirror class is its representative."""
    mh = Chem.AddHs(m)
    if how == "plain":
        rc = AllChem.EmbedMolecule(mh, randomSeed=seed)
    else:
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        rc = AllChem.EmbedMolecule(mh, p)
    if rc != 0:
        return None
    Chem.AssignStereochemistryFrom3D(mh)
    m3 = Chem.RemoveHs(mh)
    keep = set(cand_idx)
    for at in m3.GetAtoms():
        if at.GetIdx() not in keep:
            at.SetChiralTag(UNSPEC)
    for b in m3.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)
    if any(m3.GetAtomWithIdx(i).GetChiralTag() not in (CW, CCW) for i in keep):
        return None
    if junction is not None:
        bh = set(cand_idx) - set(junction["junction"]) - set(junction["others"])
        elems = [tuple(junction["junction"])] + [(i,) for i in sorted(junction["others"])]
        if jpos == "last":
            elems = elems[1:] + elems[:1]
    else:
        elems = [(i,) for i in sorted(cand_idx)]
    reps = {}
    for bits in itertools.product((0, 1), repeat=len(elems)):
        bb = bits if fastest == "last" else bits[::-1]
        mm = Chem.Mol(m3)
        for el, f in zip(elems, bb):
            if f:
                for i in el:
                    flip(mm.GetAtomWithIdx(i))
        s = canon(mm)
        reps.setdefault(min(s, canon(mirror(Chem.MolFromSmiles(s)))), s)
    return reps


def rule3d_orientation(o, rule):
    """D-18 representatives of one orientation: rule = 'rule3d:<nostereo>:<last|first>:<first|last>' (atom order,
    fastest flip element, position of the norbornene junction element)."""
    _, src, fast, jp = (rule.split(":") + ["nostereo", "last", "first"])[:4]
    pm = Chem.Mol(o["prod"])
    for i, a in enumerate(pm.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    m, maps = d1_order_mol(pm)
    inv = {v: i for i, v in maps.items()}
    cidx = [inv[i + 1] for i in o["cands"]]
    junction = None
    if o["bridged"]:
        jn = [inv[i + 1] for i in (o["pa"][0] + o["nd"], o["pa"][1] + o["nd"])]
        bhs = [inv[i + 1] for i in o["nb"][1]]
        junction = dict(junction=jn, others=[c for c in cidx if c not in jn and c not in bhs])
    return rule3d_reps(m, cidx, junction, 7, "plain", fast, jp) or {}


def probe2_cell(args):
    cell_id, rows = args
    r0 = rows[0]
    dmol, pmol = Chem.MolFromSmiles(r0["dipole_smiles"]), Chem.MolFromSmiles(r0["dipolarophile_smiles"])
    out = {}
    by_k = collections.defaultdict(list)
    for r in rows:
        by_k[int(r["regio"].split("/")[0][1:])].append(r)
    variants = [(src, how, fast, jp) for src in ("nostereo", "d1str") for how in ("plain",) for fast in ("last", "first")
                for jp in (("first", "last") if r0["skeleton"] == "B" else ("first",))]
    for k, rr in by_k.items():
        stored = {mirror_key(r["product_smiles"])[0]: mirror_key(r["product_smiles"])[1] for r in rr}
        if not any("@" in s for s in stored.values()):
            continue
        pm = Chem.MolFromSmiles(rr[0]["mapped_smiles"].split(">>")[1])
        for a in pm.GetAtoms():
            a.SetChiralTag(UNSPEC)
        for b in pm.GetBonds():
            b.SetStereo(Chem.BondStereo.STEREONONE)
        for src, how, fast, jp in variants:
            if src == "nostereo":
                m, maps = d1_order_mol(pm)
            else:
                m = Chem.MolFromSmiles(Chem.MolToSmiles(pm, canonical=False))
                maps = {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms()}
                for a in m.GetAtoms():
                    a.SetAtomMapNum(0)
            inv = {v: i for i, v in maps.items()}
            # candidate centres = carbon stereocentres of the new ring system (construction indices = map - 1)
            o = orientation(dmol, pmol, int(r0["dipole_no"]), k - 1, r0["skeleton"]) if True else None
            cidx = [inv[i + 1] for i in o["cands"]]
            junction = None
            if o["bridged"]:
                jn = [inv[i + 1] for i in (o["pa"][0] + o["nd"], o["pa"][1] + o["nd"])]
                bhs = [inv[i + 1] for i in o["nb"][1]]
                junction = dict(junction=jn, others=[c for c in cidx if c not in jn and c not in bhs])
            reps = rule3d_reps(m, cidx, junction, 7, how, fast, jp)
            key = f"{src}|{how}|{fast}|{jp}"
            if reps is None:
                out[key] = None
                continue
            out[key] = all(reps.get(kk) == s for kk, s in stored.items()) and set(reps) == set(stored)
            out[key + "|rows"] = (sum(reps.get(kk) == s for kk, s in stored.items()), len(stored))
    return cell_id, r0["skeleton"], out


def cmd_probe3d2(a):
    M = load_d1()
    M20 = M[M.core.isin(C.CORES)]
    cells = [(cid, g.to_dict("records")) for cid, g in M20.groupby("cell_id", sort=True)]
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(probe2_cell, cells, chunksize=4))
    keys = sorted({k for _, _, r in res for k in r if not k.endswith("|rows")})
    tab = {}
    for k in keys:
        for grp in ("B", "nonB"):
            sel = [r for _, sk, r in res if (sk == "B") == (grp == "B") and k in r]
            if not sel:
                continue
            tab[f"{grp}|{k}"] = dict(cells_match=sum(r[k] is True for r in sel), cells_miss=sum(r[k] is False for r in sel),
                                     cells_fail=sum(r[k] is None for r in sel),
                                     rows_match=sum(r[k + "|rows"][0] for r in sel if r.get(k + "|rows")),
                                     rows=sum(r[k + "|rows"][1] for r in sel if r.get(k + "|rows")))
    miss = {k: [cid for cid, sk, r in res if r.get(k) is False][:40] for k in keys}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / "probe3d2.json", dict(table=tab, misses=miss))
    for k, v in sorted(tab.items()):
        print(f"  {k:40s} {v}")
    return 0


def cmd_probe3d(a):
    M = load_d1()
    M20 = M[M.core.isin(C.CORES)]
    cells = [(cid, g.to_dict("records")) for cid, g in M20.groupby("cell_id", sort=True)]
    with Pool(a.workers) as pool:
        res = [r for r in pool.imap_unordered(probe_cell, cells, chunksize=8) if r]
    keys = sorted({k for r in res for k in r})
    tab = {k: dict(match=sum(r.get(k) is True for r in res), miss=sum(r.get(k) is False for r in res),
                   other_class=sum(r.get(k) is None for r in res)) for k in keys}
    best = sorted(tab.items(), key=lambda kv: -kv[1]["match"])[:15]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / "probe3d.json", dict(n_cells=len(res), best=best, all=tab))
    print(f"cells with stereo (non-B, regio 1): {len(res)}")
    for k, v in best:
        print(f"  {k:32s} match {v['match']:5d}  miss {v['miss']:5d}  base in another class {v['other_class']:5d}")
    return 0


# ================================================================ interior manifest (build)
MANIFEST_COLS = ["job_id", "kind", "ts_id", "cell_id", "core", "panel", "regio", "R1", "R2", "charge", "mult",
                 "product_smiles", "mapped_smiles", "dipole_smiles", "dipolarophile_smiles", "n_unspec_dipole_db",
                 "rxn_smiles", "meta_rxn_id", "dipole_no", "dipole", "skeleton", "skeleton_slide", "skeleton_name",
                 "series", "varied_group", "attach", "stage", "face", "stereo_index", "n_siblings", "n_heavy"]
EXTRA_COLS = ["attach_R1", "attach_R2", "X_R1", "X_R2", "d1_job_XH", "d1_cell_XH", "d1_cell_HY", "d1_cell_HH"]


def unique(series, what):
    v = sorted(set(series))
    if len(v) != 1:
        raise SystemExit(f"STOP N-2: {what} not unique: {v[:5]}")
    return v[0]


def build_cells(M):
    """(cell tasks, per-core info) from the D1 manifest: X from the R1 series, Y from the R2 series of each core."""
    tasks, info = [], {}
    for core in C.CORES:
        D = M[M.core == core]
        r1 = D[(D.series == "R1") & (D.R2 == "H")]
        r2 = D[(D.series == "R2") & (D.R1 == "H")]
        X = sorted(set(r1.R1) - {"H"}, key=C.label_key)
        Y = sorted(set(r2.R2) - {"H"}, key=C.label_key)
        if len(X) != 80 or len(Y) != 80:
            raise SystemExit(f"STOP N-2: {core}: {len(X)} X labels, {len(Y)} Y labels (80 each expected)")
        dip = {x: unique(r1[r1.R1 == x].dipole_smiles, f"{core} {x} dipole_smiles") for x in X}
        nun = {x: unique(r1[r1.R1 == x].n_unspec_dipole_db, f"{core} {x} n_unspec") for x in X}
        dpl = {y: unique(r2[r2.R2 == y].dipolarophile_smiles, f"{core} {y} dipolarophile_smiles") for y in Y}
        cell_xh = {x: unique(r1[r1.R1 == x].cell_id, f"{core} {x} XH cell") for x in X}
        job_xh = {x: ";".join(sorted(r1[r1.R1 == x].job_id)) for x in X}
        cell_hy = {y: unique(r2[r2.R2 == y].cell_id, f"{core} {y} HY cell") for y in Y}
        hh = D[(D.R1 == "H") & (D.R2 == "H")]
        meta = {c: unique(D[c], f"{core} {c}") for c in ("dipole_no", "dipole", "skeleton", "skeleton_slide", "skeleton_name")}
        info[core] = dict(meta, cell_hh=unique(hh.cell_id, f"{core} HH cell") if len(hh) else "", nX=len(X), nY=len(Y))
        for x in X:
            for y in Y:
                tasks.append(dict(core=core, X=x, Y=y, dip=dip[x], dpl=dpl[y], n_unspec=nun[x], cell_xh=cell_xh[x],
                                  job_xh=job_xh[x], cell_hy=cell_hy[y], **meta, cell_hh=info[core]["cell_hh"]))
    return tasks, info


def build_one(t):
    try:
        rows, (dmol, pmol) = enumerate_cell(t["dip"], t["dpl"], int(t["dipole_no"]), t["skeleton"])
    except Exception as e:  # noqa: BLE001
        return dict(t, error=f"{type(e).__name__}: {e}")
    abbr = C.DIPOLE_ABBR[int(t["dipole_no"])]
    a1, x1 = C.split_label(t["X"])
    a2, x2 = C.split_label(t["Y"])
    cell_id = f"{abbr}-{t['skeleton']}_{t['X']}_{t['Y']}"
    out = []
    for r in rows:
        face = r["face"]
        ts_id = f"{cell_id}_r{r['k']}" + (f"_{face}" if face else "") + f"_s{r['stereo_index']}"
        out.append(dict(
            kind="D1X", ts_id=ts_id, cell_id=cell_id, core=t["core"], panel="R1R2", regio=f"r{r['k']}/{r['nk']}",
            R1=t["X"], R2=t["Y"], charge=0, mult=1, product_smiles=r["rep"],
            mapped_smiles=mapped_reaction(dmol, pmol, r["rep_mol"]), dipole_smiles=t["dip"],
            dipolarophile_smiles=t["dpl"], n_unspec_dipole_db=t["n_unspec"],
            rxn_smiles=".".join(sorted([t["dip"], t["dpl"]])) + ">>" + r["rep"], dipole_no=t["dipole_no"],
            dipole=t["dipole"], skeleton=t["skeleton"], skeleton_slide=t["skeleton_slide"],
            skeleton_name=t["skeleton_name"], series="R1R2", varied_group=f"{x1}/{x2}", attach=f"{a1}/{a2}",
            stage=max(C.ATTACH_STAGE[a1], C.ATTACH_STAGE[a2]), face=face, stereo_index=r["stereo_index"],
            n_siblings=r["n_siblings"], n_heavy=dmol.GetNumAtoms() + pmol.GetNumAtoms(),
            attach_R1=a1, attach_R2=a2, X_R1=x1, X_R2=x2, d1_job_XH=t["job_xh"], d1_cell_XH=t["cell_xh"],
            d1_cell_HY=t["cell_hy"], d1_cell_HH=t["cell_hh"],
            _k=r["k"], _e=r["e"], _expect=r["expect"], _nclass=r["n_class"], _rep=r["rep_how"]))
    return dict(core=t["core"], X=t["X"], Y=t["Y"], rows=out)


def n3_check(row):
    """gate N-3 on one row with the D1 import root (fragmenter, stereo_utils)."""
    import fragmenter as F
    import stereo_utils as SU
    mapped = row["mapped_smiles"]
    rmols, formed, _ = F.smiles_reactants_and_formed(mapped)
    di = F.dipole_smiles_index(mapped)
    SU.dipole_backbone(mapped)
    elems = {a.GetSymbol() for m in rmols for a in m.GetAtoms()}
    errs = []
    if len(formed) != 2:
        errs.append(f"formed {len(formed)}")
    if di is None or di[0] != 0:
        errs.append(f"dipole_smiles_index {di}")
    if len(rmols) != 2 or any(Chem.GetFormalCharge(m) != 0 for m in rmols):
        errs.append("fragment charge")
    if not elems <= C.ELEMENTS:
        errs.append(f"elements {sorted(elems - C.ELEMENTS)}")
    return errs


def n3_chunk(rows):
    for p in (C.D1_PILOT, C.D1_EDA / "analysis" / "espley_xtb_repro"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    bad = []
    for r in rows:
        try:
            e = n3_check(r)
        except Exception as ex:  # noqa: BLE001
            e = [f"{type(ex).__name__}: {ex}"]
        if e:
            bad.append((r["ts_id"], e))
    return bad


def cmd_build(a):
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if C.sha256(C.D1_MANIFEST) != C.D1_MANIFEST_SHA:
        raise SystemExit("STOP: d1_manifest.csv sha256 differs from spec 1-2")
    M = load_d1()
    tasks, info = build_cells(M)
    if len(tasks) != C.N_CELLS:
        raise SystemExit(f"STOP N-2: {len(tasks)} cells, spec {C.N_CELLS}")
    print(f"{len(tasks)} cells; rep rule {REP_RULE}; workers {a.workers}", flush=True)
    with Pool(a.workers) as pool:
        res = list(pool.imap(build_one, tasks, chunksize=64))
    errs = [r for r in res if "error" in r]
    if errs:
        C.write_json(out / "build_errors.json", [dict(core=r["core"], X=r["X"], Y=r["Y"], error=r["error"]) for r in errs])
        raise SystemExit(f"STOP N-3: {len(errs)} cells failed to enumerate (build_errors.json)")
    core_ix = {c: i for i, c in enumerate(C.CORES)}
    rows = [x for r in res for x in r["rows"]]
    rows.sort(key=lambda x: (core_ix[x["core"]], C.label_key(x["R1"]), C.label_key(x["R2"]), x["_k"],
                             0 if x["face"] in ("exo", "") else 1, x["stereo_index"]))
    for i, x in enumerate(rows, start=1):
        x["job_id"] = f"{C.JOB_PREFIX}{i:06d}"
        x["meta_rxn_id"] = C.META0 + i
    assert C.META0 + 1 > 1_011_596 and rows[-1]["meta_rxn_id"] < 10_000_000
    # N-4: rows per (cell, regio) = 2^(e-1)
    by = collections.defaultdict(list)
    for x in rows:
        by[(x["cell_id"], x["_k"])].append(x)
    n4_bad = [dict(cell=c, k=k, rows=len(v), expect=v[0]["_expect"], e=v[0]["_e"]) for (c, k), v in by.items()
              if len(v) != v[0]["_expect"]]
    n4 = collections.Counter(len(v) for v in by.values())
    # N-3 with the D1 import root
    chunks = [rows[i:i + 2000] for i in range(0, len(rows), 2000)]
    with Pool(a.workers) as pool:
        n3_bad = [b for bb in pool.imap(n3_chunk, chunks) for b in bb]
    df = pd.DataFrame(rows)[MANIFEST_COLS + EXTRA_COLS]
    full = out / "interior_manifest.csv"
    C.write_atomic(full, lambda p: df.to_csv(p, index=False))
    gz = C.RES / "interior_manifest.csv.gz"                       # committed copy (DECISIONS D-9)
    C.write_atomic(gz, lambda p: df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0}))
    sib = collections.Counter(df.n_siblings)
    heavy = df.n_heavy.astype(int)
    rep = dict(
        cells=int(df.cell_id.nunique()), rows=len(df), rep_rule=REP_RULE, face_sign=FACE_SIGN,
        rows_by_dipole={d: int(v) for d, v in df.groupby("dipole").size().items()},
        rows_by_skeleton={s: int(v) for s, v in df.groupby("skeleton").size().items()},
        rows_by_core={c: int(v) for c, v in df.groupby("core").size().items()},
        cells_by_dipole={d: int(v) for d, v in df.groupby("dipole").cell_id.nunique().items()},
        rows_by_n_siblings={int(k): int(v) for k, v in sorted(sib.items())},
        representative_rule=dict(collections.Counter(x["_rep"] for x in rows)),
        regio_groups_by_size={int(k): int(v) for k, v in sorted(n4.items())},
        n_heavy=dict(min=int(heavy.min()), median=float(heavy.median()), max=int(heavy.max()),
                     q10_25_75_90=[float(heavy.quantile(q)) for q in (0.1, 0.25, 0.75, 0.9)]),
        gates={"N-2": dict(ok=bool(df.cell_id.nunique() == C.N_CELLS and list(df.columns) == MANIFEST_COLS + EXTRA_COLS),
                           cells=int(df.cell_id.nunique())),
               "N-3": dict(ok=not n3_bad, n_bad=len(n3_bad), bad=n3_bad[:50]),
               "N-4": dict(ok=not n4_bad, n_bad=len(n4_bad), bad=n4_bad[:50])},
        per_core=info, sha256={"interior_manifest.csv": C.sha256(full), "interior_manifest.csv.gz": C.sha256(gz),
                               "d1_manifest.csv": C.D1_MANIFEST_SHA, "enumerate_interior.py": C.sha256(__file__),
                               "x_common.py": C.sha256(HERE / "x_common.py")},
        rdkit=rdBase.rdkitVersion, python=sys.version.split()[0], wall_s=round(time.time() - t0, 1))
    rep["full_csv"] = str(full)
    C.write_json(C.RES / "N_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_core"}, indent=1, default=str), flush=True)
    return 0 if all(g["ok"] for g in rep["gates"].values()) else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["explore", "probe3d", "probe3d2", "build"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--out", default=str(C.XWORK / "N"))
    a = ap.parse_args()
    sys.exit({"explore": cmd_explore, "probe3d": cmd_probe3d, "probe3d2": cmd_probe3d2, "build": cmd_build}[a.cmd](a))
